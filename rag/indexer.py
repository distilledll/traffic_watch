import argparse
import sqlite3
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

COLLECTION = "traffic_logs"
EMBED_DIM = 384          # all-MiniLM-L6-v2 output dimension
WINDOW_HOURS = 1


def fetch_rows(db_path: str) -> list[dict]:
    """Read all detection rows from SQLite, ordered by timestamp."""
    conn = sqlite3.connect(db_path)
    rows = conn.execute(
        "SELECT timestamp, track_id, class, confidence "
        "FROM detections ORDER BY timestamp"
    ).fetchall()
    conn.close()
    return [
        {
            "ts": r[0],
            "track_id": r[1],
            "class": r[2],
            "confidence": r[3],
        }
        for r in rows
    ]


def _bucket_to_chunk(
    bucket: list[dict],
    t_start: datetime,
    t_end: datetime,
) -> dict:
    counts = Counter(r["class"] for r in bucket)
    unique = len({r["track_id"] for r in bucket})
    summary = ", ".join(f"{v} {k}(s)" for k, v in counts.items())
    text = (
        f"From {t_start.strftime('%H:%M')} to {t_end.strftime('%H:%M')} "
        f"on {t_start.date()}: {summary} detected. "
        f"{unique} unique vehicles by track ID."
    )
    return {
        "id": f"{t_start.isoformat()}_{t_end.isoformat()}",
        "text": text,
        "metadata": {
            "start": t_start.isoformat(),
            "end": t_end.isoformat(),
            "total": len(bucket),
            "unique": unique,
            **{k: v for k, v in counts.items()},
        },
    }


def make_chunks(
    rows: list[dict], window_hours: int = WINDOW_HOURS
) -> list[dict]:
    """Group rows into fixed-size time windows and convert to text chunks."""
    if not rows:
        return []

    t_start = datetime.fromisoformat(rows[0]["ts"]).replace(
        minute=0, second=0, microsecond=0
    )
    t_end = t_start + timedelta(hours=window_hours)
    bucket: list[dict] = []
    chunks: list[dict] = []

    for r in rows:
        ts = datetime.fromisoformat(r["ts"])
        if ts < t_end:
            bucket.append(r)
        else:
            if bucket:
                chunks.append(_bucket_to_chunk(bucket, t_start, t_end))
            # advance window until ts fits
            while ts >= t_end:
                t_start = t_end
                t_end = t_start + timedelta(hours=window_hours)
            bucket = [r]

    if bucket:
        chunks.append(_bucket_to_chunk(bucket, t_start, t_end))

    return chunks


def index(
    db_path: str,
    qdrant_url: str = "http://localhost:6333",
    window_hours: int = WINDOW_HOURS,
) -> None:
    """Full indexing pipeline: SQLite → chunks → embeddings → Qdrant."""
    rows = fetch_rows(db_path)
    chunks = make_chunks(rows, window_hours=window_hours)

    if not chunks:
        print("No data to index.")
        return

    print(f"Embedding {len(chunks)} chunks ...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    vectors = model.encode([c["text"] for c in chunks]).tolist()

    print(f"Uploading to Qdrant at {qdrant_url} ...")
    client = QdrantClient(url=qdrant_url)
    client.recreate_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=EMBED_DIM, distance=Distance.COSINE),
    )

    points = [
        PointStruct(
            id=i,
            vector=vectors[i],
            payload={"text": chunks[i]["text"], **chunks[i]["metadata"]},
        )
        for i in range(len(chunks))
    ]
    client.upsert(collection_name=COLLECTION, points=points)
    print(f"Indexed {len(points)} chunks into collection '{COLLECTION}'.")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Index SQLite detection log into Qdrant for RAG."
    )
    ap.add_argument(
        "--db",
        default="logs/detections.db",
        help="Path to SQLite database (default: logs/detections.db)",
    )
    ap.add_argument(
        "--qdrant",
        default="http://localhost:6333",
        help="Qdrant URL (default: http://localhost:6333)",
    )
    ap.add_argument(
        "--window",
        type=int,
        default=WINDOW_HOURS,
        help=f"Time window size in hours (default: {WINDOW_HOURS})",
    )
    args = ap.parse_args()
    index(args.db, args.qdrant, args.window)


if __name__ == "__main__":
    main()
