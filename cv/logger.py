import sqlite3
from datetime import datetime, timezone
from pathlib import Path

CREATE_SQL = """
CREATE TABLE IF NOT EXISTS detections (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp  TEXT    NOT NULL,
    track_id   INTEGER NOT NULL,
    class      TEXT    NOT NULL,
    x1         REAL,
    y1         REAL,
    x2         REAL,
    y2         REAL,
    confidence REAL
);
CREATE INDEX IF NOT EXISTS idx_ts ON detections(timestamp);
"""


class DetectionLogger:
    def __init__(self, db_path: str = "logs/detections.db") -> None:
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.executescript(CREATE_SQL)
        self.conn.commit()

    def log(self, tracked: list[dict]) -> None:
        """Insert a batch of tracked detections into the database."""
        if not tracked:
            return
        ts = datetime.now(timezone.utc).isoformat()
        rows = [
            (
                ts,
                t["track_id"],
                t["class"],
                t["bbox"][0],
                t["bbox"][1],
                t["bbox"][2],
                t["bbox"][3],
                t["confidence"],
            )
            for t in tracked
        ]
        self.conn.executemany(
            "INSERT INTO detections "
            "(timestamp, track_id, class, x1, y1, x2, y2, confidence) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
