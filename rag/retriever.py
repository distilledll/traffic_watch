import os

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

COLLECTION = "traffic_logs"


class Retriever:
    def __init__(
        self,
        qdrant_url: str | None = None,
        top_k: int = 5,
    ) -> None:
        url = qdrant_url or os.getenv("QDRANT_URL", "http://localhost:6333")
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.client = QdrantClient(url=url)
        self.top_k = top_k

    def retrieve(self, query: str) -> list[dict]:
        """Embed query and return top-k most relevant chunks from Qdrant.

        Returns:
            List of dicts with keys: text, score, chunk_id, metadata.
        """
        vector = self.model.encode(query).tolist()
        hits = self.client.search(
            collection_name=COLLECTION,
            query_vector=vector,
            limit=self.top_k,
            with_payload=True,
        )
        return [
            {
                "text": h.payload.get("text", ""),
                "score": h.score,
                "chunk_id": h.id,
                "metadata": {
                    k: v for k, v in h.payload.items() if k != "text"
                },
            }
            for h in hits
        ]
