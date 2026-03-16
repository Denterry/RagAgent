"""
Vector store module for RAG.
"""
import os
from pathlib import Path
from typing import Optional

import numpy as np


class VectorStore:
    """Simple vector store using numpy for dense retrieval."""

    def __init__(self, index_dir: Optional[str | Path] = None):
        self.index_dir = Path(index_dir or os.environ.get("INDEX_DIR", "data/generated/indexes"))
        self.chunks_file = self.index_dir / "chunks.jsonl"
        self.embeddings_file = self.index_dir / "embeddings.npy"

        self.chunks: list[dict] = []
        self.embeddings: np.ndarray | None = None
        self._normalized_embeddings: np.ndarray | None = None
        self._chunk_id_map: dict[str, int] = {}

        # Track if index is loaded
        self._is_loaded = False

    def load(self) -> None:
        """Load index from disk."""
        import json

        # Load chunks
        self.chunks = []
        self._chunk_id_map = {}
        with open(self.chunks_file, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                chunk = json.loads(line.strip())
                self.chunks.append(chunk)
                self._chunk_id_map[chunk["chunk_id"]] = idx

        # Load embeddings
        self.embeddings = np.load(self.embeddings_file)

        # Normalize for cosine similarity
        norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1  # Avoid division by zero
        self._normalized_embeddings = self.embeddings / norms

        self._is_loaded = True

    def is_loaded(self) -> bool:
        """Check if index is loaded."""
        return self._is_loaded

    def get_chunk(self, chunk_id: str) -> dict | None:
        """Get chunk by ID."""
        idx = self._chunk_id_map.get(chunk_id)
        if idx is not None:
            return self.chunks[idx]
        return None

    def get_chunks(self, indices: list[int]) -> list[dict]:
        """Get chunks by indices."""
        return [self.chunks[i] for i in indices if 0 <= i < len(self.chunks)]

    def get_chunk_texts(self, indices: list[int]) -> list[str]:
        """Get chunk texts by indices."""
        return [self.chunks[i]["text"] for i in indices if 0 <= i < len(self.chunks)]

    def _cosine_similarity(self, query_vec: np.ndarray) -> np.ndarray:
        """Compute cosine similarity between query and all embeddings."""
        query_norm = np.linalg.norm(query_vec)
        if query_norm == 0:
            return np.zeros(len(self.chunks))

        normalized_query = query_vec / query_norm
        return np.dot(self._normalized_embeddings, normalized_query)

    def search_dense(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
    ) -> list[tuple[str, float]]:
        """
        Search by dense vector similarity.

        Args:
            query_vector: Query embedding vector
            top_k: Number of results to return

        Returns:
            List of (chunk_id, score) tuples
        """
        scores = self._cosine_similarity(query_vector)
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            chunk_id = self.chunks[idx]["chunk_id"]
            score = float(scores[idx])
            results.append((chunk_id, score))

        return results

    def search_all(self, query_vector: np.ndarray, threshold: float = 0.0) -> list[tuple[str, float]]:
        """Search and return all results above threshold, sorted by score."""
        scores = self._cosine_similarity(query_vector)
        mask = scores >= threshold
        indices = np.where(mask)[0]
        sorted_indices = indices[np.argsort(scores[mask])[::-1]]

        results = []
        for idx in sorted_indices:
            chunk_id = self.chunks[idx]["chunk_id"]
            score = float(scores[idx])
            results.append((chunk_id, score))

        return results

    def get_stats(self) -> dict:
        """Get index statistics."""
        return {
            "chunk_count": len(self.chunks),
            "embedding_dim": self.embeddings.shape[1] if self.embeddings is not None else 0,
            "is_loaded": self._is_loaded,
        }
