"""
Retriever module for RAG.
"""
import re
from typing import Optional

import numpy as np

from ..config import settings
from ..providers.base import EmbeddingProvider
from .vector_store import VectorStore


class Retriever:
    """Hybrid retriever combining dense and lexical search."""

    def __init__(
        self,
        embed_provider: EmbeddingProvider,
        vector_store: Optional[VectorStore] = None,
    ):
        self.embed_provider = embed_provider
        self.vector_store = vector_store or VectorStore()

        # Load index if not loaded
        if not self.vector_store.is_loaded():
            self.vector_store.load()

        # Search parameters
        self.top_k_candidates = settings.RETRIEVAL_CANDIDATES
        self.top_k_context = settings.RETRIEVAL_TOP_K

    async def retrieve(self, query: str) -> list[dict]:
        """
        Retrieve relevant chunks for a query.

        Args:
            query: User question

        Returns:
            List of chunk dictionaries with scores
        """
        # Generate query embedding
        query_embedding = await self.embed_provider.embed_text(query)

        # Get candidate chunks from dense search
        candidates = self.vector_store.search_dense(
            query_embedding,
            top_k=self.top_k_candidates,
        )

        # Build chunk lookup
        chunks_dict = {c["chunk_id"]: c for c in self.vector_store.chunks}

        # Compute hybrid scores
        scored_chunks = []
        for chunk_id, dense_score in candidates:
            chunk = chunks_dict.get(chunk_id)
            if not chunk:
                continue

            # Compute lexical score
            lexical_score = self._compute_lexical_score(query, chunk["text"])

            # Compute entity bonus
            entity_bonus = self._compute_entity_bonus(query, chunk["text"])

            # Compute hybrid score
            final_score = self._compute_hybrid_score(
                dense_score,
                lexical_score,
                entity_bonus,
            )

            scored_chunks.append({
                **chunk,
                "dense_score": dense_score,
                "lexical_score": lexical_score,
                "entity_bonus": entity_bonus,
                "final_score": final_score,
            })

        # Sort by final score and return top_k_context
        scored_chunks.sort(key=lambda x: x["final_score"], reverse=True)
        return scored_chunks[:self.top_k_context]

    async def debug_retrieve(self, query: str) -> dict:
        """
        Retrieve with full debug information.

        Returns dict with:
        - query
        - query_embedding_dim
        - candidate_chunks (top candidates with all scores)
        - final_chunks (top context chunks)
        - retrieval_stats
        """
        # Generate query embedding
        query_embedding = await self.embed_provider.embed_text(query)

        # Get all results from dense search
        all_results = self.vector_store.search_all(query_embedding, threshold=0.0)

        # Build chunk lookup
        chunks_dict = {c["chunk_id"]: c for c in self.vector_store.chunks}

        # Score all candidates
        scored_candidates = []
        for chunk_id, dense_score in all_results[:self.top_k_candidates * 2]:
            chunk = chunks_dict.get(chunk_id)
            if not chunk:
                continue

            lexical_score = self._compute_lexical_score(query, chunk["text"])
            entity_bonus = self._compute_entity_bonus(query, chunk["text"])
            final_score = self._compute_hybrid_score(dense_score, lexical_score, entity_bonus)

            scored_candidates.append({
                **chunk,
                "dense_score": dense_score,
                "lexical_score": lexical_score,
                "entity_bonus": entity_bonus,
                "final_score": final_score,
            })

        # Sort by final score
        scored_candidates.sort(key=lambda x: x["final_score"], reverse=True)

        return {
            "query": query,
            "query_embedding_dim": len(query_embedding),
            "total_chunks": len(self.vector_store.chunks),
            "candidate_chunks": scored_candidates[:self.top_k_candidates],
            "final_chunks": scored_candidates[:self.top_k_context],
            "retrieval_stats": {
                "candidate_count": len(scored_candidates),
                "top_dense_score": scored_candidates[0]["dense_score"] if scored_candidates else 0,
                "top_lexical_score": scored_candidates[0]["lexical_score"] if scored_candidates else 0,
            },
        }

    def _compute_lexical_score(self, query: str, text: str) -> float:
        """Compute lexical overlap score (bag-of-words)."""
        # Normalize to lowercase
        query_lower = query.lower()
        text_lower = text.lower()

        # Extract tokens (words)
        query_tokens = set(re.findall(r"\b\w+\b", query_lower))
        text_tokens = set(re.findall(r"\b\w+\b", text_lower))

        if not query_tokens:
            return 0.0

        # Jaccard similarity
        intersection = query_tokens & text_tokens
        union = query_tokens | text_tokens

        if not union:
            return 0.0

        return len(intersection) / len(union)

    def _compute_entity_bonus(self, query: str, text: str) -> float:
        """Bonus for matching numeric entities and key terms."""
        # Extract numbers from query
        query_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", query))
        text_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", text))

        # Bonus if numbers match
        if query_numbers and text_numbers:
            matches = query_numbers & text_numbers
            return min(len(matches) * 0.1, 0.3)  # Max 0.3 bonus

        return 0.0

    def _compute_hybrid_score(
        self,
        dense_score: float,
        lexical_score: float,
        entity_bonus: float,
    ) -> float:
        """Compute weighted hybrid score."""
        # Default weights - can be tuned
        dense_weight = 0.6
        lexical_weight = 0.3
        entity_weight = 0.1

        # Combine scores
        hybrid = (
            dense_weight * dense_score +
            lexical_weight * lexical_score +
            entity_weight * entity_bonus
        )

        return round(hybrid, 4)

    def get_stats(self) -> dict:
        """Get retriever statistics."""
        return {
            **self.vector_store.get_stats(),
            "top_k_candidates": self.top_k_candidates,
            "top_k_context": self.top_k_context,
        }
