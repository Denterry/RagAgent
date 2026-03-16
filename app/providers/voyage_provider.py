"""
Voyage AI embedding provider — uses the official `voyageai` SDK.
Free tier: 50M tokens, no credit card required.
Recommended model: voyage-3-lite (fast, free, 1024 dims)
"""
import logging
from typing import Any

import voyageai

from .base import BaseEmbeddingProvider
from ..config import settings

logger = logging.getLogger("rag_agent.providers.voyage")


class VoyageEmbeddingProvider(BaseEmbeddingProvider):
    """
    Embedding provider backed by Voyage AI.
    Uses the async client for compatibility with FastAPI / asyncio.
    """

    def __init__(self) -> None:
        if not settings.VOYAGE_API_KEY:
            raise RuntimeError(
                "VOYAGE_API_KEY is not set. "
                "Add it to your .env file. Get a free key at https://voyageai.com"
            )
        self._client = voyageai.AsyncClient(api_key=settings.VOYAGE_API_KEY)
        self.model = settings.EMBED_MODEL  # e.g. "voyage-3-lite"

    async def embed_text(self, text: str) -> list[float]:
        """Embed a single text string."""
        result = await self._client.embed([text], model=self.model, input_type="document")
        return result.embeddings[0]

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple texts in a single API call (native batch support)."""
        if not texts:
            return []
        result = await self._client.embed(texts, model=self.model, input_type="document")
        return result.embeddings
