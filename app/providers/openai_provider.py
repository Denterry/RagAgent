"""
OpenAI provider — LLM via chat completions + embeddings.
Uses the official `openai` SDK with AsyncOpenAI.
"""
import json
import logging
import re
from typing import Any

import openai

from .base import BaseLLMProvider, BaseEmbeddingProvider
from ..config import settings

logger = logging.getLogger("rag_agent.providers.openai")


def _require_key() -> str:
    if not settings.OPENAI_API_KEY:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. "
            "Add it to your .env file or set it as an environment variable."
        )
    return settings.OPENAI_API_KEY


class OpenAILLMProvider(BaseLLMProvider):
    """LLM provider backed by OpenAI chat completions (e.g., gpt-4o)."""

    def __init__(self) -> None:
        self._client = openai.AsyncOpenAI(api_key=_require_key())
        self.model = settings.LLM_MODEL
        self.temperature = settings.TEMPERATURE
        self.max_tokens = settings.MAX_ANSWER_TOKENS

    async def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        try:
            response = await self._client.chat.completions.create(
                model=self.model,
                temperature=temperature if temperature is not None else self.temperature,
                max_tokens=max_tokens or self.max_tokens,
                messages=[
                    {"role": "system", "content": system_prompt or "You are a helpful assistant."},
                    {"role": "user", "content": prompt},
                ],
            )
            return response.choices[0].message.content or ""
        except openai.AuthenticationError:
            raise RuntimeError("Invalid OPENAI_API_KEY.")
        except openai.RateLimitError:
            raise RuntimeError("OpenAI rate limit hit. Wait and retry.")
        except openai.APIStatusError as e:
            raise RuntimeError(f"OpenAI API error {e.status_code}: {e.message}")

    async def generate_structured(
        self,
        prompt: str,
        system_prompt: str | None = None,
        response_model: type[Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Any | str:
        json_system = (
            (system_prompt or "You are a helpful assistant.")
            + "\n\nRespond ONLY with valid JSON. No markdown, no explanation."
        )
        content = await self.generate(
            prompt, json_system,
            temperature=temperature if temperature is not None else 0.0,
            max_tokens=max_tokens,
        )
        if not response_model:
            return content
        try:
            return response_model(**json.loads(content))
        except (json.JSONDecodeError, ValueError):
            match = re.search(r"\{[\s\S]*\}", content)
            if match:
                try:
                    return response_model(**json.loads(match.group()))
                except (json.JSONDecodeError, ValueError):
                    pass
        return content


class OpenAIEmbeddingProvider(BaseEmbeddingProvider):
    """
    Embedding provider backed by OpenAI embeddings API.
    Default model: text-embedding-3-small (1536 dims, cheap, high quality).
    Supports native batch input — much faster than one-by-one calls.
    """

    def __init__(self) -> None:
        self._client = openai.AsyncOpenAI(api_key=_require_key())
        self.model = settings.EMBED_MODEL  # e.g. "text-embedding-3-small"

    async def embed_text(self, text: str) -> list[float]:
        """Embed a single text string."""
        response = await self._client.embeddings.create(
            model=self.model,
            input=text,
        )
        return response.data[0].embedding

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """
        Embed multiple texts in a single API call (native batch support).
        Returns embeddings in the same order as input.
        """
        if not texts:
            return []
        response = await self._client.embeddings.create(
            model=self.model,
            input=texts,
        )
        # OpenAI returns items sorted by index — make it explicit
        sorted_data = sorted(response.data, key=lambda x: x.index)
        return [item.embedding for item in sorted_data]
