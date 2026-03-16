"""
Ollama provider implementation for RAG agent.
"""
import json
import time
from typing import Any

import requests
from requests.adapters import HTTPAdapter, Retry

from .base import BaseEmbeddingProvider, BaseLLMProvider
from ..config import settings


class OllamaLLMProvider(BaseLLMProvider):
    """Ollama LLM provider implementation."""

    def __init__(self):
        self.base_url = settings.OLLAMA_BASE_URL.rstrip("/")
        self.model = settings.LLM_MODEL
        self.temperature = settings.TEMPERATURE
        self.max_tokens = settings.MAX_ANSWER_TOKENS

        # Setup session with retries
        self.session = requests.Session()
        retries = Retry(
            total=3,
            backoff_factor=0.5,
            status_forcelist=[500, 502, 503, 504],
        )
        self.session.mount("http://", HTTPAdapter(max_retries=retries))

    def _get_url(self, endpoint: str) -> str:
        return f"{self.base_url}{endpoint}"

    async def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Generate a response using Ollama's chat API."""
        url = self._get_url("/api/chat")
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt or "You are a helpful assistant."}
                if system_prompt else {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt},
            ],
            "options": {
                "temperature": temperature if temperature is not None else self.temperature,
                "num_predict": max_tokens if max_tokens is not None else self.max_tokens,
            },
        }

        try:
            response = self.session.post(url, json=payload, timeout=120)
            response.raise_for_status()

            # Ollama returns JSON lines, parse the final response
            result = response.json()
            return result.get("message", {}).get("content", "")

        except requests.RequestException as e:
            raise RuntimeError(f"Ollama generation failed: {e}")

    async def generate_structured(
        self,
        prompt: str,
        system_prompt: str | None = None,
        response_model: type[Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Any | str:
        """Generate a structured response from Ollama."""
        url = self._get_url("/api/chat")
        temperature_value = temperature if temperature is not None else self.temperature

        # Try to request JSON output
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt or "You are a helpful assistant."},
                {"role": "user", "content": prompt},
            ],
            "options": {
                "temperature": temperature_value,
                "num_predict": max_tokens if max_tokens is not None else self.max_tokens,
            },
        }

        if response_model:
            # Try using format=json for structured output
            payload["format"] = "json"

        try:
            response = self.session.post(url, json=payload, timeout=120)
            response.raise_for_status()
            result = response.json()
            content = result.get("message", {}).get("content", "")

            if response_model:
                # Try to parse as JSON and convert to model
                try:
                    data = json.loads(content)
                    return response_model(**data)
                except (json.JSONDecodeError, ValueError):
                    return content

            return content

        except requests.RequestException as e:
            raise RuntimeError(f"Ollama structured generation failed: {e}")


class OllamaEmbeddingProvider(BaseEmbeddingProvider):
    """Ollama embedding provider implementation."""

    def __init__(self):
        self.base_url = settings.OLLAMA_BASE_URL.rstrip("/")
        self.model = settings.EMBED_MODEL

        # Setup session with retries
        self.session = requests.Session()
        retries = Retry(
            total=3,
            backoff_factor=0.5,
            status_forcelist=[500, 502, 503, 504],
        )
        self.session.mount("http://", HTTPAdapter(max_retries=retries))

    def _get_url(self, endpoint: str) -> str:
        return f"{self.base_url}{endpoint}"

    async def embed_text(self, text: str) -> list[float]:
        """Embed a single text using Ollama."""
        url = self._get_url("/api/embeddings")
        payload = {"model": self.model, "prompt": text}

        try:
            response = self.session.post(url, json=payload, timeout=120)
            response.raise_for_status()
            result = response.json()
            return result.get("embedding", [])

        except requests.RequestException as e:
            raise RuntimeError(f"Ollama embedding failed: {e}")

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple texts in batch."""
        return [await self.embed_text(text) for text in texts]
