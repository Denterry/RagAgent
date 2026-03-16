"""
LM Studio provider implementation for RAG agent.
Uses OpenAI-compatible API endpoints.
"""
import time
from typing import Any

import requests
from requests.adapters import HTTPAdapter, Retry

from .base import BaseEmbeddingProvider, BaseLLMProvider
from ..config import settings


class LMStudioLLMProvider(BaseLLMProvider):
    """LM Studio LLM provider implementation (OpenAI-compatible)."""

    def __init__(self):
        self.base_url = settings.LMSTUDIO_BASE_URL.rstrip("/")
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
        if endpoint.startswith("/"):
            return f"{self.base_url}{endpoint}"
        return f"{self.base_url}/{endpoint}"

    async def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Generate a response using LM Studio's chat completions API."""
        url = self._get_url("/chat/completions")
        temperature_value = temperature if temperature is not None else self.temperature
        max_tokens_value = max_tokens if max_tokens is not None else self.max_tokens

        messages = [
            {"role": "system", "content": system_prompt or "You are a helpful assistant."}
            if system_prompt else {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt},
        ]

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature_value,
            "max_tokens": max_tokens_value,
            "stream": False,
        }

        try:
            response = self.session.post(url, json=payload, timeout=120)
            response.raise_for_status()
            result = response.json()

            if "choices" in result and len(result["choices"]) > 0:
                return result["choices"][0]["message"]["content"]

            return ""

        except requests.RequestException as e:
            raise RuntimeError(f"LM Studio generation failed: {e}")

    async def generate_structured(
        self,
        prompt: str,
        system_prompt: str | None = None,
        response_model: type[Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Any | str:
        """Generate a structured response from LM Studio."""
        import json

        url = self._get_url("/chat/completions")
        temperature_value = temperature if temperature is not None else self.temperature
        max_tokens_value = max_tokens if max_tokens is not None else self.max_tokens

        # Modify prompt to request JSON output
        json_prompt = f"{prompt}\n\nPlease respond in valid JSON format. If a JSON object is expected, use {{}}. If an array is expected, use []."
        if response_model:
            json_prompt += f"\n\nUse the following schema for your response: {response_model.model_json_schema() if hasattr(response_model, 'model_json_schema') else response_model.__annotations__}"

        messages = [
            {"role": "system", "content": system_prompt or "You are a helpful assistant that outputs JSON."},
            {"role": "user", "content": json_prompt},
        ]

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature_value,
            "max_tokens": max_tokens_value,
            "stream": False,
        }

        try:
            response = self.session.post(url, json=payload, timeout=120)
            response.raise_for_status()
            result = response.json()

            if "choices" in result and len(result["choices"]) > 0:
                content = result["choices"][0]["message"]["content"]

                if response_model:
                    try:
                        # Try to extract JSON from response
                        json_start = content.find("{")
                        json_end = content.rfind("}") + 1
                        if json_start >= 0 and json_end > json_start:
                            json_str = content[json_start:json_end]
                            data = json.loads(json_str)
                            return response_model(**data)
                    except (json.JSONDecodeError, ValueError):
                        pass

                return content

            return ""

        except requests.RequestException as e:
            raise RuntimeError(f"LM Studio structured generation failed: {e}")


class LMStudioEmbeddingProvider(BaseEmbeddingProvider):
    """LM Studio embedding provider implementation (OpenAI-compatible)."""

    def __init__(self):
        self.base_url = settings.LMSTUDIO_BASE_URL.rstrip("/")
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
        if endpoint.startswith("/"):
            return f"{self.base_url}{endpoint}"
        return f"{self.base_url}/{endpoint}"

    async def embed_text(self, text: str) -> list[float]:
        """Embed a single text using LM Studio's embeddings API."""
        url = self._get_url("/embeddings")
        payload = {"model": self.model, "input": text}

        try:
            response = self.session.post(url, json=payload, timeout=120)
            response.raise_for_status()
            result = response.json()

            if "data" in result and len(result["data"]) > 0:
                return result["data"][0]["embedding"]

            return []

        except requests.RequestException as e:
            raise RuntimeError(f"LM Studio embedding failed: {e}")

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple texts in batch."""
        # LM Studio may not support batch embeddings, so do them sequentially
        return [await self.embed_text(text) for text in texts]
