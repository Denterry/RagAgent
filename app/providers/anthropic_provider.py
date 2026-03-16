"""
Anthropic Claude provider — uses the official `anthropic` SDK.
"""
import json
import logging
import re
from typing import Any

import anthropic

from .base import BaseLLMProvider
from ..config import settings

logger = logging.getLogger("rag_agent.providers.anthropic")


class AnthropicLLMProvider(BaseLLMProvider):
    """
    LLM provider backed by Anthropic Claude via the `anthropic` SDK.
    Uses AsyncAnthropic for proper async operation inside FastAPI / asyncio.
    """

    def __init__(self) -> None:
        if not settings.ANTHROPIC_API_KEY:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. "
                "Add it to your .env file or set it as an environment variable."
            )
        self._client = anthropic.AsyncAnthropic(api_key=settings.ANTHROPIC_API_KEY)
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
        """Generate a text response from Claude."""
        try:
            response = await self._client.messages.create(
                model=self.model,
                max_tokens=max_tokens or self.max_tokens,
                temperature=temperature if temperature is not None else self.temperature,
                system=system_prompt or "You are a helpful assistant.",
                messages=[{"role": "user", "content": prompt}],
            )
            return next((b.text for b in response.content if b.type == "text"), "")

        except anthropic.AuthenticationError:
            raise RuntimeError("Invalid ANTHROPIC_API_KEY. Check your credentials.")
        except anthropic.RateLimitError:
            raise RuntimeError("Anthropic rate limit hit. Wait and retry.")
        except anthropic.APIStatusError as e:
            raise RuntimeError(f"Anthropic API error {e.status_code}: {e.message}")

    async def generate_structured(
        self,
        prompt: str,
        system_prompt: str | None = None,
        response_model: type[Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Any | str:
        """
        Generate a structured (JSON) response from Claude.
        Adds JSON instruction to the system prompt and parses robustly.
        """
        json_system = (
            (system_prompt or "You are a helpful assistant.")
            + "\n\nRespond ONLY with valid JSON. No markdown code blocks, no explanation — pure JSON."
        )

        content = await self.generate(
            prompt=prompt,
            system_prompt=json_system,
            temperature=temperature if temperature is not None else 0.0,
            max_tokens=max_tokens or self.max_tokens,
        )

        if not response_model:
            return content

        # Try to extract and parse JSON from the response
        try:
            return response_model(**json.loads(content))
        except (json.JSONDecodeError, ValueError):
            pass

        # Try extracting JSON object from surrounding text
        try:
            match = re.search(r"\{[\s\S]*\}", content)
            if match:
                return response_model(**json.loads(match.group()))
        except (json.JSONDecodeError, ValueError):
            pass

        logger.warning("Could not parse structured response; returning raw string.")
        return content
