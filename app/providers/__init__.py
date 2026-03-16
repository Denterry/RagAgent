"""
Providers package — factory functions for LLM and embedding providers.

Cloud (default):
    MODEL_PROVIDER=anthropic  → AnthropicLLMProvider (Claude)
    EMBED_PROVIDER=openai     → OpenAIEmbeddingProvider (text-embedding-3-small)

Local alternatives:
    MODEL_PROVIDER=ollama / lmstudio
    EMBED_PROVIDER=ollama / lmstudio
"""
from ..config import settings
from .base import BaseLLMProvider, BaseEmbeddingProvider


def get_llm_provider() -> BaseLLMProvider:
    """Return the configured LLM provider."""
    provider = settings.MODEL_PROVIDER

    if provider == "anthropic":
        from .anthropic_provider import AnthropicLLMProvider
        return AnthropicLLMProvider()

    if provider == "openai":
        from .openai_provider import OpenAILLMProvider
        return OpenAILLMProvider()

    if provider == "ollama":
        from .ollama_provider import OllamaLLMProvider
        return OllamaLLMProvider()

    # lmstudio
    from .lmstudio_provider import LMStudioLLMProvider
    return LMStudioLLMProvider()


def get_embedding_provider() -> BaseEmbeddingProvider:
    """Return the configured embedding provider."""
    provider = settings.EMBED_PROVIDER

    if provider == "voyage":
        from .voyage_provider import VoyageEmbeddingProvider
        return VoyageEmbeddingProvider()

    if provider == "openai":
        from .openai_provider import OpenAIEmbeddingProvider
        return OpenAIEmbeddingProvider()

    if provider == "ollama":
        from .ollama_provider import OllamaEmbeddingProvider
        return OllamaEmbeddingProvider()

    # lmstudio
    from .lmstudio_provider import LMStudioEmbeddingProvider
    return LMStudioEmbeddingProvider()
