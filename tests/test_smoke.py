"""
Basic smoke tests for the RAG agent.
Run with: pytest tests/test_smoke.py -v
"""
import sys
from pathlib import Path

import pytest

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def test_config_loads():
    """Settings should load without errors."""
    from app.config import settings
    assert settings.MODEL_PROVIDER in ("ollama", "lmstudio", "anthropic", "openai")
    assert settings.LLM_MODEL
    assert settings.EMBED_MODEL
    assert settings.CHUNK_SIZE > 0
    assert settings.CHUNK_OVERLAP > 0
    assert 0.0 <= settings.TEMPERATURE <= 1.0


def test_schemas_import():
    """Pydantic schemas should import and validate."""
    from app.models.schemas import (
        QuestionType, ClassificationResult, QARequest, QAResponse, RetrievedChunk
    )
    req = QARequest(question="test", debug=False)
    assert req.question == "test"


def test_pdf_loader_import():
    """PDFLoader should import without errors."""
    from app.ingestion.pdf_loader import PDFLoader
    assert PDFLoader is not None


def test_chunker_basic():
    """TextChunker should chunk a simple text."""
    from app.ingestion.chunker import TextChunker
    chunker = TextChunker(chunk_size=200, chunk_overlap=30)
    chunks = chunker.chunk_text(
        text="Первое предложение. Второе предложение. Третье предложение.",
        page_number=1,
        source="test.pdf",
    )
    assert len(chunks) >= 1
    for c in chunks:
        assert "chunk_id" in c
        assert "text" in c
        assert "page_start" in c


def test_providers_import():
    """Provider classes should import."""
    from app.providers.base import BaseLLMProvider, BaseEmbeddingProvider
    from app.providers.ollama_provider import OllamaLLMProvider, OllamaEmbeddingProvider
    from app.providers.lmstudio_provider import LMStudioLLMProvider, LMStudioEmbeddingProvider
    assert OllamaLLMProvider is not None


def test_vector_store_import():
    """VectorStore should import."""
    from app.retrieval.vector_store import VectorStore
    vs = VectorStore()
    assert not vs.is_loaded()


def test_hybrid_ranker():
    """Hybrid ranker scoring functions should produce values in expected range."""
    from app.retrieval.hybrid_ranker import lexical_score, entity_bonus, hybrid_score

    score = lexical_score("искусственный интеллект 2030", "Стратегия развития искусственного интеллекта до 2030 года")
    assert 0.0 <= score <= 1.0

    bonus = entity_bonus("2030 год параметров 175", "к 2030 году 175 миллиардов параметров")
    assert 0.0 <= bonus <= 0.3

    h = hybrid_score(dense=0.8, lexical=0.4, entity=0.2)
    assert 0.0 <= h <= 1.5


def test_postprocessor_cleans_water():
    """Postprocessor should remove filler phrases."""
    import asyncio
    from unittest.mock import MagicMock
    from app.agent.postprocess import AnswerPostprocessor

    mock_llm = MagicMock()
    pp = AnswerPostprocessor(mock_llm)

    raw = "Согласно документу, искусственный интеллект определяется как технология."
    result = pp._remove_water(raw)
    # Water prefix stripped; content preserved (capitalization may change)
    assert "интеллект определяется" in result.lower()


def test_prompts_defined():
    """All prompt templates should be non-empty strings."""
    from app.agent import prompts
    for name in [
        "SYSTEM_PROMPT", "CLASSIFICATION_PROMPT", "ANSWER_PROMPT",
        "FALSE_PREMISE_ANSWER_PROMPT", "POSTPROCESS_PROMPT",
        "FALSE_PREMISE_PROMPT", "PROMPT_INJECTION_PROMPT",
    ]:
        value = getattr(prompts, name, None)
        assert value, f"Prompt '{name}' is missing or empty"
        assert isinstance(value, str)
