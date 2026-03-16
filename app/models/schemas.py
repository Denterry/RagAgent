"""
Pydantic schemas for the RAG agent.
"""
from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class QuestionType(str, Enum):
    """Types of questions the agent can classify."""
    ANSWERABLE = "answerable"
    NOT_IN_DOCUMENT = "not_in_document"
    FALSE_PREMISE = "false_premise"
    PROMPT_INJECTION = "prompt_injection"
    AMBIGUOUS = "ambiguous"


class ClassificationResult(BaseModel):
    """Result of question classification."""
    label: QuestionType
    reasoning_short: str = Field(max_length=500)
    confidence: float = Field(ge=0.0, le=1.0)


class RetrievedChunk(BaseModel):
    """A chunk retrieved during RAG process."""
    chunk_id: str
    text: str
    page_start: int
    page_end: int
    char_len: int
    source: str
    dense_score: float
    lexical_score: float
    final_score: float


class QARequest(BaseModel):
    """Request model for Q&A."""
    question: str
    debug: bool = Field(default=False)


class QAResponse(BaseModel):
    """Response model for Q&A."""
    answer: str
    question_type: QuestionType
    retrieved_chunks: list[RetrievedChunk] | None = Field(default=None)
    debug_info: dict[str, Any] | None = Field(default=None)


class IndexInfo(BaseModel):
    """Information about the current index."""
    pdf_path: str
    pdf_hash: str
    embed_model: str
    chunk_count: int
    created_at: datetime
    chunk_size: int
    chunk_overlap: int


class BatchRequest(BaseModel):
    """Request model for batch processing."""
    input_file: str
    surname: str
    name: str
    debug: bool = False


class BatchResponse(BaseModel):
    """Response model for batch processing."""
    output_file: str
    total_questions: int
    processed_questions: int
    failed_questions: int
