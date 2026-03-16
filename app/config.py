"""
Application configuration management.
"""
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    # ── Provider selection ─────────────────────────────────────────────────
    # Cloud: "anthropic" (LLM) + "openai" (embeddings) — recommended
    # Local: "ollama" or "lmstudio" for both
    MODEL_PROVIDER: Literal["ollama", "lmstudio", "anthropic", "openai"] = "anthropic"
    EMBED_PROVIDER: Literal["ollama", "lmstudio", "openai", "voyage"] = "voyage"

    # ── Cloud API keys ─────────────────────────────────────────────────────
    ANTHROPIC_API_KEY: str = ""
    OPENAI_API_KEY: str = ""
    VOYAGE_API_KEY: str = ""

    # ── Cloud model names ──────────────────────────────────────────────────
    LLM_MODEL: str = "claude-haiku-4-5-20251001"
    EMBED_MODEL: str = "voyage-3-lite"

    # ── Local provider settings (only needed when using Ollama / LM Studio) ─
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    LMSTUDIO_BASE_URL: str = "http://localhost:1234/v1"

    # ── File paths ─────────────────────────────────────────────────────────
    PDF_PATH: str = "data/raw/Домашнее задание.pdf"
    OUTPUT_DIR: str = "data/generated/outputs"
    INDEX_DIR: str = "data/generated/indexes"

    # ── Chunking parameters ────────────────────────────────────────────────
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 150

    # ── Retrieval parameters ───────────────────────────────────────────────
    RETRIEVAL_TOP_K: int = 5
    RETRIEVAL_CANDIDATES: int = 10

    # ── Generation parameters ──────────────────────────────────────────────
    TEMPERATURE: float = Field(ge=0.0, le=1.0, default=0.1)
    MAX_ANSWER_TOKENS: int = 512

    # ── Debug ──────────────────────────────────────────────────────────────
    DEBUG_RETRIEVAL: bool = True

    # ── Logging ────────────────────────────────────────────────────────────
    LOG_LEVEL: str = "INFO"

    # ── Deployment ─────────────────────────────────────────────────────────
    PORT: int = 8000

    @field_validator("PDF_PATH", "OUTPUT_DIR", "INDEX_DIR", mode="before")
    @classmethod
    def expand_paths(cls, v: str) -> str:
        """Expand ~ and ensure absolute paths."""
        if v is None:
            return v
        return str(Path(v).expanduser().resolve())

    @property
    def pdf_path(self) -> Path:
        return Path(self.PDF_PATH)

    @property
    def output_dir(self) -> Path:
        return Path(self.OUTPUT_DIR)

    @property
    def index_dir(self) -> Path:
        return Path(self.INDEX_DIR)


# Global settings instance
settings = Settings()
