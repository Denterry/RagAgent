"""
FastAPI application entry point.
"""
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from ..logging_config import setup_logging
from .routes import router

setup_logging()
logger = logging.getLogger("rag_agent.api")


async def _ensure_index_built() -> None:
    """Build the index if it doesn't exist yet (auto-build on first startup)."""
    from ..config import settings
    from ..providers import get_embedding_provider
    from ..ingestion.index_builder import IndexBuilder

    index_dir = Path(settings.INDEX_DIR)
    if (index_dir / "chunks.jsonl").exists() and (index_dir / "embeddings.npy").exists():
        return  # Index already built

    pdf_path = Path(settings.PDF_PATH)
    if not pdf_path.exists():
        logger.warning(
            "Index not found and PDF not found at %s — "
            "place the PDF and run `python -m scripts.build_index` manually.",
            pdf_path,
        )
        return

    logger.info("Index not found. Building index from %s …", pdf_path)
    try:
        embed = get_embedding_provider()
        builder = IndexBuilder(pdf_path, embed)
        info = await builder.build(verbose=True)
        logger.info("Index built: %d chunks.", info.get("chunk_count", 0))
    except Exception as e:
        logger.error("Auto-build failed: %s — start the server without auto-build and run manually.", e)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting RAG agent API (provider=%s, embed=%s)…",
                __import__("app.config", fromlist=["settings"]).settings.MODEL_PROVIDER,
                __import__("app.config", fromlist=["settings"]).settings.EMBED_PROVIDER)

    # Auto-build index if missing
    await _ensure_index_built()

    # Initialize QA service
    from ..services.qa_service import QAService
    qa = QAService()
    try:
        qa.setup()
        logger.info("QA service ready.")
    except RuntimeError as e:
        logger.warning("QA service not ready: %s — build the index first.", e)

    app.state.qa_service = qa
    yield
    logger.info("RAG agent API shut down.")


app = FastAPI(
    title="RAG Agent — AI Strategy 2030",
    description="Local RAG agent for the Russian AI Strategy 2030 document",
    version="1.0.0",
    lifespan=lifespan,
)

# Static files
static_dir = Path(__file__).parent / "static"
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# Routes
app.include_router(router)
