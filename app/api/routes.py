"""
API routes for the RAG agent.
"""
import asyncio
import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from ..config import settings
from ..models.schemas import QARequest, QAResponse, BatchRequest, BatchResponse

router = APIRouter()
templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))
logger = logging.getLogger("rag_agent.routes")


def _get_qa_service(request: Request):
    """Get the QA service from app state."""
    return request.app.state.qa_service


# ── Pages ──────────────────────────────────────────────────────────────────────

@router.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """Serve the main UI page."""
    return templates.TemplateResponse("index.html", {"request": request})


# ── API endpoints ──────────────────────────────────────────────────────────────

@router.get("/health")
async def health(request: Request):
    """Health check."""
    qa = _get_qa_service(request)
    return {
        "status": "ok",
        "provider": settings.MODEL_PROVIDER,
        "llm_model": settings.LLM_MODEL,
        "embed_model": settings.EMBED_MODEL,
        "index_loaded": qa._initialized,
    }


@router.post("/api/ask", response_model=QAResponse)
async def ask(request: Request, body: QARequest):
    """Process a question and return an answer."""
    qa = _get_qa_service(request)

    if not body.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        response = await qa.ask(body.question.strip(), debug=body.debug)
        return response
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.exception("Unexpected error processing question: %s", e)
        raise HTTPException(status_code=500, detail="Internal server error.")


@router.post("/api/rebuild-index")
async def rebuild_index(request: Request):
    """Rebuild the vector index from the PDF."""
    from ..providers import get_embedding_provider
    from ..ingestion.index_builder import IndexBuilder

    pdf_path = Path(settings.PDF_PATH)
    if not pdf_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"PDF not found: {pdf_path}. Place the PDF at that path first.",
        )

    try:
        embed = get_embedding_provider()
        builder = IndexBuilder(pdf_path, embed)
        info = await builder.build(force_rebuild=True, verbose=False)

        # Re-initialize QA service
        qa = _get_qa_service(request)
        qa._initialized = False
        qa.retriever = None
        qa.setup()

        return {
            "status": "ok",
            "chunk_count": info.get("chunk_count"),
            "embed_model": info.get("embed_model"),
        }
    except Exception as e:
        logger.exception("Index rebuild failed: %s", e)
        raise HTTPException(status_code=500, detail=f"Index rebuild failed: {e}")


@router.post("/api/run-batch", response_model=BatchResponse)
async def run_batch(request: Request, body: BatchRequest):
    """Run batch processing on a file of questions."""
    from ..services.batch_service import BatchService

    input_path = Path(body.input_file)
    if not input_path.exists():
        raise HTTPException(status_code=404, detail=f"Input file not found: {input_path}")

    qa = _get_qa_service(request)
    batch = BatchService(qa)

    try:
        output_path = await batch.run(
            input_file=input_path,
            surname=body.surname,
            name=body.name,
            debug=body.debug,
        )

        # Count questions from input
        import pandas as pd
        df_in = pd.read_csv(input_path) if input_path.suffix == ".csv" else pd.read_excel(input_path)
        total = len(df_in)

        return BatchResponse(
            output_file=str(output_path),
            total_questions=total,
            processed_questions=total,
            failed_questions=0,
        )
    except Exception as e:
        logger.exception("Batch run failed: %s", e)
        raise HTTPException(status_code=500, detail=f"Batch failed: {e}")


@router.post("/api/debug-retrieval")
async def debug_retrieval_endpoint(request: Request, body: QARequest):
    """Return full retrieval debug info for a question."""
    qa = _get_qa_service(request)
    if not body.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    try:
        info = await qa.debug_retrieval(body.question.strip())
        return info
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
