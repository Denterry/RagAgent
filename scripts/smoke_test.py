"""
Smoke test — verify the full pipeline end-to-end with one question.

Usage:
    python -m scripts.smoke_test
    python -m scripts.smoke_test --question "Что такое ИИ?"
"""
import asyncio
import sys
from pathlib import Path

import typer

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.logging_config import setup_logging
from app.config import settings

app = typer.Typer(add_completion=False)

SMOKE_QUESTION = "Что в Стратегии понимается под искусственным интеллектом?"


@app.command()
def main(
    question: str = typer.Option(SMOKE_QUESTION, "--question", "-q"),
    skip_llm: bool = typer.Option(False, "--skip-llm", help="Skip actual LLM call (check only config + index)."),
) -> None:
    """Smoke test the RAG pipeline."""
    setup_logging()
    passed = 0
    failed = 0

    def check(name: str, ok: bool, detail: str = "") -> None:
        nonlocal passed, failed
        if ok:
            typer.echo(f"  ✓ {name}")
            passed += 1
        else:
            typer.echo(f"  ✗ {name}" + (f": {detail}" if detail else ""))
            failed += 1

    typer.echo("\n── Smoke Test ───────────────────────────────────────────\n")

    # 1. Config
    typer.echo("[1] Config")
    check("MODEL_PROVIDER set", settings.MODEL_PROVIDER in ("ollama", "lmstudio"))
    check("LLM_MODEL set", bool(settings.LLM_MODEL))
    check("EMBED_MODEL set", bool(settings.EMBED_MODEL))

    # 2. PDF
    typer.echo("\n[2] PDF")
    pdf_path = Path(settings.PDF_PATH)
    check("PDF exists", pdf_path.exists(), str(pdf_path))

    # 3. Index
    typer.echo("\n[3] Index")
    index_dir = Path(settings.INDEX_DIR)
    chunks_file = index_dir / "chunks.jsonl"
    embeddings_file = index_dir / "embeddings.npy"
    check("chunks.jsonl exists", chunks_file.exists(), str(chunks_file))
    check("embeddings.npy exists", embeddings_file.exists(), str(embeddings_file))

    if not chunks_file.exists():
        typer.echo("\n  → Run `python -m scripts.build_index` first.\n")
        raise typer.Exit(code=1)

    # 4. Retrieval
    typer.echo("\n[4] Retrieval (loads index)")
    try:
        from app.retrieval.vector_store import VectorStore
        vs = VectorStore()
        vs.load()
        check("index loaded", True)
        check("chunk count > 0", len(vs.chunks) > 0, f"got {len(vs.chunks)}")
    except Exception as e:
        check("index loaded", False, str(e))

    if skip_llm:
        typer.echo("\n[5] LLM call — skipped (--skip-llm)")
    else:
        # 5. Full QA pipeline
        typer.echo(f"\n[5] QA pipeline (question: {question[:60]})")
        try:
            from app.services.qa_service import QAService

            async def run_qa():
                qa = QAService()
                response = await qa.ask(question, debug=False)
                return response

            response = asyncio.run(run_qa())
            check("answer generated", bool(response.answer))
            check("question_type set", bool(response.question_type))
            typer.echo(f"\n  Type  : {response.question_type.value}")
            typer.echo(f"  Answer: {response.answer[:200]}")
        except Exception as e:
            check("QA pipeline", False, str(e))

    # Summary
    typer.echo(f"\n── Result: {passed} passed, {failed} failed ─────────────────\n")
    if failed > 0:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
