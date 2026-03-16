"""
Script to ask a single question to the RAG agent.

Usage:
    python -m scripts.ask --question "Какие федеральные законы составляют правовую основу Стратегии?"
    python -m scripts.ask --question "..." --debug
"""
import asyncio
import sys
from pathlib import Path

import typer

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.logging_config import setup_logging
from app.services.qa_service import QAService

app = typer.Typer(add_completion=False)


@app.command()
def main(
    question: str = typer.Option(..., "--question", "-q", help="The question to ask."),
    debug: bool = typer.Option(False, "--debug", "-d", help="Show retrieval debug info."),
) -> None:
    """Ask a single question to the RAG agent."""
    setup_logging()

    qa = QAService()

    async def run():
        response = await qa.ask(question.strip(), debug=debug)

        typer.echo("")
        typer.echo(f"Question : {question}")
        typer.echo(f"Type     : {response.question_type.value}")
        typer.echo(f"Answer   : {response.answer}")

        if debug and response.retrieved_chunks:
            typer.echo("\n── Retrieval Debug ──────────────────────────────")
            for i, chunk in enumerate(response.retrieved_chunks, 1):
                typer.echo(
                    f"  [{i}] {chunk.chunk_id} | "
                    f"pages {chunk.page_start}-{chunk.page_end} | "
                    f"dense={chunk.dense_score:.3f} | "
                    f"lex={chunk.lexical_score:.3f} | "
                    f"final={chunk.final_score:.3f}"
                )
                typer.echo(f"      {chunk.text[:200].strip()}…")

    asyncio.run(run())


if __name__ == "__main__":
    app()
