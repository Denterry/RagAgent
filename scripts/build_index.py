"""
Script to build or rebuild the RAG index from a PDF.

Usage:
    python -m scripts.build_index --pdf data/raw/Домашнее задание.pdf
    python -m scripts.build_index --pdf data/raw/Домашнее задание.pdf --force
"""
import asyncio
import sys
from pathlib import Path

import typer

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.logging_config import setup_logging
from app.config import settings
from app.providers import get_embedding_provider
from app.ingestion.index_builder import IndexBuilder

app = typer.Typer(add_completion=False)


@app.command()
def main(
    pdf: Path = typer.Option(
        None,
        help="Path to the PDF file. Defaults to PDF_PATH from config.",
    ),
    force: bool = typer.Option(False, "--force", "-f", help="Force rebuild even if index is up to date."),
    verbose: bool = typer.Option(True, help="Show progress output."),
) -> None:
    """Build the RAG index from a PDF file."""
    setup_logging()

    pdf_path = pdf or Path(settings.PDF_PATH)
    if not pdf_path.exists():
        typer.echo(f"[ERROR] PDF not found: {pdf_path}", err=True)
        raise typer.Exit(code=1)

    typer.echo(f"Building index from: {pdf_path}")

    embed = get_embedding_provider()
    builder = IndexBuilder(pdf_path, embed)

    info = asyncio.run(builder.build(force_rebuild=force, verbose=verbose))

    typer.echo("")
    typer.echo("✓ Index ready.")
    typer.echo(f"  Chunks:      {info.get('chunk_count', '?')}")
    typer.echo(f"  Embed model: {info.get('embed_model', '?')}")
    typer.echo(f"  Index dir:   {settings.INDEX_DIR}")


if __name__ == "__main__":
    app()
