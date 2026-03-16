"""
Script to run batch Q&A and export results to XLSX.

Usage:
    python -m scripts.run_batch --input data/generated/test_questions.csv --surname Тодоров --name Денис
    python -m scripts.run_batch --input data/generated/test_questions.csv --surname Тодоров --name Денис --debug
"""
import asyncio
import sys
from pathlib import Path

import typer

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.logging_config import setup_logging
from app.services.qa_service import QAService
from app.services.batch_service import BatchService

app = typer.Typer(add_completion=False)


@app.command()
def main(
    input: Path = typer.Option(..., "--input", "-i", help="Input CSV/XLSX with questions."),
    surname: str = typer.Option(..., "--surname", "-s", help="Author surname for output filename."),
    name: str = typer.Option(..., "--name", "-n", help="Author name for output filename."),
    debug: bool = typer.Option(False, "--debug", "-d", help="Save debug CSV with retrieval info."),
) -> None:
    """Run batch Q&A and export answers to XLSX."""
    setup_logging()

    if not input.exists():
        typer.echo(f"[ERROR] Input file not found: {input}", err=True)
        raise typer.Exit(code=1)

    qa = QAService()
    batch = BatchService(qa)

    async def run():
        output_path = await batch.run(
            input_file=input,
            surname=surname,
            name=name,
            debug=debug,
        )
        typer.echo(f"\n✓ Batch complete.")
        typer.echo(f"  Output: {output_path}")

    asyncio.run(run())


if __name__ == "__main__":
    app()
