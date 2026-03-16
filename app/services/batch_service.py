"""
Batch service — process a CSV/XLSX of questions and export results.
"""
import logging
from pathlib import Path

import pandas as pd

from ..config import settings
from .qa_service import QAService

logger = logging.getLogger("rag_agent.batch_service")


def _read_input_file(path: str | Path) -> pd.DataFrame:
    """Read CSV, XLS, or XLSX input file. Must have a 'question' column."""
    p = Path(path)
    suffix = p.suffix.lower()

    if suffix == ".csv":
        df = pd.read_csv(p, encoding="utf-8-sig")
    elif suffix in (".xls", ".xlsx"):
        df = pd.read_excel(p)
    else:
        raise ValueError(f"Unsupported input file format: {suffix}. Use .csv, .xls, or .xlsx")

    if "question" not in df.columns:
        raise ValueError(f"Input file must have a 'question' column. Found: {list(df.columns)}")

    return df


class BatchService:
    """Process a batch of questions and export answers to XLSX."""

    def __init__(self, qa_service: QAService | None = None) -> None:
        self.qa_service = qa_service or QAService()

    async def run(
        self,
        input_file: str | Path,
        surname: str,
        name: str,
        debug: bool = False,
    ) -> Path:
        """
        Process all questions from input_file and save to output XLSX.

        Returns the path to the output file.
        """
        self.qa_service._ensure_initialized()

        df = _read_input_file(input_file)
        total = len(df)
        logger.info("Starting batch: %d questions from %s", total, input_file)

        results: list[dict] = []
        failed = 0

        for idx, row in df.iterrows():
            question = str(row.get("question", "")).strip()
            if not question:
                logger.warning("Row %d: empty question, skipping.", idx)
                failed += 1
                results.append({
                    "question": "",
                    "answer": "",
                    "question_type": "skipped",
                })
                continue

            try:
                response = await self.qa_service.ask(question, debug=debug)
                result: dict = {
                    "question": question,
                    "answer": response.answer,
                    "question_type": response.question_type.value,
                }

                if debug and response.retrieved_chunks:
                    result["retrieved_chunk_ids"] = ", ".join(
                        c.chunk_id for c in response.retrieved_chunks
                    )
                    result["top_retrieval_score"] = (
                        response.retrieved_chunks[0].final_score
                        if response.retrieved_chunks
                        else 0.0
                    )

                results.append(result)
                logger.info("[%d/%d] ✓ %s → %s", idx + 1, total, question[:50], response.question_type.value)

            except Exception as e:
                logger.error("[%d/%d] ✗ Error on question '%s': %s", idx + 1, total, question[:50], e)
                failed += 1
                results.append({
                    "question": question,
                    "answer": f"Ошибка обработки: {e}",
                    "question_type": "error",
                })

        # Build output DataFrame
        out_df = pd.DataFrame(results)

        # Output file path
        output_dir = Path(settings.OUTPUT_DIR)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"test_set_{surname}_{name}.xlsx"

        # Save minimal xlsx (just question + answer columns)
        minimal_df = out_df[["question", "answer"]].copy()
        minimal_df.to_excel(output_path, index=False)

        logger.info(
            "Batch complete: %d processed, %d failed. Output: %s",
            total - failed,
            failed,
            output_path,
        )

        # Also save debug CSV if requested
        if debug:
            debug_path = output_dir / f"debug_{surname}_{name}.csv"
            out_df.to_csv(debug_path, index=False, encoding="utf-8-sig")
            logger.info("Debug CSV saved: %s", debug_path)

        return output_path

    def get_stats(self, results: list[dict]) -> dict:
        """Compute basic stats from results."""
        from collections import Counter
        type_counts = Counter(r.get("question_type", "unknown") for r in results)
        return {
            "total": len(results),
            "by_type": dict(type_counts),
        }
