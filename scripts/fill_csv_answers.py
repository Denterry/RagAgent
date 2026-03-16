"""
One-off script: read questions from the root CSV, run each through QAService,
write back the answers into the 'answers' column.
"""
import asyncio
import sys
from pathlib import Path

# Run from rag_agent/ directory
ROOT = Path(__file__).parent.parent
CSV_PATH = ROOT.parent / "test_set_Тодоров_Денис.csv"

sys.path.insert(0, str(ROOT))

import pandas as pd
from app.services.qa_service import QAService


async def main() -> None:
    df = pd.read_csv(CSV_PATH)
    print(f"Loaded {len(df)} questions from {CSV_PATH}")

    service = QAService()
    service.setup()

    answers: list[str] = []
    for i, row in df.iterrows():
        question = str(row["question"]).strip()
        print(f"\n[{int(i)+1}/{len(df)}] Q: {question[:80]}")
        try:
            response = await service.ask(question)
            answer = response.answer
        except Exception as exc:
            answer = f"ERROR: {exc}"
        print(f"    A: {answer[:120]}")
        answers.append(answer)

    df["answers"] = answers
    df.to_csv(CSV_PATH, index=False)
    print(f"\nDone. Answers written to {CSV_PATH}")


if __name__ == "__main__":
    asyncio.run(main())
