"""
Post-processing module for RAG answers.
"""
import re

from ..config import settings
from ..providers.base import LLMProvider
from .prompts import POSTPROCESS_PROMPT


class AnswerPostprocessor:
    """Post-processes and cleans up answers."""

    def __init__(self, llm_provider: LLMProvider):
        self.llm_provider = llm_provider

    async def postprocess(self, answer: str) -> str:
        """
        Post-process an answer to make it concise and clean.

        Args:
            answer: Raw answer from LLM

        Returns:
            Cleaned answer string
        """
        # Remove very long answers
        if len(answer) > 1000:
            answer = await self._trim_answer(answer)

        # Remove water phrases
        answer = self._remove_water(answer)

        # Normalize spacing
        answer = self._normalize_spacing(answer)

        # Fix punctuation
        answer = self._fix_punctuation(answer)

        # Ensure short answer (1-3 sentences)
        answer = self._ensure_conciseness(answer)

        return answer.strip()

    async def _trim_answer(self, answer: str) -> str:
        """Trim overly long answers."""
        # Try to get first 2-3 sentences
        sentences = re.split(r'[.!?]+', answer)
        if len(sentences) > 3:
            return ". ".join(sentences[:3]) + "."
        return answer

    def _remove_water(self, answer: str) -> str:
        """Remove filler phrases from the start of each line."""
        # These patterns match water prefixes — we strip them from the line
        # rather than dropping the whole line (to preserve content after the prefix)
        water_prefix_patterns = [
            r"^[^\w]*согласно[^\w]+документу[^\w,]*[,:]?\s*",
            r"^[^\w]*в[^\w]+документе[^\w]+сказано[^\w,]*[,:]?\s*",
            r"^[^\w]*как[^\w]+указано[^\w]+в[^\w]+документе[^\w,]*[,:]?\s*",
            r"^[^\w]*как[^\w]+сообщается[^\w,]*[,:]?\s*",
            r"^[^\w]*на[^\w]+основании[^\w]+документа[^\w,]*[,:]?\s*",
            r"^[^\w]*на[^\w]+основе[^\w]+анализа[^\w,]*[,:]?\s*",
            r"^[^\w]*на[^\w]+основе[^\w]+контекста[^\w,]*[,:]?\s*",
            r"^[^\w]*в[^\w]+контексте[^\w]+сказано[^\w,]*[,:]?\s*",
            r"^[^\w]*документ[^\w]+указывает[^\w]+что[^\w,]*[,:]?\s*",
            r"^[^\w]*документ[^\w]+содержит[^\w]+информацию[^\w,]*[,:]?\s*",
        ]
        # Whole-line patterns — lines that are pure filler with no content
        water_line_patterns = [
            r"^[^\w]*ответ[^\w]*$",
            r"^[^\w]*отвечаю[^\w]*$",
            r"^[^\w]*на[^\w]+ваш[^\w]+вопрос[^\w]*$",
            r"^[^\w]*формулировка[^\w]*$",
        ]

        result_lines = []
        for line in answer.split("\n"):
            line_stripped = line.strip()
            if not line_stripped:
                continue

            # Skip pure-filler lines
            skip = any(
                re.match(p, line_stripped, re.IGNORECASE)
                for p in water_line_patterns
            )
            if skip:
                continue

            # Strip water prefixes
            for pattern in water_prefix_patterns:
                new_line = re.sub(pattern, "", line_stripped, flags=re.IGNORECASE)
                if new_line != line_stripped:
                    line_stripped = new_line.strip()
                    # Capitalize after stripping
                    if line_stripped:
                        line_stripped = line_stripped[0].upper() + line_stripped[1:]
                    break

            if line_stripped:
                result_lines.append(line_stripped)

        return "\n".join(result_lines)

    def _normalize_spacing(self, answer: str) -> str:
        """Normalize whitespace and spacing."""
        # Remove multiple spaces
        answer = re.sub(r" +", " ", answer)
        # Remove spaces before punctuation
        answer = re.sub(r" +([.,!?;:])", r"\1", answer)
        # Fix spacing after punctuation
        answer = re.sub(r"([.,!?;:])([А-ЯA-Z])", r"\1 \2", answer)
        return answer

    def _fix_punctuation(self, answer: str) -> str:
        """Fix punctuation issues."""
        # Ensure answer ends with period if it looks like a statement
        answer = answer.strip()
        if answer and not answer[-1] in ".!?":
            # Only add period if it's not a question
            if not answer.endswith("?"):
                answer += "."
        return answer

    def _ensure_conciseness(self, answer: str) -> str:
        """Ensure answer is concise (1-3 sentences)."""
        sentences = re.split(r'[.!?]+', answer)
        if len(sentences) <= 3:
            return answer

        # Keep first 2-3 sentences
        return ". ".join(sentences[:3]) + "."

    async def postprocess_with_reasoning(
        self,
        answer: str,
        question_type: str,
    ) -> dict:
        """
        Post-process answer with reasoning for special cases.

        Returns dict with:
        - answer: cleaned answer
        - reasoning: explanation for special handling
        - was_modified: whether answer was changed
        """
        original_answer = answer
        answer = await self.postprocess(answer)

        return {
            "answer": answer,
            "reasoning": f"Question type: {question_type}",
            "was_modified": answer != original_answer,
        }


async def postprocess_answer(
    llm_provider: LLMProvider,
    answer: str,
) -> str:
    """Convenience function to postprocess an answer."""
    postprocessor = AnswerPostprocessor(llm_provider)
    return await postprocessor.postprocess(answer)
