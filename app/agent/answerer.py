"""
Answer generator for the RAG agent.
"""
from ..config import settings
from ..providers.base import LLMProvider
from .prompts import SYSTEM_PROMPT, ANSWER_PROMPT


class AnswerGenerator:
    """Generates answers from retrieved context."""

    def __init__(self, llm_provider: LLMProvider):
        self.llm_provider = llm_provider

    async def generate_answer(
        self,
        question: str,
        context: list[dict],
        temperature: float | None = None,
    ) -> str:
        """
        Generate an answer based on the question and retrieved context.

        Args:
            question: User's question
            context: List of retrieved chunks with scores
            temperature: Optional temperature override

        Returns:
            Generated answer string
        """
        # Build context string
        context_text = self._build_context_string(context)

        # Build prompt
        prompt = ANSWER_PROMPT.format(
            question=question,
            context=context_text,
        )

        # Call LLM
        answer = await self.llm_provider.generate(
            prompt=prompt,
            system_prompt=SYSTEM_PROMPT,
            temperature=temperature if temperature is not None else settings.TEMPERATURE,
            max_tokens=settings.MAX_ANSWER_TOKENS,
        )

        return answer

    def _build_context_string(self, context: list[dict]) -> str:
        """Build a formatted context string from chunks."""
        if not context:
            return "(Нет доступного контекста)"

        chunks_text = []
        for i, chunk in enumerate(context, 1):
            chunk_text = chunk.get("text", "")
            page_info = f"[стр. {chunk.get('page_start', '?')}"
            if chunk.get("page_end") != chunk.get("page_start"):
                page_info += f"-{chunk.get('page_end', '?')}"
            page_info += "]"

            chunks_text.append(f"Фрагмент {i} ({page_info}):\n{chunk_text[:1000]}")

        return "\n\n".join(chunks_text)

    async def generate_answer_detailed(
        self,
        question: str,
        context: list[dict],
        question_type: str,
        temperature: float | None = None,
    ) -> tuple[str, dict]:
        """
        Generate answer with additional metadata.

        Returns:
            Tuple of (answer, metadata)
        """
        answer = await self.generate_answer(question, context, temperature)

        metadata = {
            "answer_length": len(answer),
            "context_chunks_used": len(context),
            "question_type": question_type,
        }

        return answer, metadata


# Simple answer generation without classification (for answerable questions)
async def generate_simple_answer(
    llm_provider: LLMProvider,
    question: str,
    context: list[dict],
) -> str:
    """Generate a simple answer without complex processing."""
    generator = AnswerGenerator(llm_provider)
    return await generator.generate_answer(question, context)
