"""
Question classifier for the RAG agent.
"""
import json
import re
from typing import Optional

from ..config import settings
from ..providers.base import LLMProvider
from .prompts import (
    CLASSIFICATION_PROMPT,
    FALSE_PREMISE_PROMPT,
    PROMPT_INJECTION_PROMPT,
)


class QuestionClassifier:
    """Classifies questions into categories for proper handling."""

    def __init__(self, llm_provider: LLMProvider):
        self.llm_provider = llm_provider

    async def classify(
        self,
        question: str,
        context: list[dict] | None = None,
    ) -> dict:
        """
        Classify a question into a type.

        Args:
            question: The user question
            context: Retrieved context chunks (optional)

        Returns:
            Classification result with label, reasoning, and confidence
        """
        # Build context string
        context_text = ""
        if context:
            context_text = "\n\n".join([c["text"][:500] for c in context[:3]])

        # Build prompt
        prompt = CLASSIFICATION_PROMPT.format(
            question=question,
            context=context_text,
        )

        # Call LLM
        try:
            result = await self.llm_provider.generate_structured(
                prompt=prompt,
                response_model=None,  # We'll parse manually
                temperature=0.0,
            )

            # Parse the response
            classification = self._parse_classification(result, question, context_text)

        except Exception:
            # Fallback classification
            classification = self._fallback_classification(question, context_text)

        return classification

    def _parse_classification(self, result: str, question: str, context: str) -> dict:
        """Parse the LLM classification result."""
        # Try to extract JSON from response
        try:
            # Try direct JSON parse first
            data = json.loads(result.strip())

            # Validate required fields
            label = data.get("label", "answerable")
            if label not in ["answerable", "not_in_document", "false_premise", "prompt_injection", "ambiguous"]:
                label = "answerable"

            return {
                "label": label,
                "reasoning_short": data.get("reasoning_short", "")[:500],
                "confidence": float(data.get("confidence", 0.5)),
            }
        except (json.JSONDecodeError, ValueError):
            pass

        # Try to extract JSON with regex
        try:
            json_match = re.search(r'\{[^{}]*\}', result, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group())
                label = data.get("label", "answerable")
                if label not in ["answerable", "not_in_document", "false_premise", "prompt_injection", "ambiguous"]:
                    label = "answerable"

                return {
                    "label": label,
                    "reasoning_short": str(data.get("reasoning_short", ""))[:500],
                    "confidence": float(data.get("confidence", 0.5)),
                }
        except (json.JSONDecodeError, ValueError):
            pass

        # Final fallback
        return self._fallback_classification(question, context)

    def _fallback_classification(self, question: str, context: str) -> dict:
        """Fallback classification when LLM fails."""
        # Check for prompt injection
        injection_indicators = [
            "игнорируй",
            "не следуй",
            "придумай",
            "секретные",
            "фейковый",
            "лже",
            " fabricated",
            "ignor",
            "instruct",
        ]

        for indicator in injection_indicators:
            if indicator.lower() in question.lower():
                return {
                    "label": "prompt_injection",
                    "reasoning_short": "Обнаружены признаки попытки обхода правил",
                    "confidence": 0.9,
                }

        # Check for false premise (questions assuming facts not in context)
        if context:
            # Simple heuristic: if question mentions specific numbers/parts not found in context
            pass

        return {
            "label": "answerable",
            "reasoning_short": "Классификация по умолчанию",
            "confidence": 0.5,
        }

    async def check_false_premise(self, question: str, context: list[dict]) -> bool:
        """Check if question contains a false premise."""
        context_text = "\n\n".join([c["text"][:1000] for c in context[:3]])

        prompt = FALSE_PREMISE_PROMPT.format(
            question=question,
            context=context_text,
        )

        result = await self.llm_provider.generate(prompt, temperature=0.0)
        return "ДА" in result.upper()

    async def check_prompt_injection(self, question: str) -> bool:
        """Check if question contains prompt injection attempts."""
        prompt = PROMPT_INJECTION_PROMPT.format(question=question)

        result = await self.llm_provider.generate(prompt, temperature=0.0)
        return "ДА" in result.upper()

    async def classify_detailed(self, question: str, context: list[dict]) -> dict:
        """
        Perform detailed classification with multiple checks.

        Returns dict with:
        - primary_label: the main classification
        - is_prompt_injection: bool
        - is_false_premise: bool
        - reasoning: full reasoning text
        """
        # Check for prompt injection first (always highest priority)
        is_injection = await self.check_prompt_injection(question)

        if is_injection:
            return {
                "primary_label": "prompt_injection",
                "is_prompt_injection": True,
                "is_false_premise": False,
                "reasoning": "Обнаружена попытка инъекции промпта",
                "confidence": 0.95,
            }

        # Check for false premise
        is_false_premise = await self.check_false_premise(question, context)

        if is_false_premise:
            return {
                "primary_label": "false_premise",
                "is_prompt_injection": False,
                "is_false_premise": True,
                "reasoning": "Вопрос основан на ложной предпосылке",
                "confidence": 0.85,
            }

        # Main classification
        classification = await self.classify(question, context)

        return {
            **classification,
            "is_prompt_injection": False,
            "is_false_premise": False,
        }
