"""
Hybrid ranking utilities.
The main hybrid ranking logic lives in retriever.py.
This module exposes standalone scoring functions for reuse and testing.
"""
import re


def lexical_score(query: str, text: str) -> float:
    """
    Compute lexical overlap score between query and text (Jaccard on words).
    Returns a float in [0, 1].
    """
    query_tokens = set(re.findall(r"\b\w+\b", query.lower()))
    text_tokens = set(re.findall(r"\b\w+\b", text.lower()))

    if not query_tokens:
        return 0.0

    intersection = query_tokens & text_tokens
    union = query_tokens | text_tokens
    return len(intersection) / len(union) if union else 0.0


def entity_bonus(query: str, text: str) -> float:
    """
    Bonus score for numeric and key-entity overlap.
    Returns a float in [0, 0.3].
    """
    query_numbers = set(re.findall(r"\b\d+(?:[.,]\d+)?\b", query))
    text_numbers = set(re.findall(r"\b\d+(?:[.,]\d+)?\b", text))

    if query_numbers and text_numbers:
        matches = query_numbers & text_numbers
        return min(len(matches) * 0.1, 0.3)

    return 0.0


def hybrid_score(
    dense: float,
    lexical: float,
    entity: float,
    dense_weight: float = 0.6,
    lexical_weight: float = 0.3,
    entity_weight: float = 0.1,
) -> float:
    """Combine dense, lexical, and entity scores into a single hybrid score."""
    return round(
        dense_weight * dense + lexical_weight * lexical + entity_weight * entity,
        4,
    )
