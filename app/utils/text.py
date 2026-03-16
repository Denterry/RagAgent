"""Text processing utilities."""
import re


def normalize_whitespace(text: str) -> str:
    """Normalize whitespace: collapse spaces, limit newlines."""
    text = re.sub(r" +", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def truncate_text(text: str, max_chars: int, suffix: str = "…") -> str:
    """Truncate text to max_chars characters."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars - len(suffix)] + suffix


def split_sentences(text: str) -> list[str]:
    """Split text into sentences (approximate)."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if p]


def count_sentences(text: str) -> int:
    """Count approximate number of sentences."""
    return len(split_sentences(text))


def keep_first_sentences(text: str, n: int = 3) -> str:
    """Keep only the first n sentences of text."""
    sentences = split_sentences(text)
    if len(sentences) <= n:
        return text
    return " ".join(sentences[:n])


def remove_duplicate_sentences(text: str) -> str:
    """Remove duplicate consecutive sentences."""
    sentences = split_sentences(text)
    seen: set[str] = set()
    unique = []
    for s in sentences:
        normalized = re.sub(r"\s+", " ", s.lower().strip())
        if normalized not in seen:
            seen.add(normalized)
            unique.append(s)
    return " ".join(unique)
