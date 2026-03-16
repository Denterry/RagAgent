"""Hashing utilities."""
import hashlib
from pathlib import Path


def hash_file(path: str | Path, algorithm: str = "sha256") -> str:
    """Compute hash of a file."""
    h = hashlib.new(algorithm)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_string(s: str, algorithm: str = "sha256") -> str:
    """Compute hash of a string."""
    return hashlib.new(algorithm, s.encode("utf-8")).hexdigest()


def short_hash(s: str, length: int = 12) -> str:
    """Compute a short hash of a string."""
    return hash_string(s)[:length]
