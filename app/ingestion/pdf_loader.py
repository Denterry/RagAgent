"""
PDF loading and text extraction module.
"""
import hashlib
from pathlib import Path
from typing import Optional

import fitz  # PyMuPDF


class PDFLoader:
    """Loader for PDF documents with metadata tracking."""

    def __init__(self, pdf_path: str | Path):
        self.pdf_path = Path(pdf_path)
        self._file_hash: Optional[str] = None

        if not self.pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {self.pdf_path}")

    @property
    def file_hash(self) -> str:
        """Calculate SHA256 hash of the PDF file."""
        if self._file_hash is None:
            sha256_hash = hashlib.sha256()
            with open(self.pdf_path, "rb") as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    sha256_hash.update(chunk)
            self._file_hash = sha256_hash.hexdigest()
        return self._file_hash

    def load_pages(self) -> list[dict]:
        """
        Load and extract text from PDF pages.

        Returns:
            List of dicts with 'page_number', 'text', and 'source' fields.
        """
        pages = []
        doc = fitz.open(self.pdf_path)

        try:
            for page_num in range(len(doc)):
                page = doc[page_num]
                text = page.get_text("text")

                # Clean up text artifacts
                text = self._clean_text(text)

                pages.append({
                    "page_number": page_num + 1,  # 1-indexed
                    "text": text,
                    "source": self.pdf_path.name,
                })
        finally:
            doc.close()

        return pages

    def _clean_text(self, text: str) -> str:
        """Clean up text artifacts from PDF extraction."""
        # Remove multiple consecutive newlines (keep max 2)
        import re
        text = re.sub(r"\n\s*\n", "\n\n", text)

        # Normalize whitespace (but keep paragraphs)
        lines = text.split("\n")
        cleaned_lines = []
        for line in lines:
            # Strip each line but preserve intentional line breaks
            cleaned_lines.append(line.strip())

        text = "\n".join(cleaned_lines)

        # Fix broken hyphenation (join words split across lines)
        text = re.sub(r"(\w)-\s*(\w)", r"\1\2", text)

        return text.strip()

    def get_file_info(self) -> dict:
        """Get file information."""
        stat = self.pdf_path.stat()
        return {
            "path": str(self.pdf_path),
            "size": stat.st_size,
            "hash": self.file_hash,
            "name": self.pdf_path.name,
        }
