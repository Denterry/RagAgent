"""
Text chunking module for RAG.
"""
import hashlib
import re
from typing import Optional


class TextChunker:
    """Chunk text into overlapping segments with metadata."""

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_text(
        self,
        text: str,
        page_number: int,
        source: str,
        chunk_id_prefix: Optional[str] = None,
    ) -> list[dict]:
        """
        Chunk text into overlapping segments.

        Args:
            text: Input text to chunk
            page_number: Source page number (1-indexed)
            source: Source document name
            chunk_id_prefix: Optional prefix for chunk IDs

        Returns:
            List of chunk dictionaries with metadata
        """
        chunks = []
        chunk_id_counter = 0

        # Split into paragraphs first to preserve structure
        paragraphs = self._split_into_paragraphs(text)

        current_chunk = ""
        current_pages = set()
        char_start = 0

        for paragraph in paragraphs:
            paragraph_text = paragraph["text"]
            paragraph_start = paragraph["start_char"]

            # Calculate actual character position in original text
            if not current_chunk:
                char_start = paragraph_start

            # Try to add paragraph to current chunk
            test_chunk = current_chunk + (" " if current_chunk else "") + paragraph_text

            if len(test_chunk) <= self.chunk_size:
                current_chunk = test_chunk
                current_pages.add(page_number)
            else:
                # Save current chunk if non-empty
                if current_chunk:
                    chunk = self._create_chunk(
                        text=current_chunk,
                        chunk_id=chunk_id_counter,
                        page_start=min(current_pages),
                        page_end=max(current_pages),
                        char_start=char_start,
                        char_end=paragraph_start - 1,
                        source=source,
                        chunk_id_prefix=chunk_id_prefix,
                    )
                    chunks.append(chunk)
                    chunk_id_counter += 1

                # Start new chunk with this paragraph
                current_chunk = paragraph_text
                current_pages = {page_number}
                char_start = paragraph_start

                # Handle paragraphs longer than chunk_size
                if len(paragraph_text) > self.chunk_size:
                    # Split long paragraph
                    long_chunks = self._split_long_paragraph(
                        paragraph_text,
                        page_number,
                        source,
                        chunk_id_prefix,
                        chunk_id_counter,
                        paragraph_start,
                    )
                    chunks.extend(long_chunks)
                    chunk_id_counter += len(long_chunks)
                    current_chunk = ""
                    current_pages = set()

        # Don't forget the last chunk
        if current_chunk:
            chunk = self._create_chunk(
                text=current_chunk,
                chunk_id=chunk_id_counter,
                page_start=min(current_pages) if current_pages else page_number,
                page_end=max(current_pages) if current_pages else page_number,
                char_start=char_start,
                char_end=paragraph_start + len(paragraph_text) - 1,
                source=source,
                chunk_id_prefix=chunk_id_prefix,
            )
            chunks.append(chunk)

        return chunks

    def _split_into_paragraphs(self, text: str) -> list[dict]:
        """Split text into paragraphs with position tracking."""
        paragraphs = []
        lines = text.split("\n")
        current_pos = 0

        for line in lines:
            paragraph_text = line
            paragraphs.append({
                "text": paragraph_text,
                "start_char": current_pos,
                "end_char": current_pos + len(paragraph_text),
            })
            current_pos += len(paragraph_text) + 1  # +1 for newline

        return paragraphs

    def _split_long_paragraph(
        self,
        text: str,
        page_number: int,
        source: str,
        chunk_id_prefix: Optional[str],
        start_id: int,
        char_start: int,
    ) -> list[dict]:
        """Split a paragraph that's longer than chunk_size."""
        chunks = []
        words = text.split()
        current_words = []
        current_pos = char_start

        for word in words:
            test_text = " ".join(current_words + [word])
            if len(test_text) <= self.chunk_size:
                current_words.append(word)
            else:
                if current_words:
                    chunk_text = " ".join(current_words)
                    chunk = self._create_chunk(
                        text=chunk_text,
                        chunk_id=start_id + len(chunks),
                        page_start=page_number,
                        page_end=page_number,
                        char_start=char_start,
                        char_end=char_start + len(chunk_text) - 1,
                        source=source,
                        chunk_id_prefix=chunk_id_prefix,
                    )
                    chunks.append(chunk)
                    char_start += len(chunk_text) + 1

                # Start new chunk with current word
                current_words = [word]

        # Don't forget the last part
        if current_words:
            chunk_text = " ".join(current_words)
            chunk = self._create_chunk(
                text=chunk_text,
                chunk_id=start_id + len(chunks),
                page_start=page_number,
                page_end=page_number,
                char_start=char_start,
                char_end=char_start + len(chunk_text) - 1,
                source=source,
                chunk_id_prefix=chunk_id_prefix,
            )
            chunks.append(chunk)

        return chunks

    def _create_chunk(
        self,
        text: str,
        chunk_id: int,
        page_start: int,
        page_end: int,
        char_start: int,
        char_end: int,
        source: str,
        chunk_id_prefix: Optional[str] = None,
    ) -> dict:
        """Create a chunk dictionary with metadata."""
        # Generate chunk ID
        if chunk_id_prefix:
            cid = f"{chunk_id_prefix}_{chunk_id:06d}"
        else:
            cid = f"chunk_{chunk_id:06d}"

        # Create unique hash for deduplication
        text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]

        return {
            "chunk_id": cid,
            "text": text,
            "page_start": page_start,
            "page_end": page_end,
            "char_len": len(text),
            "source": source,
            "text_hash": text_hash,
            "char_start": char_start,
            "char_end": char_end,
        }
