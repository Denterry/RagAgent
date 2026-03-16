"""
Index builder module for RAG.
"""
import json
import os
from pathlib import Path
from typing import Optional

import numpy as np

from ..config import settings
from ..providers.base import EmbeddingProvider
from .pdf_loader import PDFLoader
from .chunker import TextChunker


class IndexBuilder:
    """Build and manage the RAG index."""

    def __init__(
        self,
        pdf_path: str | Path,
        embed_provider: EmbeddingProvider,
        index_dir: Optional[str | Path] = None,
    ):
        self.pdf_path = Path(pdf_path)
        self.embed_provider = embed_provider
        self.index_dir = Path(index_dir or settings.INDEX_DIR)
        self.output_dir = Path(settings.OUTPUT_DIR)

        # Create directories
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # File paths
        self.chunks_file = self.index_dir / "chunks.jsonl"
        self.embeddings_file = self.index_dir / "embeddings.npy"
        self.metadata_file = self.index_dir / "metadata.json"
        self.fingerprint_file = self.index_dir / "fingerprint.txt"

    def _compute_fingerprint(self, pdf_loader: PDFLoader) -> str:
        """Compute fingerprint based on PDF hash and parameters."""
        import hashlib

        params = (
            f"pdf_hash:{pdf_loader.file_hash}"
            f"|embed_model:{settings.EMBED_MODEL}"
            f"|chunk_size:{settings.CHUNK_SIZE}"
            f"|chunk_overlap:{settings.CHUNK_OVERLAP}"
        )
        return hashlib.sha256(params.encode("utf-8")).hexdigest()[:16]

    def _fingerprint_matches(self, pdf_loader: PDFLoader) -> bool:
        """Check if existing fingerprint matches current configuration."""
        if not self.fingerprint_file.exists():
            return False

        with open(self.fingerprint_file, "r") as f:
            stored_fingerprint = f.read().strip()

        return stored_fingerprint == self._compute_fingerprint(pdf_loader)

    def _save_metadata(self, metadata: dict) -> None:
        """Save index metadata."""
        with open(self.metadata_file, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

    def _save_chunks(self, chunks: list[dict]) -> None:
        """Save chunks to JSONL file."""
        with open(self.chunks_file, "w", encoding="utf-8") as f:
            for chunk in chunks:
                f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    def _save_embeddings(self, embeddings: list[list[float]]) -> None:
        """Save embeddings to numpy file."""
        arr = np.array(embeddings, dtype=np.float32)
        np.save(self.embeddings_file, arr)

    async def build(
        self,
        force_rebuild: bool = False,
        verbose: bool = True,
    ) -> dict:
        """
        Build the index from PDF.

        Args:
            force_rebuild: Ignore existing index and rebuild
            verbose: Print progress

        Returns:
            Index info dictionary
        """
        if verbose:
            print(f"Loading PDF: {self.pdf_path}")

        pdf_loader = PDFLoader(self.pdf_path)

        # Check if index exists and is valid
        if not force_rebuild and self._index_exists() and self._fingerprint_matches(pdf_loader):
            if verbose:
                print("Index up to date, loading existing index...")
            return self._load_index_info()

        # Load and chunk the document
        pages = pdf_loader.load_pages()

        if verbose:
            print(f"Extracted {len(pages)} pages")

        # Combine all text for chunking
        full_text = "\n\n".join(page["text"] for page in pages)

        # Chunk the text
        if verbose:
            print(f"Chunking text (size={settings.CHUNK_SIZE}, overlap={settings.CHUNK_OVERLAP})...")

        chunker = TextChunker(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
        )
        chunks = chunker.chunk_text(
            text=full_text,
            page_number=1,  # We'll track pages differently
            source=pdf_loader.pdf_path.name,
            chunk_id_prefix="doc",
        )

        # Fix page numbers based on actual content positions
        chunks = self._fix_page_numbers(chunks, pages)

        if verbose:
            print(f"Created {len(chunks)} chunks")

        # Generate embeddings
        if verbose:
            print(f"Generating embeddings using {settings.EMBED_MODEL}...")

        texts = [chunk["text"] for chunk in chunks]
        embeddings = []

        # Batch embeddings for efficiency
        batch_size = 32
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_embeddings = await self.embed_provider.embed_texts(batch)
            embeddings.extend(batch_embeddings)

            if verbose and (i + len(batch)) % 100 == 0:
                print(f"  Embedded {i + len(batch)}/{len(texts)} chunks")

        # Save index files
        if verbose:
            print("Saving index files...")

        self._save_chunks(chunks)
        self._save_embeddings(embeddings)

        # Save fingerprint
        fingerprint = self._compute_fingerprint(pdf_loader)
        with open(self.fingerprint_file, "w") as f:
            f.write(fingerprint)

        # Save metadata
        metadata = {
            "pdf_path": str(self.pdf_path),
            "pdf_hash": pdf_loader.file_hash,
            "embed_model": settings.EMBED_MODEL,
            "chunk_count": len(chunks),
            "chunk_size": settings.CHUNK_SIZE,
            "chunk_overlap": settings.CHUNK_OVERLAP,
            "fingerprint": fingerprint,
            "created_at": pdf_loader.get_file_info(),
        }
        self._save_metadata(metadata)

        if verbose:
            print(f"Index built successfully: {len(chunks)} chunks")

        return metadata

    def _index_exists(self) -> bool:
        """Check if index files exist."""
        return (
            self.chunks_file.exists()
            and self.embeddings_file.exists()
            and self.metadata_file.exists()
        )

    def _load_index_info(self) -> dict:
        """Load existing index metadata."""
        with open(self.metadata_file, "r", encoding="utf-8") as f:
            return json.load(f)

    def _fix_page_numbers(self, chunks: list[dict], pages: list[dict]) -> list[dict]:
        """Fix page numbers based on character positions."""
        # Build character position map for each page
        page_positions = []
        current_pos = 0
        for page in pages:
            page_positions.append({
                "page": page["page_number"],
                "start": current_pos,
                "end": current_pos + len(page["text"]),
            })
            current_pos += len(page["text"]) + 2  # +2 for \n\n

        for chunk in chunks:
            char_start = chunk.get("char_start", 0)
            char_end = chunk.get("char_end", 0)

            # Find which pages this chunk spans
            page_start = 1
            page_end = len(pages)

            for pp in page_positions:
                if pp["start"] <= char_start <= pp["end"]:
                    page_start = pp["page"]
                if pp["start"] <= char_end <= pp["end"]:
                    page_end = pp["page"]

            chunk["page_start"] = page_start
            chunk["page_end"] = page_end

        return chunks

    def load_index(self) -> tuple[list[dict], np.ndarray]:
        """Load the index from disk."""
        # Load chunks
        chunks = []
        with open(self.chunks_file, "r", encoding="utf-8") as f:
            for line in f:
                chunks.append(json.loads(line.strip()))

        # Load embeddings
        embeddings = np.load(self.embeddings_file)

        return chunks, embeddings

    def delete_index(self) -> None:
        """Delete all index files."""
        for file in [self.chunks_file, self.embeddings_file, self.metadata_file, self.fingerprint_file]:
            if file.exists():
                file.unlink()
