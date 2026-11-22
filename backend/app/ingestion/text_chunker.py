"""Deterministic text chunker with complete source provenance for ArogyaSaathi.

Converts ExtractedPDFPage records into smaller searchable DocumentChunk records
while strictly preserving:
- Original source provenance (document_id, title, page_number, source_url, verification status).
- 1-based page numbering without cross-page merging.
- Character-based sliding window with word-boundary awareness.
- Deterministic, collision-resistant SHA-256 chunk identifiers.
- Complete text coverage without dropping trailing content.
- Zero network access, zero mutation of input objects, and no fabrication of content.

Chunk Overlap & Boundary Mechanics:
- When a page's text exceeds `chunk_size`, candidate chunk boundaries are placed at
  `start + chunk_size`.
- The chunker searches backwards from candidate_end for a whitespace boundary (' ', '\\n', '\\t')
  within a bounded search window (up to `min(max(chunk_overlap, int(chunk_size * 0.3), 20), chunk_size)`
  characters) to avoid breaking words.
- If no whitespace exists (e.g. an unusually long unbroken token), a hard cut is made at
  `candidate_end` to ensure forward progress without omitting text.
- If `chunk_overlap > 0`, the next chunk starts at `split_point - chunk_overlap`. If that
  point falls inside a word, the start is aligned to the beginning of that word (`wb`) to prevent
  fragmented word prefixes.
- If that target falls within or before the first word of the current chunk, the chunker advances
  to the start of the second word in the chunk (if present) or past `split_point` (if the chunk
  contained only one word), preventing 1-character re-split loops and sub-word fragmentation.
- Forward progress is guaranteed on every step (`next_start > start`), completely preventing
  infinite loops or unbounded duplicate chunks.
- Whitespace Normalization & Trimming Policy:
  Input text is trimmed of leading and trailing whitespace (`text.strip()`). Empty or whitespace-only
  inputs return `[]`. Each emitted chunk has leading and trailing whitespace stripped (`.strip()`).
  All internal whitespace sequences (spaces, tabs, newlines) and all non-whitespace characters
  within the source text are preserved in order without reordering or omission.
- Chunk IDs are computed deterministically using SHA-256 over `document_id`, `page_number`,
  `chunk_index`, and the chunk text content. Because overlap affects chunk text boundaries,
  each distinct chunk receives a unique, stable, reproducible identifier.
"""

import hashlib
import re

from app.schemas.documents import DocumentChunk, ExtractedPDFPage


class TextChunker:
    """Deterministic character-based text chunker preserving page-level provenance."""

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        preserve_table_context: bool = False,
    ) -> None:
        """Initialize the chunker with validated chunk size and overlap parameters.

        Args:
            chunk_size: Target maximum character count per chunk (> 0).
            chunk_overlap: Overlapping characters between consecutive chunks (>= 0 and < chunk_size).
            preserve_table_context: Whether to preserve table header and column labels
                on continuation chunks when a structured table spans multiple chunks on a page.

        Raises:
            ValueError: If chunk_size <= 0, chunk_overlap < 0, or chunk_overlap >= chunk_size.
            TypeError: If chunk_size or chunk_overlap are not integers, or preserve_table_context not bool.
        """
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
            raise TypeError(f"chunk_size must be an integer, got {type(chunk_size).__name__}")
        if isinstance(chunk_overlap, bool) or not isinstance(chunk_overlap, int):
            raise TypeError(f"chunk_overlap must be an integer, got {type(chunk_overlap).__name__}")
        if not isinstance(preserve_table_context, bool):
            raise TypeError(
                f"preserve_table_context must be a bool, got {type(preserve_table_context).__name__}"
            )

        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be a positive integer (> 0), got {chunk_size}")
        if chunk_overlap < 0:
            raise ValueError(f"chunk_overlap must be non-negative (>= 0), got {chunk_overlap}")
        if chunk_overlap >= chunk_size:
            raise ValueError(
                f"chunk_overlap ({chunk_overlap}) must be strictly less than "
                f"chunk_size ({chunk_size})"
            )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.preserve_table_context = preserve_table_context

    @staticmethod
    def extract_table_header(text: str) -> str | None:
        """Extract table header and column labels from structured page text.

        Identifies table introduction lines (e.g., 'Table:', 'ANNEXURE') and column
        specifications up to data row markers without fabricating content.

        Args:
            text: Raw extracted page text.

        Returns:
            Extracted table header string or None if no table header detected.
        """
        if not text or not text.strip():
            return None
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        header_lines: list[str] = []
        in_table_header = False

        for line in lines:
            if not in_table_header:
                if re.match(r"^(Table\s*[:\d]|ANNEXURE\s+\d+)", line, re.IGNORECASE):
                    in_table_header = True
                    header_lines.append(line)
            else:
                header_lines.append(line)
                if (
                    re.search(r"E\s+D\s+E\s+D", line)
                    or re.search(r"Break\s+up\s+of\s+activities", line, re.IGNORECASE)
                    or re.search(r"Essential\s+Desirable", line, re.IGNORECASE)
                ):
                    break
                if len(header_lines) >= 6:
                    break

        if header_lines and len(header_lines) >= 2:
            return "\n".join(header_lines)
        return None

    @staticmethod
    def generate_chunk_id(
        document_id: str,
        page_number: int,
        chunk_index: int,
        text: str,
    ) -> str:
        """Generate a deterministic, collision-resistant identifier for a text chunk.

        Combines document_id, page_number, chunk_index, and a SHA-256 digest of the chunk text.
        Guarantees stable, reproducible IDs across runs without depending on Python's hash().

        Args:
            document_id: Stable identifier of the parent document.
            page_number: 1-based page number.
            chunk_index: 0-based sequence index of the chunk on the page.
            text: Text content of the chunk.

        Returns:
            Deterministic string identifier.
        """
        payload = f"{document_id}:p{page_number}:c{chunk_index}:{text}".encode()
        digest = hashlib.sha256(payload).hexdigest()[:12]
        return f"{document_id}_p{page_number}_c{chunk_index}_{digest}"

    def split_text(self, text: str) -> list[str]:
        """Split a text string into deterministic, overlapping or non-overlapping spans.

        Preserves word boundaries near target sizes, handles long tokens gracefully,
        and never drops trailing content.

        Whitespace Normalization & Trimming Policy:
        - The input text is trimmed of leading and trailing whitespace (`text.strip()`).
        - Empty or whitespace-only inputs return an empty list (`[]`).
        - Each emitted chunk has leading and trailing whitespace stripped (`.strip()`).
        - Internal whitespace (consecutive spaces, tabs, newlines) between words is preserved.
        - Every non-whitespace character in the trimmed input is covered by at least one chunk.

        Args:
            text: Raw input text string.

        Returns:
            List of non-empty text chunk strings. Empty or whitespace-only inputs return [].
        """
        cleaned = text.strip()
        if not cleaned:
            return []

        if len(cleaned) <= self.chunk_size:
            return [cleaned]

        chunks: list[str] = []
        start = 0
        total_len = len(cleaned)

        while start < total_len:
            candidate_end = start + self.chunk_size

            # If remaining text fits entirely within chunk_size, capture it as final chunk
            if candidate_end >= total_len:
                final_chunk = cleaned[start:].strip()
                if final_chunk:
                    chunks.append(final_chunk)
                break

            # Search backwards from candidate_end for a whitespace boundary
            search_window = min(
                max(self.chunk_overlap, int(self.chunk_size * 0.3), 20), self.chunk_size
            )
            min_split = max(start + 1, candidate_end - search_window)

            split_point = -1
            for i in range(candidate_end, min_split - 1, -1):
                if cleaned[i].isspace():
                    split_point = i
                    break

            if split_point != -1:
                # Word boundary located
                chunk_str = cleaned[start:split_point].strip()
                if chunk_str:
                    chunks.append(chunk_str)

                if self.chunk_overlap > 0:
                    raw_next = split_point - self.chunk_overlap
                    # Word boundary alignment for start of next chunk
                    wb = -1
                    for i in range(raw_next, start, -1):
                        if cleaned[i].isspace():
                            wb = i + 1
                            break
                    if wb > start:
                        next_start = wb
                    else:
                        # raw_next fell within or before the first word of the current chunk.
                        # Align to the start of the second word in this chunk if one exists,
                        # preventing fragmented word prefixes and 1-character re-split loops.
                        second_word_start = -1
                        for i in range(start, split_point):
                            if cleaned[i].isspace():
                                j = i + 1
                                while j < split_point and cleaned[j].isspace():
                                    j += 1
                                if j < split_point:
                                    second_word_start = j
                                break
                        if second_word_start != -1:
                            next_start = second_word_start
                        else:
                            next_start = split_point + 1
                else:
                    next_start = split_point + 1

                while next_start < total_len and cleaned[next_start].isspace():
                    next_start += 1

                start = max(start + 1, next_start)
            else:
                # No whitespace boundary found (e.g. long unbroken token)
                # Hard-split at candidate_end to guarantee forward progress
                chunk_str = cleaned[start:candidate_end].strip()
                if chunk_str:
                    chunks.append(chunk_str)

                if self.chunk_overlap > 0:
                    start = max(start + 1, candidate_end - self.chunk_overlap)
                else:
                    start = candidate_end

        return chunks

    def chunk_page(self, page: ExtractedPDFPage) -> list[DocumentChunk]:
        """Split an ExtractedPDFPage into DocumentChunk records with complete provenance.

        Blank or whitespace-only pages yield an empty list of chunks.
        Input page objects are never mutated.

        Args:
            page: ExtractedPDFPage instance to chunk.

        Returns:
            List of DocumentChunk instances.

        Raises:
            TypeError: If page is not an instance of ExtractedPDFPage.
        """
        if not isinstance(page, ExtractedPDFPage):
            raise TypeError(f"Expected ExtractedPDFPage instance, got {type(page).__name__}")

        if not page.has_text or not page.text or not page.text.strip():
            return []

        text_spans = self.split_text(page.text)
        chunks: list[DocumentChunk] = []

        table_header_prefix: str | None = None
        if self.preserve_table_context and len(text_spans) > 1:
            extracted_hdr = self.extract_table_header(page.text)
            if extracted_hdr:
                table_header_prefix = (
                    f"Table Context (Primary Health Centre PHC/UPHC):\n{extracted_hdr}\n"
                )

        for index, span in enumerate(text_spans):
            chunk_text = span
            if table_header_prefix is not None and index > 0:
                chunk_text = f"{table_header_prefix}{span}"

            chunk_id = self.generate_chunk_id(
                document_id=page.document_id,
                page_number=page.page_number,
                chunk_index=index,
                text=chunk_text,
            )
            chunk = DocumentChunk.from_page(
                page=page,
                chunk_id=chunk_id,
                text=chunk_text,
                chunk_index=index,
            )
            chunks.append(chunk)

        return chunks

    def chunk_pages(self, pages: list[ExtractedPDFPage]) -> list[DocumentChunk]:
        """Chunk multiple ExtractedPDFPages sequentially without merging across page boundaries.

        Text from different pages is never joined into a single chunk.
        Input page objects are never mutated.

        Args:
            pages: List of ExtractedPDFPage instances.

        Returns:
            List of DocumentChunk instances in document order.

        Raises:
            TypeError: If pages is not a list or contains non-ExtractedPDFPage items.
        """
        if not isinstance(pages, list):
            raise TypeError(f"Expected list of ExtractedPDFPage, got {type(pages).__name__}")

        all_chunks: list[DocumentChunk] = []
        for page in pages:
            page_chunks = self.chunk_page(page)
            all_chunks.extend(page_chunks)

        return all_chunks
