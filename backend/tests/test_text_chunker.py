"""Unit tests for deterministic text chunking with complete source provenance.

Tests cover:
1. Empty and whitespace-only pages produce no chunks.
2. Short text producing exactly one chunk.
3. Long text producing multiple chunks.
4. Exact chunk-size boundaries (chunk_size, chunk_size + 1).
5. Overlap behavior (with overlap vs overlap=0).
6. Text preservation and complete trailing-content coverage without omission.
7. Word-boundary preference avoiding splitting mid-word.
8. Long tokens without whitespace making progress without dropping text.
9. Invalid chunk size and overlap configurations (negative, zero, overlap >= size, non-int).
10. Deterministic chunk IDs across repeated runs.
11. Different source documents and page numbers producing distinct chunk IDs.
12. Correct provenance preservation (document_id, title, source_url, official, verified).
13. One-based page-number preservation.
14. No cross-page merging across page boundaries.
15. Input page objects remaining completely unmutated.
16. Invalid input types raising appropriate exceptions.
17. Synthetic demo documents cannot produce verified chunks.
"""

import pytest
from pydantic import ValidationError

from app.ingestion.text_chunker import TextChunker
from app.schemas.documents import DocumentChunk, ExtractedPDFPage


@pytest.fixture
def sample_page() -> ExtractedPDFPage:
    """Fixture providing a standard synthetic page for testing."""
    return ExtractedPDFPage(
        document_id="iphs_shc_2022",
        document_title="Indian Public Health Standards 2022 Guidelines",
        page_number=1,
        text=(
            "The Sub-Health Centre (SHC) is the most peripheral contact point between "
            "the primary health care system and the community. It is manned by a Multi-Purpose "
            "Health Worker Female (ANM) and Male. Under Ayushman Bharat, Sub-Health Centres "
            "are being upgraded to Ayushman Arogya Mandir (Health and Wellness Centres) to "
            "provide Comprehensive Primary Health Care including maternal, child health, and "
            "non-communicable disease screening."
        ),
        source_url="https://nhsrcindia.org/guidelines.pdf",
        is_official_document=True,
        is_verified=False,
    )


class TestDocumentChunkModel:
    """Tests for the DocumentChunk schema and provenance invariants."""

    def test_chunk_attributes_and_provenance(self) -> None:
        """DocumentChunk accurately retains all provenance fields."""
        chunk = DocumentChunk(
            chunk_id="doc_1_p1_c0_abc123def456",
            document_id="doc_1",
            document_title="Sample Operational Guideline",
            page_number=1,
            source_url="https://example.gov.in/doc.pdf",
            is_official_document=True,
            is_verified=False,
            text="Primary health care navigation content.",
        )
        assert chunk.chunk_id == "doc_1_p1_c0_abc123def456"
        assert chunk.document_id == "doc_1"
        assert chunk.document_title == "Sample Operational Guideline"
        assert chunk.page_number == 1
        assert chunk.source_url == "https://example.gov.in/doc.pdf"
        assert chunk.is_official_document is True
        assert chunk.is_verified is False
        assert chunk.text == "Primary health care navigation content."
        assert chunk.character_count == len("Primary health care navigation content.")
        assert chunk.chunk_index == 0

    def test_synthetic_chunk_cannot_be_verified(self) -> None:
        """A chunk from a non-official/synthetic document can never be marked verified."""
        with pytest.raises(ValidationError) as exc_info:
            DocumentChunk(
                chunk_id="synth_p1_c0_123",
                document_id="synth_doc",
                document_title="Synthetic Demo",
                page_number=1,
                source_url="https://example.com/demo.pdf",
                is_official_document=False,
                is_verified=True,  # Forbidden
                text="Synthetic test content.",
            )
        assert "synthetic document chunk cannot be marked as verified" in str(exc_info.value)

    def test_from_page_factory(self, sample_page: ExtractedPDFPage) -> None:
        """DocumentChunk.from_page factory preserves all originating page attributes."""
        chunk = DocumentChunk.from_page(
            page=sample_page,
            chunk_id="sample_chunk_id",
            text="Extracted text chunk snippet.",
            chunk_index=3,
        )
        assert chunk.chunk_id == "sample_chunk_id"
        assert chunk.document_id == sample_page.document_id
        assert chunk.document_title == sample_page.document_title
        assert chunk.page_number == sample_page.page_number
        assert chunk.source_url == sample_page.source_url
        assert chunk.is_official_document == sample_page.is_official_document
        assert chunk.is_verified == sample_page.is_verified
        assert chunk.chunk_index == 3
        assert chunk.character_count == len("Extracted text chunk snippet.")


class TestTextChunkerConfiguration:
    """Tests for TextChunker configuration validation."""

    def test_valid_configuration(self) -> None:
        """Valid chunk size and overlap configurations are accepted."""
        chunker = TextChunker(chunk_size=500, chunk_overlap=50)
        assert chunker.chunk_size == 500
        assert chunker.chunk_overlap == 50

    def test_zero_overlap_allowed(self) -> None:
        """chunk_overlap of 0 is valid."""
        chunker = TextChunker(chunk_size=200, chunk_overlap=0)
        assert chunker.chunk_overlap == 0

    @pytest.mark.parametrize("invalid_size", [0, -1, -500])
    def test_invalid_chunk_size_rejected(self, invalid_size: int) -> None:
        """chunk_size <= 0 raises ValueError."""
        with pytest.raises(ValueError) as exc_info:
            TextChunker(chunk_size=invalid_size, chunk_overlap=0)
        assert "positive integer (> 0)" in str(exc_info.value)

    def test_negative_overlap_rejected(self) -> None:
        """Negative chunk_overlap raises ValueError."""
        with pytest.raises(ValueError) as exc_info:
            TextChunker(chunk_size=200, chunk_overlap=-10)
        assert "non-negative (>= 0)" in str(exc_info.value)

    @pytest.mark.parametrize("overlap", [200, 250, 500])
    def test_overlap_greater_equal_size_rejected(self, overlap: int) -> None:
        """chunk_overlap >= chunk_size raises ValueError."""
        with pytest.raises(ValueError) as exc_info:
            TextChunker(chunk_size=200, chunk_overlap=overlap)
        assert "must be strictly less than chunk_size" in str(exc_info.value)

    @pytest.mark.parametrize("invalid_type", ["500", 2.5, True, None])
    def test_non_integer_config_rejected(self, invalid_type: object) -> None:
        """Non-integer types raise TypeError."""
        with pytest.raises(TypeError):
            TextChunker(chunk_size=invalid_type)  # type: ignore[arg-type]

        with pytest.raises(TypeError):
            TextChunker(chunk_size=500, chunk_overlap=invalid_type)  # type: ignore[arg-type]


class TestTextChunkingBehavior:
    """Tests for text chunking, boundaries, and overlap behavior."""

    def test_empty_and_whitespace_only_pages(self) -> None:
        """Pages with empty or whitespace-only text yield no chunks."""
        chunker = TextChunker(chunk_size=200, chunk_overlap=20)

        # Empty string
        empty_page = ExtractedPDFPage(
            document_id="doc_1",
            document_title="Title",
            page_number=1,
            text="",
            source_url="https://example.gov.in/doc.pdf",
            is_official_document=True,
            is_verified=False,
        )
        assert chunker.chunk_page(empty_page) == []

        # Whitespace only
        ws_page = ExtractedPDFPage(
            document_id="doc_1",
            document_title="Title",
            page_number=2,
            text="   \n\t  \r\n   ",
            source_url="https://example.gov.in/doc.pdf",
            is_official_document=True,
            is_verified=False,
        )
        assert chunker.chunk_page(ws_page) == []

    def test_short_text_produces_single_chunk(self) -> None:
        """Text shorter than chunk_size produces exactly one chunk."""
        chunker = TextChunker(chunk_size=500, chunk_overlap=50)
        page = ExtractedPDFPage(
            document_id="doc_short",
            document_title="Short Guideline",
            page_number=1,
            text="Sub-Health Centre immunization schedule details.",
            source_url="https://example.gov.in/short.pdf",
            is_official_document=True,
            is_verified=False,
        )
        chunks = chunker.chunk_page(page)
        assert len(chunks) == 1
        assert chunks[0].text == "Sub-Health Centre immunization schedule details."
        assert chunks[0].chunk_index == 0
        assert chunks[0].page_number == 1

    def test_exact_chunk_size_boundaries(self) -> None:
        """Text with length equal to chunk_size or chunk_size + 1 is handled cleanly."""
        chunker = TextChunker(chunk_size=20, chunk_overlap=5)

        # Exact match: 20 characters
        exact_text = "12345 7890 1234 6789"  # length 20
        assert len(exact_text) == 20
        page_exact = ExtractedPDFPage(
            document_id="exact_doc",
            document_title="Exact",
            page_number=1,
            text=exact_text,
            source_url="https://example.gov.in/doc.pdf",
            is_official_document=True,
            is_verified=False,
        )
        chunks_exact = chunker.chunk_page(page_exact)
        assert len(chunks_exact) == 1
        assert chunks_exact[0].text == exact_text

        # Length chunk_size + 1: 21 characters
        plus_one = exact_text + "X"
        page_plus = ExtractedPDFPage(
            document_id="plus_doc",
            document_title="Plus One",
            page_number=1,
            text=plus_one,
            source_url="https://example.gov.in/doc.pdf",
            is_official_document=True,
            is_verified=False,
        )
        chunks_plus = chunker.chunk_page(page_plus)
        assert len(chunks_plus) >= 2
        # Verify the trailing character 'X' is in the final chunk
        assert chunks_plus[-1].text.endswith("X")

    def test_long_text_produces_multiple_chunks_in_order(
        self, sample_page: ExtractedPDFPage
    ) -> None:
        """Long text is split into sequential ordered chunks."""
        chunker = TextChunker(chunk_size=150, chunk_overlap=30)
        chunks = chunker.chunk_page(sample_page)

        assert len(chunks) > 1

        # Check chunk indices are strictly ordered 0, 1, 2, ...
        for idx, chunk in enumerate(chunks):
            assert chunk.chunk_index == idx
            assert chunk.page_number == sample_page.page_number
            assert len(chunk.text) > 0

    def test_overlap_shares_text_between_consecutive_chunks(self) -> None:
        """Consecutive chunks contain overlapping text when chunk_overlap > 0."""
        chunker = TextChunker(chunk_size=60, chunk_overlap=20)
        text = (
            "Primary Health Centres provide comprehensive outpatient care. "
            "Community Health Centres provide specialist medical services."
        )
        page = ExtractedPDFPage(
            document_id="overlap_doc",
            document_title="Overlap Test",
            page_number=1,
            text=text,
            source_url="https://example.gov.in/doc.pdf",
            is_official_document=True,
            is_verified=False,
        )
        chunks = chunker.chunk_page(page)
        assert len(chunks) >= 2

        # Verify consecutive chunks share overlapping tokens
        chunk_0_words = set(chunks[0].text.split())
        chunk_1_words = set(chunks[1].text.split())
        overlap_words = chunk_0_words.intersection(chunk_1_words)
        assert len(overlap_words) > 0, "Consecutive chunks should share overlapping words"

    def test_zero_overlap_behavior(self) -> None:
        """When chunk_overlap=0, consecutive chunks do not duplicate words."""
        chunker = TextChunker(chunk_size=50, chunk_overlap=0)
        text = "Alpha beta gamma delta epsilon zeta eta theta iota kappa lambda."
        page = ExtractedPDFPage(
            document_id="zero_overlap_doc",
            document_title="Zero Overlap",
            page_number=1,
            text=text,
            source_url="https://example.gov.in/doc.pdf",
            is_official_document=True,
            is_verified=False,
        )
        chunks = chunker.chunk_page(page)
        assert len(chunks) >= 2

        # Verify no overlapping words
        for i in range(len(chunks) - 1):
            words_a = set(chunks[i].text.split())
            words_b = set(chunks[i + 1].text.split())
            assert words_a.isdisjoint(words_b), (
                f"Overlap found with chunk_overlap=0 between chunk {i} and {i + 1}"
            )

    def test_complete_text_preservation_and_trailing_content(
        self, sample_page: ExtractedPDFPage
    ) -> None:
        """Every word in the source text is preserved without dropping trailing content."""
        chunker = TextChunker(chunk_size=100, chunk_overlap=20)
        chunks = chunker.chunk_page(sample_page)

        # Reconstructed words from all chunks must cover all original words
        original_words = sample_page.text.split()
        chunk_words: list[str] = []
        for chunk in chunks:
            chunk_words.extend(chunk.text.split())

        for word in original_words:
            assert word in chunk_words, f"Word '{word}' was dropped during chunking!"

        # Trailing words must be in the final chunk
        last_word = original_words[-1]
        assert last_word in chunks[-1].text

    def test_word_boundary_preference(self) -> None:
        """Chunker does not split words in half when whitespace is available."""
        chunker = TextChunker(chunk_size=35, chunk_overlap=5)
        text = "FirstWord SecondWord ThirdWord FourthWord FifthWord"
        page = ExtractedPDFPage(
            document_id="wb_doc",
            document_title="Word Boundary",
            page_number=1,
            text=text,
            source_url="https://example.gov.in/doc.pdf",
            is_official_document=True,
            is_verified=False,
        )
        chunks = chunker.chunk_page(page)
        for chunk in chunks:
            for word in chunk.text.split():
                assert word in ["FirstWord", "SecondWord", "ThirdWord", "FourthWord", "FifthWord"]

    def test_long_tokens_without_whitespace_make_progress(self) -> None:
        """Unbroken tokens longer than chunk_size are split cleanly without hanging."""
        chunker = TextChunker(chunk_size=50, chunk_overlap=10)
        unbroken_token = "A" * 150
        page = ExtractedPDFPage(
            document_id="unbroken_doc",
            document_title="Unbroken Token",
            page_number=1,
            text=unbroken_token,
            source_url="https://example.gov.in/doc.pdf",
            is_official_document=True,
            is_verified=False,
        )
        chunks = chunker.chunk_page(page)
        assert len(chunks) > 1

        # All chunks must be <= chunk_size
        for chunk in chunks:
            assert len(chunk.text) <= 50

        # Total combined length must be >= 150 (due to overlap)
        total_chars = sum(len(c.text) for c in chunks)
        assert total_chars >= 150

    def test_long_tokens_without_whitespace_zero_overlap(self) -> None:
        """Unbroken tokens with chunk_overlap=0 make progress and split cleanly."""
        chunker = TextChunker(chunk_size=40, chunk_overlap=0)
        unbroken_token = "B" * 100
        page = ExtractedPDFPage(
            document_id="unbroken_zero_ov",
            document_title="Unbroken Zero Overlap",
            page_number=1,
            text=unbroken_token,
            source_url="https://example.gov.in/doc.pdf",
            is_official_document=True,
            is_verified=False,
        )
        chunks = chunker.chunk_page(page)
        assert len(chunks) == 3
        assert chunks[0].text == "B" * 40
        assert chunks[1].text == "B" * 40
        assert chunks[2].text == "B" * 20

    def test_split_text_direct_empty_and_whitespace(self) -> None:
        """Direct invocation of split_text on empty/whitespace strings returns []."""
        chunker = TextChunker(chunk_size=100, chunk_overlap=10)
        assert chunker.split_text("") == []
        assert chunker.split_text("   \n\t  ") == []

    def test_multiple_consecutive_whitespaces_between_words(self) -> None:
        """Multiple consecutive spaces between words are handled cleanly without empty chunks."""
        chunker = TextChunker(chunk_size=40, chunk_overlap=0)
        text = "Alpha       Beta       Gamma       Delta       Epsilon"
        chunks = chunker.split_text(text)
        assert len(chunks) >= 2
        for c in chunks:
            assert c.strip() == c
            assert len(c) > 0


class TestProvenanceAndDeterminism:
    """Tests for deterministic IDs, provenance inheritance, and isolation."""

    def test_deterministic_chunk_ids_across_runs(self, sample_page: ExtractedPDFPage) -> None:
        """Identical inputs and config produce identical chunk IDs across calls."""
        chunker_a = TextChunker(chunk_size=120, chunk_overlap=25)
        chunker_b = TextChunker(chunk_size=120, chunk_overlap=25)

        chunks_a = chunker_a.chunk_page(sample_page)
        chunks_b = chunker_b.chunk_page(sample_page)

        assert len(chunks_a) == len(chunks_b)
        for ca, cb in zip(chunks_a, chunks_b, strict=True):
            assert ca.chunk_id == cb.chunk_id
            assert ca.text == cb.text

    def test_different_documents_produce_different_chunk_ids(
        self, sample_page: ExtractedPDFPage
    ) -> None:
        """Different document IDs yield distinct chunk IDs even with identical text."""
        chunker = TextChunker(chunk_size=120, chunk_overlap=25)

        other_page = ExtractedPDFPage(
            document_id="different_doc_id",
            document_title=sample_page.document_title,
            page_number=sample_page.page_number,
            text=sample_page.text,
            source_url=sample_page.source_url,
            is_official_document=sample_page.is_official_document,
            is_verified=sample_page.is_verified,
        )

        chunks_original = chunker.chunk_page(sample_page)
        chunks_other = chunker.chunk_page(other_page)

        for ca, cb in zip(chunks_original, chunks_other, strict=True):
            assert ca.chunk_id != cb.chunk_id

    def test_different_pages_produce_different_chunk_ids(
        self, sample_page: ExtractedPDFPage
    ) -> None:
        """Different page numbers yield distinct chunk IDs even with identical text."""
        chunker = TextChunker(chunk_size=120, chunk_overlap=25)

        page_2 = ExtractedPDFPage(
            document_id=sample_page.document_id,
            document_title=sample_page.document_title,
            page_number=2,  # Different page number
            text=sample_page.text,
            source_url=sample_page.source_url,
            is_official_document=sample_page.is_official_document,
            is_verified=sample_page.is_verified,
        )

        chunks_p1 = chunker.chunk_page(sample_page)
        chunks_p2 = chunker.chunk_page(page_2)

        for ca, cb in zip(chunks_p1, chunks_p2, strict=True):
            assert ca.chunk_id != cb.chunk_id

    def test_no_cross_page_merging(self) -> None:
        """chunk_pages processes pages independently and never merges text across pages."""
        chunker = TextChunker(chunk_size=500, chunk_overlap=50)

        p1 = ExtractedPDFPage(
            document_id="doc_x",
            document_title="Doc X",
            page_number=1,
            text="Content exclusively belonging to Page One.",
            source_url="https://example.gov.in/doc.pdf",
            is_official_document=True,
            is_verified=False,
        )
        p2 = ExtractedPDFPage(
            document_id="doc_x",
            document_title="Doc X",
            page_number=2,
            text="Content exclusively belonging to Page Two.",
            source_url="https://example.gov.in/doc.pdf",
            is_official_document=True,
            is_verified=False,
        )

        chunks = chunker.chunk_pages([p1, p2])
        assert len(chunks) == 2

        # Chunk 0 belongs strictly to page 1
        assert chunks[0].page_number == 1
        assert "Page One" in chunks[0].text
        assert "Page Two" not in chunks[0].text

        # Chunk 1 belongs strictly to page 2
        assert chunks[1].page_number == 2
        assert "Page Two" in chunks[1].text
        assert "Page One" not in chunks[1].text

    def test_input_page_objects_not_mutated(self, sample_page: ExtractedPDFPage) -> None:
        """Input ExtractedPDFPage objects remain completely unchanged after chunking."""
        original_text = sample_page.text
        original_verified = sample_page.is_verified

        chunker = TextChunker(chunk_size=100, chunk_overlap=20)
        _ = chunker.chunk_page(sample_page)

        assert sample_page.text == original_text
        assert sample_page.is_verified == original_verified

    def test_verified_document_chunk_provenance(self) -> None:
        """A verified document produces verified chunks with matching verification status."""
        chunker = TextChunker(chunk_size=200, chunk_overlap=20)
        verified_page = ExtractedPDFPage(
            document_id="verified_doc",
            document_title="Verified Official Standard",
            page_number=1,
            text="Verified primary healthcare navigation policy text.",
            source_url="https://nhsrcindia.org/verified.pdf",
            is_official_document=True,
            is_verified=True,
        )
        chunks = chunker.chunk_page(verified_page)
        assert len(chunks) == 1
        assert chunks[0].is_verified is True
        assert chunks[0].is_official_document is True

    def test_synthetic_document_chunk_provenance(self) -> None:
        """A synthetic demo page produces chunks with is_official_document=False, is_verified=False."""
        chunker = TextChunker(chunk_size=200, chunk_overlap=20)
        synth_page = ExtractedPDFPage(
            document_id="synth_doc",
            document_title="Synthetic Standard",
            page_number=1,
            text="SYNTHETIC DEMO DATA, NOT REAL POLICY content.",
            source_url="https://example.com/synth.pdf",
            is_official_document=False,
            is_verified=False,
        )
        chunks = chunker.chunk_page(synth_page)
        assert len(chunks) == 1
        assert chunks[0].is_official_document is False
        assert chunks[0].is_verified is False

    def test_invalid_input_types_rejected(self) -> None:
        """Invalid types passed to chunk_page or chunk_pages raise TypeError."""
        chunker = TextChunker(chunk_size=200, chunk_overlap=20)

        with pytest.raises(TypeError) as exc_1:
            chunker.chunk_page("Not an ExtractedPDFPage")  # type: ignore[arg-type]
        assert "Expected ExtractedPDFPage" in str(exc_1.value)

        with pytest.raises(TypeError) as exc_2:
            chunker.chunk_pages("Not a list")  # type: ignore[arg-type]
        assert "Expected list" in str(exc_2.value)

        with pytest.raises(TypeError) as exc_3:
            chunker.chunk_pages([123])  # type: ignore[list-item]
        assert "Expected ExtractedPDFPage" in str(exc_3.value)


def assert_text_coverage(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    document_id: str = "audit_doc",
    page_number: int = 1,
) -> list[DocumentChunk]:
    """Reliable test helper validating all required correctness invariants.

    Invariants checked:
    1. Algorithm terminates.
    2. Every emitted chunk is non-empty, stripped, and within chunk_size.
    3. Chunk IDs and provenance are deterministic across repeated runs.
    4. Overlap is bounded and terminates without creating duplicate chunks indefinitely.
    5. Monotonic source non-whitespace character coverage:
       Every non-whitespace source character is covered in order with no gaps or reordering.
    6. Complete word preservation:
       Every word in the source text with length <= chunk_size appears as an exact whole word
       in at least one chunk (no silent word omissions).
    """
    chunker = TextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    cleaned = text.strip()
    spans = chunker.split_text(text)

    if not cleaned:
        assert spans == [], f"Expected empty chunks for whitespace-only/empty text, got {spans}"
        return []

    assert len(spans) > 0, "Non-empty input produced 0 chunks"

    # Invariant 2: Non-empty, properly stripped, strictly within chunk limit
    for idx, span in enumerate(spans):
        assert len(span) > 0, f"Chunk {idx} is empty"
        assert span == span.strip(), f"Chunk {idx} has unstripped whitespace: {span!r}"
        assert len(span) <= chunk_size, (
            f"Chunk {idx} length {len(span)} exceeds chunk_size {chunk_size}: {span!r}"
        )

    # Invariant 3: Deterministic chunk IDs and valid provenance
    page = ExtractedPDFPage(
        document_id=document_id,
        document_title="IPHS 2022 Operational Guidelines",
        page_number=page_number,
        text=text,
        source_url="https://nhsrcindia.org/guidelines.pdf",
        is_official_document=True,
        is_verified=False,
    )
    chunks_1 = chunker.chunk_page(page)
    chunks_2 = chunker.chunk_page(page)
    assert len(chunks_1) == len(spans)
    assert len(chunks_1) == len(chunks_2)
    for c1, c2 in zip(chunks_1, chunks_2, strict=True):
        assert c1.chunk_id == c2.chunk_id
        assert c1.text == c2.text
        assert c1.character_count == len(c1.text)

    # Invariant 4: Overlap is bounded and does not create duplicate chunks indefinitely
    assert len(spans) <= len(cleaned) + 1, "Excessive chunks generated, potential loop"

    # Invariant 5: Monotonic non-whitespace character coverage without gaps
    source_chars = [ch for ch in cleaned if not ch.isspace()]
    covered_up_to = 0
    for c_idx, span in enumerate(spans):
        span_chars = [ch for ch in span if not ch.isspace()]
        assert len(span_chars) > 0, f"Chunk {c_idx} contains no non-whitespace characters"

        match_start = -1
        # Search backwards from covered_up_to to locate the overlapping start
        for cand in range(covered_up_to, -1, -1):
            if source_chars[cand : cand + len(span_chars)] == span_chars:
                match_start = cand
                break
        if match_start == -1:
            for cand in range(covered_up_to + 1, len(source_chars) - len(span_chars) + 1):
                if source_chars[cand : cand + len(span_chars)] == span_chars:
                    match_start = cand
                    break

        assert match_start != -1, f"Chunk {c_idx} text {span!r} not found in source text!"
        assert match_start <= covered_up_to, (
            f"GAP before chunk {c_idx}! Covered up to index {covered_up_to}, but chunk starts "
            f"at {match_start}. Omitted: {''.join(source_chars[covered_up_to:match_start])!r}"
        )
        covered_up_to = max(covered_up_to, match_start + len(span_chars))

    assert covered_up_to == len(source_chars), (
        f"Trailing non-whitespace characters omitted! Covered {covered_up_to}/{len(source_chars)}. "
        f"Missing: {''.join(source_chars[covered_up_to:])!r}"
    )

    # Invariant 6: No words are silently omitted
    words = cleaned.split()
    for w in words:
        if len(w) <= chunk_size:
            assert any(w in span.split() for span in spans), (
                f"Word {w!r} (len {len(w)}) not found as whole word in any chunk! Chunks: {spans}"
            )

    return chunks_1


class TestTextChunkerAdversarialCoverage:
    """Adversarial tests proving termination, bounded limits, determinism, and 100% text coverage."""

    def test_adversarial_1_overlap_with_short_and_long_words(self) -> None:
        """1. Overlap combined with short words and long words preserves all content."""
        # Short word + unbroken long token + short word
        t1 = "short1 " + ("X" * 30) + " short2"
        assert_text_coverage(t1, chunk_size=20, chunk_overlap=5)

        # Alternating short words with long words
        t2 = "a b c d e " + ("longword" * 5) + " f g h"
        assert_text_coverage(t2, chunk_size=30, chunk_overlap=10)

    def test_adversarial_2_multiple_consecutive_whitespace(self) -> None:
        """2. Multiple consecutive whitespace characters are handled without dropping content."""
        text = "Alpha       Beta     \t\t   Gamma   \n\n\n   Delta     Epsilon"
        chunks = assert_text_coverage(text, chunk_size=30, chunk_overlap=5)
        # Verify internal words are preserved intact
        for w in ["Alpha", "Beta", "Gamma", "Delta", "Epsilon"]:
            assert any(w in c.text.split() for c in chunks)

    def test_adversarial_3_newlines_and_tabs(self) -> None:
        """3. Newlines, carriage returns, and tabs are treated as valid word boundaries."""
        text = "Header\nSubhead\tValue1\n\nSection\tValue2\r\nFooter\tEnd"
        chunks = assert_text_coverage(text, chunk_size=25, chunk_overlap=5)
        for w in ["Header", "Subhead", "Value1", "Section", "Value2", "Footer", "End"]:
            assert any(w in c.text.split() for c in chunks)

    def test_adversarial_4_punctuation_around_splits(self) -> None:
        """4. Punctuation immediately before or after candidate splits is not lost or detached."""
        text = "Section A; clause 1, subsection (b). Next clause: item 2; end."
        chunks = assert_text_coverage(text, chunk_size=25, chunk_overlap=5)
        for token in ["A;", "1,", "(b).", "clause:", "2;", "end."]:
            assert any(token in c.text.split() for c in chunks)

    def test_adversarial_5_long_token_adjacent_to_normal_words(self) -> None:
        """5. A long token adjacent to normal words preserves adjacent words intact."""
        text = "startword " + ("Y" * 40) + " endword"
        chunks = assert_text_coverage(text, chunk_size=25, chunk_overlap=5)
        assert any("startword" in c.text.split() for c in chunks)
        assert any("endword" in c.text.split() for c in chunks)

    def test_adversarial_6_split_boundary_near_beginning_of_search_window(self) -> None:
        """6. Preferred split boundary located near the beginning of the search window."""
        # For chunk_size=50, chunk_overlap=10:
        # search_window = min(max(10, 15, 20), 50) = 20.
        # candidate_end = 50. min_split = 50 - 20 = 30.
        # Test 1: Space at index 30 is exactly at the beginning of the search window (min_split).
        text_at_min_split = ("A" * 30) + " " + ("B" * 25)
        chunks_at = assert_text_coverage(text_at_min_split, chunk_size=50, chunk_overlap=10)
        assert len(chunks_at) == 2
        assert chunks_at[0].text == "A" * 30
        assert chunks_at[1].text == "B" * 25

        # Test 2: Space at index 31 is right near the start of the search window (min_split + 1).
        text_near_window = ("A" * 31) + " " + ("B" * 25)
        chunks_near = assert_text_coverage(text_near_window, chunk_size=50, chunk_overlap=10)
        assert len(chunks_near) == 2
        assert chunks_near[0].text == "A" * 31
        assert chunks_near[1].text == "B" * 25

    def test_adversarial_7_minimum_valid_chunk_sizes(self) -> None:
        """7. Chunk sizes near the minimum valid size terminate and cover all characters."""
        # chunk_size=2, overlap=1
        assert_text_coverage("A B C D E F G", chunk_size=2, chunk_overlap=1)
        assert_text_coverage("ABCDEFG", chunk_size=2, chunk_overlap=1)

        # chunk_size=1, overlap=0
        assert_text_coverage("A B C D E", chunk_size=1, chunk_overlap=0)
        assert_text_coverage("ABCDE", chunk_size=1, chunk_overlap=0)

    def test_adversarial_8_overlap_values_zero_one_and_max(self) -> None:
        """8. Overlap values of zero, one, and chunk_size - 1."""
        text = "Comprehensive primary healthcare delivery in rural areas"

        # overlap = 0
        chunks_0 = assert_text_coverage(text, chunk_size=20, chunk_overlap=0)
        # No overlapping words with overlap=0
        for i in range(len(chunks_0) - 1):
            w1 = set(chunks_0[i].text.split())
            w2 = set(chunks_0[i + 1].text.split())
            assert w1.isdisjoint(w2)

        # overlap = 1
        assert_text_coverage(text, chunk_size=20, chunk_overlap=1)

        # overlap = chunk_size - 1 (19)
        assert_text_coverage(text, chunk_size=20, chunk_overlap=19)

    def test_adversarial_9_repeated_words_and_repeated_characters(self) -> None:
        """9. Repeated words and repeated characters terminate without runaway loops."""
        repeated_words = ("repeat " * 20).strip()
        assert_text_coverage(repeated_words, chunk_size=25, chunk_overlap=10)

        repeated_chars = "Z" * 80
        assert_text_coverage(repeated_chars, chunk_size=20, chunk_overlap=5)

    def test_adversarial_10_trailing_short_or_single_char_segments(self) -> None:
        """10. Final one-character or very short trailing segments are preserved."""
        # 1-char trailing word separated by space
        assert_text_coverage("12345 67890 12345 67890 A", chunk_size=20, chunk_overlap=5)
        # 1-char trailing attached character
        assert_text_coverage("12345 67890 12345 67890X", chunk_size=20, chunk_overlap=5)
        # 2-char trailing short segment
        assert_text_coverage("12345 67890 12345 67890 12", chunk_size=20, chunk_overlap=5)


class TestTextChunkerRegressionDefects:
    """Regression tests for defects discovered during the Phase 3C correctness audit."""

    def test_regression_no_subword_fragmentation_on_short_word_before_long_token(self) -> None:
        """Regression test: short word before long token must not produce sub-word fragments.

        Previously, when raw_next had no preceding whitespace within the chunk,
        split_text() set next_start = raw_next inside the first word, emitting
        'hort1', 'ort1', 'rt1', 't1', '1' in successive 1-character increments.
        Now it correctly advances past the split point or to the next whole word.
        """
        chunker = TextChunker(chunk_size=20, chunk_overlap=5)
        text = "short1 " + ("X" * 30) + " short2"
        chunks = chunker.split_text(text)

        # Must not produce sub-word fragments like 'hort1', 'ort1', etc.
        forbidden_fragments = {"hort1", "ort1", "rt1", "t1", "1"}
        for ch in chunks:
            assert ch not in forbidden_fragments, f"Emitted forbidden sub-word fragment: {ch!r}"

        # Must cleanly produce 4 chunks without duplicate 1-char re-splits
        assert len(chunks) == 4
        assert chunks[0] == "short1"
        assert chunks[1] == "X" * 20
        assert chunks[2] == "X" * 15
        assert chunks[3] == "short2"

    def test_regression_search_window_bounded_by_chunk_size(self) -> None:
        """Regression test: search_window must never exceed chunk_size.

        When chunk_size was small (< 20), hardcoded 20 in max() caused search_window > chunk_size,
        causing min_split to underflow past the chunk start.
        """
        chunker = TextChunker(chunk_size=5, chunk_overlap=2)
        text = "Alpha Beta Gamma"
        chunks = chunker.split_text(text)
        assert len(chunks) > 0
        for ch in chunks:
            assert len(ch) <= 5

    def test_regression_multi_space_second_word_alignment(self) -> None:
        """Regression test: multiple consecutive spaces before second word are cleanly skipped."""
        chunker = TextChunker(chunk_size=20, chunk_overlap=15)
        text = "first    second    third"
        chunks = chunker.split_text(text)
        assert len(chunks) == 2
        assert chunks[0] == "first    second"
        assert chunks[1] == "second    third"


class TestTableContextPreservation:
    """Test suite for table header context extraction and preservation during chunking."""

    def test_extract_table_header_structured_table(self) -> None:
        """extract_table_header extracts table title and column headers up to data rows."""
        table_text = (
            "68 | INDIAN PUBLIC HEALTH STANDARDS | Health and Wellness Centre\n"
            "ANNEXURE 5\n"
            "Roles & Responsibilities of staff at PHC/UPHC\n"
            "Human Resource for Health\n"
            "PHC UPHC Polyclinic 24x7 PHC* 24x7 UPHC* Remarks\n"
            "E D E D E D E D E D\n"
            "MO MBBS 1 1 2 - 2 - 2 1 2 1 *One doctor round the clock\n"
            "Staff Nurses 2 1 1 1 2 - 7* - 7* -\n"
        )
        header = TextChunker.extract_table_header(table_text)
        assert header is not None
        assert "ANNEXURE 5" in header
        assert "Roles & Responsibilities of staff at PHC/UPHC" in header
        assert "PHC UPHC Polyclinic" in header
        assert "E D E D" in header
        # Must not include the actual data rows
        assert "MO MBBS" not in header
        assert "Staff Nurses" not in header

    def test_extract_table_header_unstructured_text(self) -> None:
        """extract_table_header returns None for regular narrative text without a table."""
        text = (
            "This is a general narrative section describing healthcare facilities and operations."
        )
        assert TextChunker.extract_table_header(text) is None
        assert TextChunker.extract_table_header("") is None

    def test_preserve_table_context_on_continuation_chunks(self) -> None:
        """Continuation chunks retain table header context when preserve_table_context=True."""
        page_text = (
            "ANNEXURE 5\n"
            "Roles & Responsibilities of staff at PHC/UPHC\n"
            "PHC UPHC Polyclinic 24x7 PHC*\n"
            "E D E D E D E D\n"
            + ("Row details describing various positions and responsibilities. " * 15)
        )
        page = ExtractedPDFPage(
            document_id="test_doc",
            document_title="Test Document",
            page_number=1,
            character_count=len(page_text),
            text=page_text,
            has_text=True,
            is_official_document=True,
            is_verified=True,
            is_indexed=False,
            source_url="https://example.gov/doc.pdf",
        )

        chunker = TextChunker(chunk_size=200, chunk_overlap=20, preserve_table_context=True)
        chunks = chunker.chunk_page(page)

        assert len(chunks) > 1
        # Chunk 0 has the initial text containing the table header
        assert "ANNEXURE 5" in chunks[0].text
        # Chunk 1 (continuation) must have the table context prepended
        assert chunks[1].chunk_index == 1
        assert "Table Context" in chunks[1].text
        assert "Roles & Responsibilities" in chunks[1].text

    def test_preserve_table_context_disabled_by_default(self) -> None:
        """When preserve_table_context=False, continuation chunks do not get table header prepended."""
        page_text = (
            "ANNEXURE 5\n"
            "Roles & Responsibilities of staff at PHC/UPHC\n"
            "PHC UPHC Polyclinic 24x7 PHC*\n"
            "E D E D E D E D\n"
            + ("Row details describing various positions and responsibilities. " * 15)
        )
        page = ExtractedPDFPage(
            document_id="test_doc",
            document_title="Test Document",
            page_number=1,
            character_count=len(page_text),
            text=page_text,
            has_text=True,
            is_official_document=True,
            is_verified=True,
            is_indexed=False,
            source_url="https://example.gov/doc.pdf",
        )

        chunker = TextChunker(chunk_size=200, chunk_overlap=20, preserve_table_context=False)
        chunks = chunker.chunk_page(page)

        assert len(chunks) > 1
        # Chunk 1 does not have Table Context prepended
        assert "Table Context" not in chunks[1].text

    def test_preserve_table_context_type_validation(self) -> None:
        """Invalid type for preserve_table_context raises TypeError."""
        with pytest.raises(TypeError):
            TextChunker(preserve_table_context="yes")  # type: ignore[arg-type]
