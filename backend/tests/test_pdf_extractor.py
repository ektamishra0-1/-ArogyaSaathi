"""Unit tests for offline PDF text extraction and page-level provenance.

Tests cover:
1. Multi-page extraction preserves 1-based page numbers.
2. Text is extracted from pages that contain text.
3. A blank page is retained with empty extracted text.
4. Document IDs, titles, source URLs, and verification flags are preserved accurately.
5. A missing file raises PDFNotFoundError.
6. An invalid or corrupt PDF (or 0-byte file) raises PDFCorruptError.
7. A path outside the allowed data directory is rejected with PDFPathTraversalError.
8. Extracting an unverified document does not mark it verified (document state unmutated).
9. The extractor makes no network requests.
10. No text is fabricated for a blank page.
11. Synthetic demo document provenance is accurately reflected.
12. Verified document provenance is accurately reflected.
13. Invalid provenance state on ExtractedPDFPage raises validation error.
"""

import io
import socket
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.ingestion.pdf_extractor import (
    PDFCorruptError,
    PDFExtractor,
    PDFNotFoundError,
    PDFPathTraversalError,
)
from app.schemas.documents import DocumentMetadata, ExtractedPDFPage, FacilityTier


def create_synthetic_pdf_bytes(pages_text: list[str]) -> bytes:
    """Generate deterministic, valid synthetic PDF bytes for testing.

    DISCLAIMER: This function creates synthetic test fixtures for automated testing.
    It does not contain real government guidelines, public health policies, or patient data.
    """
    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: dict[int, int] = {}

    def write_obj(obj_id: int, content: bytes) -> None:
        offsets[obj_id] = buf.tell()
        buf.write(f"{obj_id} 0 obj\n".encode("ascii"))
        buf.write(content)
        buf.write(b"\nendobj\n")

    # 1: Catalog
    write_obj(1, b"<< /Type /Catalog /Pages 2 0 R >>")

    # 2: Pages
    num_pages = len(pages_text)
    page_obj_ids = [4 + 2 * i for i in range(num_pages)]
    kids_str = " ".join(f"{pid} 0 R" for pid in page_obj_ids)
    write_obj(2, f"<< /Type /Pages /Kids [{kids_str}] /Count {num_pages} >>".encode("ascii"))

    # 3: Font
    write_obj(3, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    # Pages and Contents
    for i, text in enumerate(pages_text):
        page_id = 4 + 2 * i
        contents_id = 5 + 2 * i
        if text:
            # Escape parentheses and backslashes for PDF string literal
            safe_text = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            stream_data = f"BT /F1 12 Tf 50 750 Td ({safe_text}) Tj ET\n".encode("latin1")
            content_dict = (
                f"<< /Length {len(stream_data)} >>\nstream\n".encode("ascii")
                + stream_data
                + b"endstream"
            )
            write_obj(
                page_id,
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> /Contents {contents_id} 0 R >>".encode(
                    "ascii"
                ),
            )
            write_obj(contents_id, content_dict)
        else:
            write_obj(page_id, b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>")
            write_obj(contents_id, b"<< /Length 0 >>\nstream\nendstream")

    xref_pos = buf.tell()
    total_objs = 4 + 2 * num_pages
    buf.write(f"xref\n0 {total_objs}\n".encode("ascii"))
    buf.write(b"0000000000 65535 f \n")
    for obj_id in range(1, total_objs):
        off = offsets.get(obj_id, 0)
        buf.write(f"{off:010d} 00000 n \n".encode("ascii"))

    buf.write(
        f"trailer\n<< /Size {total_objs} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    return buf.getvalue()


@pytest.fixture
def synthetic_sample_pdf(tmp_path: Path) -> Path:
    """Fixture providing a deterministic 3-page synthetic test PDF.

    Page 1: Non-empty operational text.
    Page 2: Blank page (no extractable text).
    Page 3: Non-empty clinical facility text.
    """
    pages = [
        "SYNTHETIC DEMO: Section 1 Sub-Health Centre Services",
        "",  # Deliberately blank page
        "SYNTHETIC DEMO: Section 2 Maternal and Child Healthcare Scope",
    ]
    pdf_bytes = create_synthetic_pdf_bytes(pages)
    pdf_file = tmp_path / "synthetic_demo.pdf"
    pdf_file.write_bytes(pdf_bytes)
    return pdf_file


class TestExtractedPDFPageModel:
    """Tests for the ExtractedPDFPage schema and provenance validation."""

    def test_extracted_pdf_page_attributes(self) -> None:
        """ExtractedPDFPage retains all required provenance fields."""
        page = ExtractedPDFPage(
            document_id="doc_test_123",
            document_title="Test Healthcare Document",
            page_number=1,
            text="General OPD navigation details",
            source_url="https://example.gov.in/doc.pdf",
            is_official_document=True,
            is_verified=False,
        )
        assert page.document_id == "doc_test_123"
        assert page.document_title == "Test Healthcare Document"
        assert page.page_number == 1
        assert page.text == "General OPD navigation details"
        assert page.source_url == "https://example.gov.in/doc.pdf"
        assert page.is_official_document is True
        assert page.is_verified is False
        assert page.has_text is True
        assert page.character_count == len("General OPD navigation details")

    def test_blank_page_explicit_representation(self) -> None:
        """A blank page explicitly sets text to empty string and has_text to False."""
        page = ExtractedPDFPage(
            document_id="doc_test_123",
            document_title="Test Healthcare Document",
            page_number=2,
            text="",
            source_url="https://example.gov.in/doc.pdf",
            is_official_document=True,
            is_verified=False,
        )
        assert page.page_number == 2
        assert page.text == ""
        assert page.has_text is False
        assert page.character_count == 0

    def test_synthetic_page_cannot_be_marked_verified(self) -> None:
        """A page from a synthetic demo document can never be marked as verified."""
        with pytest.raises(ValidationError) as exc_info:
            ExtractedPDFPage(
                document_id="synthetic_doc",
                document_title="Synthetic Document",
                page_number=1,
                text="Some text",
                source_url="https://example.com/synth.pdf",
                is_official_document=False,
                is_verified=True,  # Forbidden
            )
        assert "synthetic document page cannot be marked as verified" in str(exc_info.value)

    def test_from_document_page_factory(self) -> None:
        """Factory accurately translates DocumentMetadata attributes."""
        doc = DocumentMetadata(
            document_id="iphs_sample",
            title="IPHS Sample Guidelines",
            authoritative_source_url="https://nhsrcindia.org/sample.pdf",
            facility_tier_scope=[FacilityTier.SHC_HWC],
            is_downloaded=True,
            is_verified=False,
        )
        page = ExtractedPDFPage.from_document_page(doc=doc, page_number=5, text="Sample text")
        assert page.document_id == "iphs_sample"
        assert page.document_title == "IPHS Sample Guidelines"
        assert page.page_number == 5
        assert page.text == "Sample text"
        assert page.source_url == "https://nhsrcindia.org/sample.pdf"
        assert page.is_official_document is True
        assert page.is_verified is False
        assert page.has_text is True


class TestPDFExtractor:
    """Tests for PDFExtractor extraction, provenance, and safety guards."""

    def test_multipage_extraction_and_page_number_preservation(
        self, tmp_path: Path, synthetic_sample_pdf: Path
    ) -> None:
        """Extraction preserves 1-based page numbers and accurately parses each page."""
        extractor = PDFExtractor(data_dir=tmp_path)
        doc = DocumentMetadata(
            document_id="test_iphs_demo",
            title="IPHS Demo Facility Standard",
            authoritative_source_url="https://example.gov.in/demo.pdf",
            facility_tier_scope=[FacilityTier.SHC_HWC],
            local_relative_path="synthetic_demo.pdf",
            is_downloaded=True,
            is_verified=False,
        )

        pages = extractor.extract_pages(doc)

        # Must have exactly 3 pages
        assert len(pages) == 3

        # Page numbers must be strictly 1-based: 1, 2, 3
        assert [p.page_number for p in pages] == [1, 2, 3]

        # Page 1: Has text
        assert pages[0].page_number == 1
        assert "Section 1 Sub-Health Centre Services" in pages[0].text
        assert pages[0].has_text is True
        assert pages[0].character_count > 0

        # Page 2: Blank page must be preserved without fabricated content
        assert pages[1].page_number == 2
        assert pages[1].text == ""
        assert pages[1].has_text is False
        assert pages[1].character_count == 0

        # Page 3: Has text
        assert pages[2].page_number == 3
        assert "Section 2 Maternal and Child Healthcare Scope" in pages[2].text
        assert pages[2].has_text is True
        assert pages[2].character_count > 0

    def test_document_provenance_preserved_accurately(
        self, tmp_path: Path, synthetic_sample_pdf: Path
    ) -> None:
        """Extracted pages retain document IDs, titles, source URLs, and official status."""
        extractor = PDFExtractor(data_dir=tmp_path)
        doc = DocumentMetadata(
            document_id="unique_doc_prov_123",
            title="Specific Health Operational Guidelines",
            authoritative_source_url="https://nhsrcindia.org/specific.pdf",
            facility_tier_scope=[FacilityTier.SHC_HWC, FacilityTier.UHWC],
            local_relative_path="synthetic_demo.pdf",
            is_downloaded=True,
            is_verified=False,
        )

        pages = extractor.extract_pages(doc)
        for page in pages:
            assert page.document_id == "unique_doc_prov_123"
            assert page.document_title == "Specific Health Operational Guidelines"
            assert page.source_url == "https://nhsrcindia.org/specific.pdf"
            assert page.is_official_document is True
            assert page.is_verified is False

    def test_extraction_does_not_mutate_document_verification(
        self, tmp_path: Path, synthetic_sample_pdf: Path
    ) -> None:
        """Extracting a document must never mutate its verification or indexing status."""
        extractor = PDFExtractor(data_dir=tmp_path)
        doc = DocumentMetadata(
            document_id="unverified_target",
            title="Unverified Target Document",
            authoritative_source_url="https://example.gov.in/target.pdf",
            facility_tier_scope=[FacilityTier.SHC_HWC],
            local_relative_path="synthetic_demo.pdf",
            is_downloaded=True,
            is_verified=False,
            is_indexed=False,
        )

        pages = extractor.extract_pages(doc)
        assert len(pages) > 0

        # Document object remains completely unmutated
        assert doc.is_verified is False
        assert doc.is_indexed is False
        assert all(p.is_verified is False for p in pages)

    def test_verified_document_provenance_retained(
        self, tmp_path: Path, synthetic_sample_pdf: Path
    ) -> None:
        """A verified document's pages correctly reflect is_verified=True."""
        extractor = PDFExtractor(data_dir=tmp_path)
        doc = DocumentMetadata(
            document_id="verified_target",
            title="Verified Target Document",
            authoritative_source_url="https://example.gov.in/target.pdf",
            facility_tier_scope=[FacilityTier.SHC_HWC],
            local_relative_path="synthetic_demo.pdf",
            is_downloaded=True,
            is_verified=True,
            verification_basis="Published in official gazette vol 42",
        )

        pages = extractor.extract_pages(doc)
        assert len(pages) == 3
        assert all(p.is_verified is True for p in pages)
        assert all(p.is_official_document is True for p in pages)

    def test_synthetic_demo_document_provenance_retained(
        self, tmp_path: Path, synthetic_sample_pdf: Path
    ) -> None:
        """A synthetic demo document's pages correctly reflect is_official_document=False."""
        extractor = PDFExtractor(data_dir=tmp_path)
        doc = DocumentMetadata(
            document_id="synth_demo_doc",
            title="Synthetic Training Standard",
            authoritative_source_url="https://example.com/synth.pdf",
            facility_tier_scope=[FacilityTier.SHC_HWC],
            local_relative_path="synthetic_demo.pdf",
            is_synthetic_demo=True,
            synthetic_demo_label="SYNTHETIC DEMO DATA, NOT REAL POLICY",
            is_downloaded=True,
            is_verified=False,
        )

        pages = extractor.extract_pages(doc)
        assert len(pages) == 3
        assert all(p.is_official_document is False for p in pages)
        assert all(p.is_verified is False for p in pages)

    def test_missing_file_raises_pdf_not_found_error(self, tmp_path: Path) -> None:
        """A nonexistent PDF file path raises PDFNotFoundError."""
        extractor = PDFExtractor(data_dir=tmp_path)
        doc = DocumentMetadata(
            document_id="missing_doc",
            title="Missing Document",
            authoritative_source_url="https://example.gov.in/missing.pdf",
            facility_tier_scope=[FacilityTier.SHC_HWC],
            local_relative_path="does_not_exist.pdf",
        )

        with pytest.raises(PDFNotFoundError) as exc_info:
            extractor.extract_pages(doc)
        assert "not found at" in str(exc_info.value)
        assert issubclass(PDFNotFoundError, FileNotFoundError)

    def test_unconfigured_path_raises_pdf_not_found_error(self, tmp_path: Path) -> None:
        """A document without configured path or explicit argument raises PDFNotFoundError."""
        extractor = PDFExtractor(data_dir=tmp_path)
        doc = DocumentMetadata(
            document_id="unconfigured_doc",
            title="Unconfigured Document",
            authoritative_source_url="https://example.gov.in/doc.pdf",
            facility_tier_scope=[FacilityTier.SHC_HWC],
            local_relative_path=None,
        )

        with pytest.raises(PDFNotFoundError) as exc_info:
            extractor.extract_pages(doc)
        assert "no local file path configured" in str(exc_info.value)

    def test_empty_file_raises_pdf_corrupt_error(self, tmp_path: Path) -> None:
        """A 0-byte file raises PDFCorruptError."""
        empty_file = tmp_path / "empty.pdf"
        empty_file.write_bytes(b"")

        extractor = PDFExtractor(data_dir=tmp_path)
        doc = DocumentMetadata(
            document_id="empty_doc",
            title="Empty Document",
            authoritative_source_url="https://example.gov.in/empty.pdf",
            facility_tier_scope=[FacilityTier.SHC_HWC],
            local_relative_path="empty.pdf",
        )

        with pytest.raises(PDFCorruptError) as exc_info:
            extractor.extract_pages(doc)
        assert "empty (0 bytes)" in str(exc_info.value)

    def test_corrupt_file_raises_pdf_corrupt_error(self, tmp_path: Path) -> None:
        """A corrupt or non-PDF file raises PDFCorruptError."""
        corrupt_file = tmp_path / "corrupt.pdf"
        corrupt_file.write_bytes(b"Not a PDF document, just invalid garbage bytes.")

        extractor = PDFExtractor(data_dir=tmp_path)
        doc = DocumentMetadata(
            document_id="corrupt_doc",
            title="Corrupt Document",
            authoritative_source_url="https://example.gov.in/corrupt.pdf",
            facility_tier_scope=[FacilityTier.SHC_HWC],
            local_relative_path="corrupt.pdf",
        )

        with pytest.raises(PDFCorruptError) as exc_info:
            extractor.extract_pages(doc)
        assert "corrupt or unreadable" in str(exc_info.value)

    def test_path_traversal_rejection(self, tmp_path: Path) -> None:
        """Paths escaping the data directory are rejected with PDFPathTraversalError."""
        extractor = PDFExtractor(data_dir=tmp_path)
        doc = DocumentMetadata(
            document_id="traversal_doc",
            title="Traversal Document",
            authoritative_source_url="https://example.gov.in/traversal.pdf",
            facility_tier_scope=[FacilityTier.SHC_HWC],
            local_relative_path="normal.pdf",
        )

        # Path traversal using relative ..
        with pytest.raises(PDFPathTraversalError) as exc_1:
            extractor.extract_pages(doc, pdf_path="../escaped.pdf")
        assert "escapes data directory" in str(exc_1.value)
        assert issubclass(PDFPathTraversalError, ValueError)

        # Path traversal using absolute path outside data_dir
        with pytest.raises(PDFPathTraversalError) as exc_2:
            extractor.extract_pages(doc, pdf_path="/etc/passwd")
        assert "escapes data directory" in str(exc_2.value)

    def test_no_network_requests_made(
        self, tmp_path: Path, synthetic_sample_pdf: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Extraction operates purely offline and makes zero network socket calls."""

        def forbidden_socket(*args: object, **kwargs: object) -> None:
            raise RuntimeError("Network socket call attempted in offline PDF extractor!")

        monkeypatch.setattr(socket, "socket", forbidden_socket)

        extractor = PDFExtractor(data_dir=tmp_path)
        doc = DocumentMetadata(
            document_id="offline_doc",
            title="Offline Test Document",
            authoritative_source_url="https://nhsrcindia.org/offline.pdf",
            facility_tier_scope=[FacilityTier.SHC_HWC],
            local_relative_path="synthetic_demo.pdf",
            is_downloaded=True,
            is_verified=False,
        )

        # Should execute cleanly without invoking socket.socket
        pages = extractor.extract_pages(doc)
        assert len(pages) == 3

    def test_absolute_path_within_data_dir_accepted(
        self, tmp_path: Path, synthetic_sample_pdf: Path
    ) -> None:
        """An absolute path within the allowed data directory is accepted."""
        extractor = PDFExtractor(data_dir=tmp_path)
        doc = DocumentMetadata(
            document_id="abs_path_doc",
            title="Absolute Path Document",
            authoritative_source_url="https://example.gov.in/doc.pdf",
            facility_tier_scope=[FacilityTier.SHC_HWC],
            local_relative_path="synthetic_demo.pdf",
            is_downloaded=True,
            is_verified=False,
        )
        # Pass absolute path explicitly
        pages = extractor.extract_pages(doc, pdf_path=synthetic_sample_pdf.resolve())
        assert len(pages) == 3

    def test_page_extraction_failure_raises_pdf_extraction_error(
        self, tmp_path: Path, synthetic_sample_pdf: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Unrecoverable page text extraction errors raise PDFExtractionError."""
        from pypdf._page import PageObject

        def broken_extract_text(self: PageObject, *args: object, **kwargs: object) -> str:
            raise RuntimeError("Simulated corrupt text stream on page")

        monkeypatch.setattr(PageObject, "extract_text", broken_extract_text)

        extractor = PDFExtractor(data_dir=tmp_path)
        doc = DocumentMetadata(
            document_id="failing_page_doc",
            title="Failing Page Document",
            authoritative_source_url="https://example.gov.in/fail.pdf",
            facility_tier_scope=[FacilityTier.SHC_HWC],
            local_relative_path="synthetic_demo.pdf",
            is_downloaded=True,
            is_verified=False,
        )

        from app.ingestion.pdf_extractor import PDFExtractionError

        with pytest.raises(PDFExtractionError) as exc_info:
            extractor.extract_pages(doc)
        assert "Failed to extract text from page 1" in str(exc_info.value)
