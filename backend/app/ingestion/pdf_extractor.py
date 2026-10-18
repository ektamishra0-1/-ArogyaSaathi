"""Reliable, offline PDF text extraction with page-level provenance.

Extracts text from local PDF documents page-by-page while strictly preserving:
- Original one-based page numbering.
- Document identification and authoritative source provenance.
- Verification and official status (without mutating registry models).
- Offline isolation with zero network requests.
- Path-traversal protection reusing the manifest loader's data directory boundaries.
"""

from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import EmptyFileError, PyPdfError

from app.ingestion.manifest_loader import ManifestLoader
from app.schemas.documents import DocumentMetadata, ExtractedPDFPage


class PDFExtractionError(Exception):
    """Base exception for all PDF extraction errors in ArogyaSaathi."""


class PDFNotFoundError(PDFExtractionError, FileNotFoundError):
    """Raised when the specified PDF file cannot be found on disk."""


class PDFCorruptError(PDFExtractionError):
    """Raised when the PDF file is empty, malformed, or unreadable."""


class PDFPathTraversalError(PDFExtractionError, ValueError):
    """Raised when a PDF file path escapes the configured data directory."""


class PDFExtractor:
    """Extracts text page-by-page from local PDF files with strict provenance tracking."""

    def __init__(
        self,
        data_dir: Path | str | None = None,
        loader: ManifestLoader | None = None,
    ) -> None:
        """Initialize the extractor with a data directory root.

        Args:
            data_dir: Optional path to data directory root.
            loader: Optional ManifestLoader instance to reuse path resolution.
        """
        self.loader = loader if loader is not None else ManifestLoader(data_dir=data_dir)
        self.data_dir = self.loader.data_dir

    def resolve_path(self, path: Path | str) -> Path:
        """Resolve and validate a PDF file path against data directory boundaries.

        Reuses ManifestLoader's path-resolution logic to prevent directory traversal.

        Args:
            path: Relative or absolute path to the PDF file.

        Returns:
            Resolved absolute Path within the allowed data directory.

        Raises:
            PDFPathTraversalError: If path escapes the configured data directory.
        """
        p = Path(path)
        if not p.is_absolute():
            try:
                return self.loader.resolve_document_path(str(p))
            except ValueError as err:
                raise PDFPathTraversalError(str(err)) from err

        resolved = p.resolve()
        try:
            resolved.relative_to(self.data_dir)
        except ValueError as err:
            raise PDFPathTraversalError(
                f"Path traversal detected: '{path}' escapes data directory '{self.data_dir}'."
            ) from err

        return resolved

    def extract_pages(
        self,
        doc: DocumentMetadata,
        pdf_path: Path | str | None = None,
    ) -> list[ExtractedPDFPage]:
        """Extract text from all pages of a PDF document with page-level provenance.

        Args:
            doc: Validated DocumentMetadata instance.
            pdf_path: Optional explicit file path. If None, uses doc.local_relative_path.

        Returns:
            List of ExtractedPDFPage records preserving 1-based page numbers.

        Raises:
            PDFPathTraversalError: If the resolved path escapes the data directory.
            PDFNotFoundError: If the PDF file does not exist on disk.
            PDFCorruptError: If the PDF file is empty (0 bytes) or corrupted.
            PDFExtractionError: If page text extraction fails unrecoverably.
        """
        target_path_input = pdf_path if pdf_path is not None else doc.local_relative_path
        if not target_path_input:
            raise PDFNotFoundError(
                f"Document '{doc.document_id}' has no local file path configured and none was provided."
            )

        resolved_path = self.resolve_path(target_path_input)

        if not resolved_path.is_file():
            raise PDFNotFoundError(
                f"PDF file for document '{doc.document_id}' not found at: {resolved_path}"
            )

        try:
            reader = PdfReader(resolved_path)
            total_pages = len(reader.pages)
        except EmptyFileError as err:
            raise PDFCorruptError(
                f"PDF file for document '{doc.document_id}' is empty (0 bytes): {resolved_path}"
            ) from err
        except (PyPdfError, OSError) as err:
            raise PDFCorruptError(
                f"PDF file for document '{doc.document_id}' is corrupt or unreadable: {resolved_path}. "
                f"Details: {err}"
            ) from err

        extracted_pages: list[ExtractedPDFPage] = []
        for index in range(total_pages):
            page_number = index + 1
            page = reader.pages[index]
            try:
                raw_text = page.extract_text()
                page_text = raw_text if raw_text is not None else ""
            except Exception as err:
                raise PDFExtractionError(
                    f"Failed to extract text from page {page_number} of document "
                    f"'{doc.document_id}': {err}"
                ) from err

            extracted_page = ExtractedPDFPage.from_document_page(
                doc=doc,
                page_number=page_number,
                text=page_text,
            )
            extracted_pages.append(extracted_page)

        return extracted_pages
