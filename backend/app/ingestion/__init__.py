"""ArogyaSaathi Ingestion Package.

Provides manifest loading, document integrity verification,
and provenance tracking for public health documentation.
"""

from app.ingestion.ingestion_pipeline import (
    ChecksumMismatchError,
    DocumentIngestionPipeline,
    DocumentNotDownloadedError,
    DocumentNotRegisteredError,
    DocumentUnverifiedError,
    IngestionError,
    IngestionResult,
    IngestionStats,
    OutputSerializationError,
    deserialize_chunks_from_jsonl,
    serialize_chunks_to_jsonl,
)
from app.ingestion.manifest_loader import ChecksumStatus, LocalFileInspection, ManifestLoader
from app.ingestion.pdf_extractor import (
    PDFCorruptError,
    PDFExtractionError,
    PDFExtractor,
    PDFNotFoundError,
    PDFPathTraversalError,
)
from app.ingestion.text_chunker import TextChunker

__all__ = [
    "ChecksumMismatchError",
    "ChecksumStatus",
    "DocumentIngestionPipeline",
    "DocumentNotDownloadedError",
    "DocumentNotRegisteredError",
    "DocumentUnverifiedError",
    "IngestionError",
    "IngestionResult",
    "IngestionStats",
    "LocalFileInspection",
    "ManifestLoader",
    "OutputSerializationError",
    "PDFCorruptError",
    "PDFExtractionError",
    "PDFExtractor",
    "PDFNotFoundError",
    "PDFPathTraversalError",
    "TextChunker",
    "deserialize_chunks_from_jsonl",
    "serialize_chunks_to_jsonl",
]
