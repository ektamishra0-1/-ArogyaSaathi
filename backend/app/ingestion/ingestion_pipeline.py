"""ArogyaSaathi Offline Document Ingestion Pipeline.

Connects manifest loading, deterministic SHA-256 integrity inspection,
page-by-page PDF extraction, character-based text chunking, and deterministic
JSONL serialization into a reproducible offline pipeline.

IMPORTANT SAFETY AND TRUST INVARIANTS:
1. Unverified or synthetic documents are strictly rejected before extraction.
2. Local file checksums must match expected manifest hashes exactly.
3. 1-based physical page numbers and document provenance are preserved across chunks.
4. Pages without extractable text are recorded in extraction statistics but excluded
   from retrieval chunks.
5. Document manifests are NOT mutated to is_indexed=true simply because chunks were
   extracted or written to disk. An indexed state requires promotion to a deployed
   production search store.
6. Output serialization to JSONL is deterministic, ordered, and reproducible.
"""

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from app.ingestion.manifest_loader import ChecksumStatus, ManifestLoader
from app.ingestion.pdf_extractor import PDFExtractor
from app.ingestion.text_chunker import TextChunker
from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.embedding_model import EmbeddingModel
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.semantic_retriever import SemanticRetriever
from app.schemas.documents import DocumentChunk, DocumentMetadata

logger = logging.getLogger(__name__)


class IngestionStats(BaseModel):
    """Summary metrics for a document ingestion run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    document_id: str
    document_title: str
    source_url: str
    expected_sha256: str
    calculated_sha256: str
    total_pages: int
    pages_with_text: int
    blank_pages: int
    total_characters_extracted: int
    total_chunks: int
    chunk_size: int
    chunk_overlap: int
    min_chunk_length: int
    max_chunk_length: int
    avg_chunk_length: float
    artifact_path: str | None = None


class IngestionResult(BaseModel):
    """Output of a successful document ingestion execution."""

    model_config = ConfigDict(extra="forbid")

    stats: IngestionStats
    chunks: list[DocumentChunk]


class IngestionError(Exception):
    """Base exception for all document ingestion pipeline errors."""


class DocumentNotRegisteredError(IngestionError, KeyError):
    """Raised when the specified document_id is not in the manifest."""


class DocumentUnverifiedError(IngestionError, ValueError):
    """Raised when a document is unverified, lacks verification basis, or is synthetic."""


class DocumentNotDownloadedError(IngestionError, ValueError):
    """Raised when a document is not marked as downloaded or has no local relative path."""


class ChecksumMismatchError(IngestionError, ValueError):
    """Raised when the local file checksum does not match the manifest expected SHA-256."""


class OutputSerializationError(IngestionError, OSError):
    """Raised when writing or reading JSONL chunk artifacts fails."""


def serialize_chunks_to_jsonl(
    chunks: Sequence[DocumentChunk],
    target_path: Path | str,
) -> Path:
    """Serialize document chunks deterministically to a JSONL file.

    Each line is a serialized DocumentChunk JSON object with sorted keys.
    Writes to a temporary sibling file and replaces atomically.

    Args:
        chunks: Sequence of DocumentChunk records to write.
        target_path: Destination path for the JSONL artifact.

    Returns:
        Resolved Path to the written JSONL file.

    Raises:
        OutputSerializationError: If directory creation or writing fails.
    """
    path = Path(target_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(f"{path.suffix}.tmp")
    try:
        with open(temp_path, "w", encoding="utf-8") as f:
            for chunk in chunks:
                line = json.dumps(
                    chunk.model_dump(mode="json"),
                    sort_keys=True,
                    ensure_ascii=False,
                )
                f.write(line + "\n")
        temp_path.replace(path)
        return path
    except Exception as err:
        if temp_path.is_file():
            temp_path.unlink(missing_ok=True)
        raise OutputSerializationError(f"Failed to serialize chunks to '{path}': {err}") from err


def deserialize_chunks_from_jsonl(source_path: Path | str) -> list[DocumentChunk]:
    """Read and validate DocumentChunk objects from a JSONL file.

    Args:
        source_path: Path to the JSONL file.

    Returns:
        List of validated DocumentChunk objects in source order.

    Raises:
        OutputSerializationError: If the file does not exist, cannot be read,
            or contains invalid/corrupt chunk records.
    """
    path = Path(source_path).resolve()
    if not path.is_file():
        raise OutputSerializationError(f"Chunk artifact not found: {path}")

    chunks: list[DocumentChunk] = []
    try:
        with open(path, encoding="utf-8") as f:
            for line_no, raw_line in enumerate(f, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    chunk = DocumentChunk.model_validate(data)
                    chunks.append(chunk)
                except Exception as line_err:
                    raise OutputSerializationError(
                        f"Malformed chunk record at line {line_no} in '{path}': {line_err}"
                    ) from line_err
        return chunks
    except OutputSerializationError:
        raise
    except Exception as err:
        raise OutputSerializationError(
            f"Failed to read chunk artifact from '{path}': {err}"
        ) from err


class DocumentIngestionPipeline:
    """Executes offline document verification, extraction, chunking, and serialization."""

    def __init__(
        self,
        data_dir: Path | str | None = None,
        manifest_loader: ManifestLoader | None = None,
        pdf_extractor: PDFExtractor | None = None,
        text_chunker: TextChunker | None = None,
        output_dir: Path | str | None = None,
        preserve_table_context: bool = False,
    ) -> None:
        """Initialize the document ingestion pipeline with modular components.

        Args:
            data_dir: Base directory containing manifest and documents.
            manifest_loader: Optional configured ManifestLoader.
            pdf_extractor: Optional configured PDFExtractor.
            text_chunker: Optional configured TextChunker.
            output_dir: Optional output directory for processed artifacts.
            preserve_table_context: Whether default chunker preserves table context headers (default False).
        """
        self.loader = (
            manifest_loader if manifest_loader is not None else ManifestLoader(data_dir=data_dir)
        )
        self.data_dir = self.loader.data_dir
        self.extractor = (
            pdf_extractor if pdf_extractor is not None else PDFExtractor(loader=self.loader)
        )
        self.chunker = (
            text_chunker
            if text_chunker is not None
            else TextChunker(
                chunk_size=500,
                chunk_overlap=50,
                preserve_table_context=preserve_table_context,
            )
        )
        self.output_dir = (
            Path(output_dir).resolve()
            if output_dir is not None
            else (self.data_dir / "processed").resolve()
        )

    def validate_document_eligibility(self, doc: DocumentMetadata) -> None:
        """Validate that a registered document meets all prerequisites for ingestion.

        Enforces:
        - Document is not synthetic demo data.
        - Document is marked as verified with a non-empty verification basis.
        - Document is marked as downloaded with a configured local relative path.

        Args:
            doc: DocumentMetadata record to evaluate.

        Raises:
            DocumentUnverifiedError: If document is synthetic, unverified, or lacks basis.
            DocumentNotDownloadedError: If document is not downloaded or path is missing.
        """
        if doc.is_synthetic_demo:
            raise DocumentUnverifiedError(
                f"Document '{doc.document_id}' is synthetic demo data and cannot be "
                f"ingested as official verified public-health policy."
            )
        if not doc.is_verified:
            raise DocumentUnverifiedError(
                f"Document '{doc.document_id}' has not been verified against official records. "
                f"Unverified documents cannot enter the ingestion pipeline."
            )
        if not doc.verification_basis or not doc.verification_basis.strip():
            raise DocumentUnverifiedError(
                f"Document '{doc.document_id}' lacks an authoritative verification basis."
            )
        if not doc.is_downloaded or not doc.local_relative_path:
            raise DocumentNotDownloadedError(
                f"Document '{doc.document_id}' is marked not downloaded or missing local path."
            )

    def ingest_document(
        self,
        document_id: str,
        write_artifact: bool = True,
    ) -> IngestionResult:
        """Ingest a registered, verified document into searchable chunks with full provenance.

        Args:
            document_id: The unique identifier of the document in the manifest.
            write_artifact: Whether to write the resulting chunks to a JSONL artifact.

        Returns:
            IngestionResult containing summary metrics and list of DocumentChunk objects.

        Raises:
            DocumentNotRegisteredError: If document_id is not in the manifest.
            DocumentUnverifiedError: If document is unverified or synthetic.
            DocumentNotDownloadedError: If document is not downloaded or path missing.
            ChecksumMismatchError: If local file checksum does not match expected SHA-256.
            PDFExtractionError: If PDF text extraction fails.
            OutputSerializationError: If artifact writing fails.
        """
        registry = self.loader.load_manifest()
        doc = registry.get_document(document_id)
        if doc is None:
            raise DocumentNotRegisteredError(
                f"Document '{document_id}' was not found in document manifest."
            )

        # 1. Validate eligibility
        self.validate_document_eligibility(doc)

        # 2. Inspect local file checksum
        inspection = self.loader.inspect_local_file(doc)
        if inspection.checksum_status != ChecksumStatus.MATCH:
            raise ChecksumMismatchError(
                f"Checksum verification failed for document '{document_id}': "
                f"status={inspection.checksum_status}, expected='{doc.expected_sha256}', "
                f"calculated='{inspection.calculated_sha256}'."
            )

        # 3. Extract pages through existing PDFExtractor
        pages = self.extractor.extract_pages(doc)
        total_pages = len(pages)
        pages_with_text = [p for p in pages if p.has_text]
        blank_pages = total_pages - len(pages_with_text)
        total_characters = sum(p.character_count for p in pages)

        # 4. Chunk text through existing TextChunker (excluding non-extractable pages)
        chunks = self.chunker.chunk_pages(pages_with_text)
        total_chunks = len(chunks)

        # 5. Verify chunk provenance integrity
        for chunk in chunks:
            if chunk.document_id != doc.document_id:
                raise IngestionError(
                    f"Chunk provenance error: chunk document_id '{chunk.document_id}' "
                    f"does not match source '{doc.document_id}'."
                )
            if not chunk.is_official_document:
                raise IngestionError(
                    f"Chunk provenance error: chunk '{chunk.chunk_id}' is not official."
                )
            if not chunk.is_verified:
                raise IngestionError(
                    f"Chunk provenance error: chunk '{chunk.chunk_id}' is not verified."
                )

        # 6. Compute statistics
        if total_chunks > 0:
            min_len = min(c.character_count for c in chunks)
            max_len = max(c.character_count for c in chunks)
            avg_len = sum(c.character_count for c in chunks) / total_chunks
        else:
            min_len = 0
            max_len = 0
            avg_len = 0.0

        # 7. Write artifact if requested
        artifact_path: str | None = None
        if write_artifact:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            out_file = self.output_dir / f"{document_id}_chunks.jsonl"
            serialize_chunks_to_jsonl(chunks, out_file)
            artifact_path = str(out_file)

        stats = IngestionStats(
            document_id=doc.document_id,
            document_title=doc.title,
            source_url=doc.authoritative_source_url,
            expected_sha256=doc.expected_sha256 or "",
            calculated_sha256=inspection.calculated_sha256 or "",
            total_pages=total_pages,
            pages_with_text=len(pages_with_text),
            blank_pages=blank_pages,
            total_characters_extracted=total_characters,
            total_chunks=total_chunks,
            chunk_size=self.chunker.chunk_size,
            chunk_overlap=self.chunker.chunk_overlap,
            min_chunk_length=min_len,
            max_chunk_length=max_len,
            avg_chunk_length=round(avg_len, 2),
            artifact_path=artifact_path,
        )

        return IngestionResult(stats=stats, chunks=chunks)

    def build_bm25_retriever(
        self,
        chunks: Sequence[DocumentChunk],
        allow_unverified_dev_chunks: bool = False,
        offline_evaluation_mode: bool = False,
    ) -> BM25Retriever:
        """Expose chunks to BM25Retriever.

        Args:
            chunks: DocumentChunk records to index.
            allow_unverified_dev_chunks: Development opt-in allowing unverified/synthetic
                chunks for quick local testing.
            offline_evaluation_mode: Explicit flag for offline candidate evaluation of
                verified chunks before production index-store promotion.

        Returns:
            Configured BM25Retriever indexing the provided chunks.
        """
        registry = self.loader.load_manifest()
        return BM25Retriever(
            chunks=chunks,
            document_registry=registry,
            allow_unverified_dev_chunks=allow_unverified_dev_chunks,
            offline_evaluation_mode=offline_evaluation_mode,
        )

    def build_semantic_retriever(
        self,
        chunks: Sequence[DocumentChunk],
        embedding_model: EmbeddingModel,
        allow_unverified_dev_chunks: bool = False,
        offline_evaluation_mode: bool = False,
    ) -> SemanticRetriever:
        """Expose chunks to SemanticRetriever.

        Args:
            chunks: DocumentChunk records to index.
            embedding_model: Embedding model instance to generate embeddings.
            allow_unverified_dev_chunks: Development opt-in.
            offline_evaluation_mode: Explicit flag for offline candidate evaluation.

        Returns:
            Configured SemanticRetriever indexing the provided chunks.
        """
        registry = self.loader.load_manifest()
        return SemanticRetriever(
            embedding_model=embedding_model,
            chunks=chunks,
            document_registry=registry,
            allow_unverified_dev_chunks=allow_unverified_dev_chunks,
            offline_evaluation_mode=offline_evaluation_mode,
        )

    def build_hybrid_retriever(
        self,
        chunks: Sequence[DocumentChunk],
        embedding_model: EmbeddingModel,
        allow_unverified_dev_chunks: bool = False,
        offline_evaluation_mode: bool = False,
    ) -> HybridRetriever:
        """Expose chunks to HybridRetriever combining BM25 and Semantic retrieval.

        Args:
            chunks: DocumentChunk records to index.
            embedding_model: Embedding model instance for semantic retrieval.
            allow_unverified_dev_chunks: Development opt-in.
            offline_evaluation_mode: Explicit flag for offline candidate evaluation.

        Returns:
            Configured HybridRetriever combining BM25 and Semantic retrievers.
        """
        bm25 = self.build_bm25_retriever(
            chunks=chunks,
            allow_unverified_dev_chunks=allow_unverified_dev_chunks,
            offline_evaluation_mode=offline_evaluation_mode,
        )
        semantic = self.build_semantic_retriever(
            chunks=chunks,
            embedding_model=embedding_model,
            allow_unverified_dev_chunks=allow_unverified_dev_chunks,
            offline_evaluation_mode=offline_evaluation_mode,
        )
        return HybridRetriever(
            bm25_retriever=bm25,
            semantic_retriever=semantic,
            allow_unverified_dev_chunks=allow_unverified_dev_chunks,
            offline_evaluation_mode=offline_evaluation_mode,
        )

    def build_evaluation_bm25_retriever(
        self,
        chunks: Sequence[DocumentChunk],
    ) -> BM25Retriever:
        """Expose verified candidate chunks to BM25Retriever in offline evaluation mode."""
        return self.build_bm25_retriever(
            chunks=chunks,
            allow_unverified_dev_chunks=False,
            offline_evaluation_mode=True,
        )

    def build_evaluation_hybrid_retriever(
        self,
        chunks: Sequence[DocumentChunk],
        embedding_model: EmbeddingModel,
    ) -> HybridRetriever:
        """Expose verified candidate chunks to HybridRetriever in offline evaluation mode."""
        return self.build_hybrid_retriever(
            chunks=chunks,
            embedding_model=embedding_model,
            allow_unverified_dev_chunks=False,
            offline_evaluation_mode=True,
        )


def main() -> int:
    """CLI entrypoint for running the document ingestion pipeline."""
    parser = argparse.ArgumentParser(description="ArogyaSaathi Offline Document Ingestion Pipeline")
    parser.add_argument(
        "--document-id",
        default="iphs_2022_shc_hwc_uhwc",
        help="Document ID to ingest (default: iphs_2022_shc_hwc_uhwc)",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=500,
        help="Chunk size in characters (default: 500)",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=50,
        help="Chunk overlap in characters (default: 50)",
    )
    parser.add_argument(
        "--no-artifact",
        action="store_true",
        help="Skip writing JSONL artifact to disk",
    )
    parser.add_argument(
        "--preserve-table-context",
        action="store_true",
        help="Preserve table header context in continuation chunks",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    pipeline = DocumentIngestionPipeline(
        text_chunker=TextChunker(
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            preserve_table_context=args.preserve_table_context,
        )
    )

    try:
        result = pipeline.ingest_document(
            document_id=args.document_id,
            write_artifact=not args.no_artifact,
        )
        print("\n=== Ingestion Completed Successfully ===")
        print(f"Document ID:               {result.stats.document_id}")
        print(f"Document Title:            {result.stats.document_title}")
        print(f"Total Pages:               {result.stats.total_pages}")
        print(f"Pages with Text:           {result.stats.pages_with_text}")
        print(f"Blank / Non-Text Pages:    {result.stats.blank_pages}")
        print(f"Total Extracted Chars:     {result.stats.total_characters_extracted}")
        print(f"Total Chunks Generated:    {result.stats.total_chunks}")
        print(
            f"Chunk Size / Overlap:      {result.stats.chunk_size} / {result.stats.chunk_overlap}"
        )
        print(
            f"Min / Max / Avg Length:    {result.stats.min_chunk_length} / "
            f"{result.stats.max_chunk_length} / {result.stats.avg_chunk_length}"
        )
        print(f"Artifact Path:             {result.stats.artifact_path}")
        return 0
    except Exception as err:
        print(f"\nIngestion failed: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
