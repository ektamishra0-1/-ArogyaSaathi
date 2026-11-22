"""Unit and integration tests for the ArogyaSaathi offline document ingestion pipeline.

Tests cover:
1. Rejection of unregistered, unverified, unsubstantiated, or synthetic documents.
2. Rejection of un-downloaded documents or documents with missing local files.
3. Rejection of documents whose local checksum does not match expected manifest hash.
4. Successful ingestion of synthetic multi-page PDFs with text and blank pages.
5. Exclusion of blank and whitespace-only pages from chunks while recording them in statistics.
6. Complete preservation of source provenance (document_id, title, URL, 1-based page numbers).
7. Deterministic execution and stable chunk IDs across repeated runs.
8. Serialization and deserialization of DocumentChunk records to/from JSONL artifacts.
9. Safe handling of malformed or corrupted JSONL artifacts.
10. Exposure of ingested chunks to BM25, Semantic, and Hybrid retrievers.
11. Verification that unverified documents can never enter production retrieval.
12. CLI entrypoint execution and argument handling.
13. Real-document integration run on official IPHS 2022 Volume-IV guideline.
"""

import hashlib
import io
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from app.ingestion.ingestion_pipeline import (
    ChecksumMismatchError,
    DocumentIngestionPipeline,
    DocumentNotDownloadedError,
    DocumentNotRegisteredError,
    DocumentUnverifiedError,
    IngestionError,
    OutputSerializationError,
    deserialize_chunks_from_jsonl,
    main,
    serialize_chunks_to_jsonl,
)
from app.ingestion.text_chunker import TextChunker
from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.embedding_model import FakeEmbeddingModel
from app.schemas.documents import (
    DocumentChunk,
    DocumentMetadata,
    ExtractedPDFPage,
    FacilityTier,
)


def create_synthetic_pdf_bytes(pages_text: list[str]) -> bytes:
    """Generate deterministic, valid synthetic PDF bytes for testing."""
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
def synthetic_pipeline_env(tmp_path: Path) -> tuple[DocumentIngestionPipeline, Path]:
    """Create a temporary pipeline environment with a synthetic verified document."""
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)

    # 4 pages: page 1 has text, page 2 is blank, page 3 has text, page 4 is empty
    pages_text = [
        "First page of synthetic Sub-Health Centre service guidelines with maternal care information.",
        "",
        "Third page describing diagnostic tests and immunization schedules available at health centres.",
        "   \n\t  ",
    ]
    pdf_bytes = create_synthetic_pdf_bytes(pages_text)
    pdf_file = data_dir / "synthetic_doc.pdf"
    pdf_file.write_bytes(pdf_bytes)
    sha256_hash = hashlib.sha256(pdf_bytes).hexdigest()

    manifest_data = {
        "manifest_version": "1.0.0",
        "last_updated": "2026-10-19",
        "documents": [
            {
                "document_id": "synthetic_verified_doc",
                "title": "Synthetic Verified Guideline for Health Centres",
                "authoritative_source_url": "https://nhsrcindia.org/synthetic/guidelines.pdf",
                "publication_year": 2022,
                "facility_tier_scope": ["SHC_HWC"],
                "local_relative_path": "synthetic_doc.pdf",
                "expected_sha256": sha256_hash,
                "is_downloaded": True,
                "is_verified": True,
                "verification_basis": "Verified against official test registry catalogue.",
                "is_indexed": False,
                "is_synthetic_demo": False,
                "synthetic_demo_label": None,
                "notes": "Synthetic document for testing pipeline extraction and chunking.",
            }
        ],
    }

    manifest_file = data_dir / "document_manifest.json"
    manifest_file.write_text(json.dumps(manifest_data, indent=2), encoding="utf-8")

    pipeline = DocumentIngestionPipeline(
        data_dir=data_dir,
        output_dir=data_dir / "processed",
        text_chunker=TextChunker(chunk_size=50, chunk_overlap=10),
    )
    return pipeline, data_dir


class TestDocumentIngestionPipelineValidation:
    """Test validation and trust enforcement before ingestion starts."""

    def test_missing_document_in_manifest_raises_error(
        self, synthetic_pipeline_env: tuple[DocumentIngestionPipeline, Path]
    ) -> None:
        """Querying a document ID not present in the manifest raises DocumentNotRegisteredError."""
        pipeline, _ = synthetic_pipeline_env
        with pytest.raises(DocumentNotRegisteredError) as exc_info:
            pipeline.ingest_document("non_existent_doc_id")
        assert "not found in document manifest" in str(exc_info.value)

    def test_unverified_document_rejected(
        self, synthetic_pipeline_env: tuple[DocumentIngestionPipeline, Path]
    ) -> None:
        """An unverified document is rejected by validate_document_eligibility."""
        pipeline, _ = synthetic_pipeline_env
        doc = DocumentMetadata(
            document_id="unverified_doc",
            title="Unverified Doc",
            authoritative_source_url="https://example.gov.in/doc.pdf",
            facility_tier_scope=[FacilityTier.SHC_HWC],
            local_relative_path="doc.pdf",
            is_downloaded=True,
            is_verified=False,
        )
        with pytest.raises(DocumentUnverifiedError) as exc_info:
            pipeline.validate_document_eligibility(doc)
        assert "has not been verified against official records" in str(exc_info.value)

    def test_unsubstantiated_verification_basis_rejected(
        self, synthetic_pipeline_env: tuple[DocumentIngestionPipeline, Path]
    ) -> None:
        """A document with empty verification basis is rejected by validate_document_eligibility."""
        pipeline, _ = synthetic_pipeline_env
        doc = DocumentMetadata(
            document_id="unsubstantiated_doc",
            title="Unsubstantiated Doc",
            authoritative_source_url="https://example.gov.in/doc.pdf",
            facility_tier_scope=[FacilityTier.SHC_HWC],
            local_relative_path="doc.pdf",
            is_downloaded=True,
            is_verified=True,
            verification_basis="Temporary basis",
        )
        object.__setattr__(doc, "verification_basis", "   ")
        with pytest.raises(DocumentUnverifiedError) as exc_info:
            pipeline.validate_document_eligibility(doc)
        assert "lacks an authoritative verification basis" in str(exc_info.value)

    def test_synthetic_demo_document_rejected(
        self, synthetic_pipeline_env: tuple[DocumentIngestionPipeline, Path]
    ) -> None:
        """A synthetic demo document cannot be ingested as official policy."""
        pipeline, _ = synthetic_pipeline_env
        doc = DocumentMetadata(
            document_id="synthetic_demo_doc",
            title="Synthetic Demo Doc",
            authoritative_source_url="https://example.gov.in/demo.pdf",
            facility_tier_scope=[FacilityTier.SHC_HWC],
            local_relative_path="demo.pdf",
            is_downloaded=True,
            is_verified=False,
            is_synthetic_demo=True,
            synthetic_demo_label="SYNTHETIC DEMO DATA, NOT REAL POLICY",
        )
        with pytest.raises(DocumentUnverifiedError) as exc_info:
            pipeline.validate_document_eligibility(doc)
        assert "is synthetic demo data and cannot be ingested" in str(exc_info.value)

    def test_not_downloaded_document_rejected(
        self, synthetic_pipeline_env: tuple[DocumentIngestionPipeline, Path]
    ) -> None:
        """A document marked as not downloaded or without local relative path is rejected."""
        pipeline, _ = synthetic_pipeline_env
        # Case 1: is_downloaded is False
        doc1 = DocumentMetadata(
            document_id="not_downloaded_doc",
            title="Not Downloaded Doc",
            authoritative_source_url="https://example.gov.in/doc.pdf",
            facility_tier_scope=[FacilityTier.SHC_HWC],
            local_relative_path="doc.pdf",
            is_downloaded=False,
            is_verified=True,
            verification_basis="Official State Gazette",
        )
        with pytest.raises(DocumentNotDownloadedError):
            pipeline.validate_document_eligibility(doc1)

        # Case 2: local_relative_path is None
        doc2 = DocumentMetadata(
            document_id="no_path_doc",
            title="No Path Doc",
            authoritative_source_url="https://example.gov.in/doc.pdf",
            facility_tier_scope=[FacilityTier.SHC_HWC],
            local_relative_path=None,
            is_downloaded=True,
            is_verified=True,
            verification_basis="Official State Gazette",
        )
        with pytest.raises(DocumentNotDownloadedError):
            pipeline.validate_document_eligibility(doc2)

    def test_missing_local_file_rejected_as_checksum_error(
        self, synthetic_pipeline_env: tuple[DocumentIngestionPipeline, Path]
    ) -> None:
        """A document whose local PDF file is missing fails checksum verification."""
        pipeline, data_dir = synthetic_pipeline_env
        # Delete the PDF file
        (data_dir / "synthetic_doc.pdf").unlink()

        with pytest.raises(ChecksumMismatchError) as exc_info:
            pipeline.ingest_document("synthetic_verified_doc")
        assert "Checksum verification failed" in str(exc_info.value)
        assert "file_missing" in str(exc_info.value)

    def test_checksum_mismatch_rejected(
        self, synthetic_pipeline_env: tuple[DocumentIngestionPipeline, Path]
    ) -> None:
        """A document whose file checksum does not match expected hash is rejected."""
        pipeline, data_dir = synthetic_pipeline_env
        # Overwrite PDF with altered content
        (data_dir / "synthetic_doc.pdf").write_bytes(b"%PDF-1.4 altered content\n")

        with pytest.raises(ChecksumMismatchError) as exc_info:
            pipeline.ingest_document("synthetic_verified_doc")
        assert "Checksum verification failed" in str(exc_info.value)
        assert "mismatch" in str(exc_info.value)


class TestDocumentIngestionExecution:
    """Test execution of document ingestion and chunk generation."""

    def test_successful_synthetic_ingestion(
        self, synthetic_pipeline_env: tuple[DocumentIngestionPipeline, Path]
    ) -> None:
        """Ingestion processes pages, excludes blank pages, and produces traceable chunks."""
        pipeline, _ = synthetic_pipeline_env
        result = pipeline.ingest_document("synthetic_verified_doc", write_artifact=True)

        assert result.stats.document_id == "synthetic_verified_doc"
        assert result.stats.total_pages == 4
        assert result.stats.pages_with_text == 2
        assert result.stats.blank_pages == 2
        assert result.stats.total_characters_extracted > 0
        assert result.stats.total_chunks > 0

        # Assert all chunks originate ONLY from pages 1 and 3 (not 2 or 4)
        originating_pages = {c.page_number for c in result.chunks}
        assert originating_pages == {1, 3}

        # Assert complete provenance on every chunk
        for chunk in result.chunks:
            assert chunk.document_id == "synthetic_verified_doc"
            assert chunk.document_title == "Synthetic Verified Guideline for Health Centres"
            assert chunk.source_url == "https://nhsrcindia.org/synthetic/guidelines.pdf"
            assert chunk.is_official_document is True
            assert chunk.is_verified is True
            assert chunk.character_count == len(chunk.text)
            assert chunk.character_count > 0

        # Assert length statistics
        assert (
            result.stats.min_chunk_length
            <= result.stats.avg_chunk_length
            <= result.stats.max_chunk_length
        )

        # Assert JSONL artifact was written
        assert result.stats.artifact_path is not None
        artifact_file = Path(result.stats.artifact_path)
        assert artifact_file.is_file()

        # Deserialized artifact matches returned chunks
        deserialized = deserialize_chunks_from_jsonl(artifact_file)
        assert len(deserialized) == len(result.chunks)
        for original, loaded in zip(result.chunks, deserialized, strict=True):
            assert original.chunk_id == loaded.chunk_id
            assert original.text == loaded.text
            assert original.page_number == loaded.page_number
            assert original.chunk_index == loaded.chunk_index

    def test_ingestion_without_writing_artifact(
        self, synthetic_pipeline_env: tuple[DocumentIngestionPipeline, Path]
    ) -> None:
        """When write_artifact=False, chunks are generated in memory and no artifact is saved."""
        pipeline, _ = synthetic_pipeline_env
        result = pipeline.ingest_document("synthetic_verified_doc", write_artifact=False)

        assert result.stats.artifact_path is None
        assert result.stats.total_chunks > 0
        assert len(result.chunks) == result.stats.total_chunks

    def test_empty_document_produces_zero_chunks(self, tmp_path: Path) -> None:
        """A PDF with only blank pages produces 0 chunks and zeroed length stats."""
        data_dir = tmp_path / "data"
        data_dir.mkdir(parents=True)

        pdf_bytes = create_synthetic_pdf_bytes(["", "", ""])
        pdf_file = data_dir / "blank_doc.pdf"
        pdf_file.write_bytes(pdf_bytes)
        sha = hashlib.sha256(pdf_bytes).hexdigest()

        manifest_data = {
            "manifest_version": "1.0.0",
            "last_updated": "2026-10-19",
            "documents": [
                {
                    "document_id": "blank_doc",
                    "title": "Blank Test Document",
                    "authoritative_source_url": "https://example.gov.in/blank.pdf",
                    "publication_year": 2022,
                    "facility_tier_scope": ["SHC_HWC"],
                    "local_relative_path": "blank_doc.pdf",
                    "expected_sha256": sha,
                    "is_downloaded": True,
                    "is_verified": True,
                    "verification_basis": "Verified for blank test suite.",
                    "is_indexed": False,
                    "is_synthetic_demo": False,
                    "synthetic_demo_label": None,
                    "notes": "Blank document fixture.",
                }
            ],
        }
        (data_dir / "document_manifest.json").write_text(
            json.dumps(manifest_data), encoding="utf-8"
        )

        pipeline = DocumentIngestionPipeline(data_dir=data_dir)
        result = pipeline.ingest_document("blank_doc", write_artifact=False)

        assert result.stats.total_pages == 3
        assert result.stats.pages_with_text == 0
        assert result.stats.blank_pages == 3
        assert result.stats.total_characters_extracted == 0
        assert result.stats.total_chunks == 0
        assert result.stats.min_chunk_length == 0
        assert result.stats.max_chunk_length == 0
        assert result.stats.avg_chunk_length == 0.0
        assert len(result.chunks) == 0


class TestIngestionDeterminismAndStableChunkIDs:
    """Test reproducibility across multiple executions."""

    def test_deterministic_output_across_runs(
        self, synthetic_pipeline_env: tuple[DocumentIngestionPipeline, Path]
    ) -> None:
        """Repeated ingestion runs on the same document produce identical chunks and stats."""
        pipeline, _ = synthetic_pipeline_env

        run1 = pipeline.ingest_document("synthetic_verified_doc", write_artifact=False)
        run2 = pipeline.ingest_document("synthetic_verified_doc", write_artifact=False)

        assert run1.stats == run2.stats
        assert len(run1.chunks) == len(run2.chunks)

        for c1, c2 in zip(run1.chunks, run2.chunks, strict=True):
            assert c1.chunk_id == c2.chunk_id
            assert c1.text == c2.text
            assert c1.page_number == c2.page_number
            assert c1.chunk_index == c2.chunk_index
            assert c1.character_count == c2.character_count

    @pytest.mark.parametrize(
        ("tamper_field", "tamper_value", "expected_msg"),
        [
            ("document_id", "wrong_id", "chunk document_id 'wrong_id' does not match"),
            ("is_official_document", False, "is not official"),
            ("is_verified", False, "is not verified"),
        ],
    )
    def test_chunk_provenance_tamper_detection(
        self,
        synthetic_pipeline_env: tuple[DocumentIngestionPipeline, Path],
        tamper_field: str,
        tamper_value: object,
        expected_msg: str,
    ) -> None:
        """Pipeline raises IngestionError if chunk provenance violates source document metadata."""
        pipeline, _ = synthetic_pipeline_env

        class TamperedChunker(TextChunker):
            def chunk_pages(self, pages: list[ExtractedPDFPage]) -> list[DocumentChunk]:
                chunks = super().chunk_pages(pages)
                if chunks:
                    object.__setattr__(chunks[0], tamper_field, tamper_value)
                return chunks

        tampered_pipeline = DocumentIngestionPipeline(
            data_dir=pipeline.data_dir,
            text_chunker=TamperedChunker(chunk_size=50, chunk_overlap=10),
        )

        with pytest.raises(IngestionError) as exc_info:
            tampered_pipeline.ingest_document("synthetic_verified_doc", write_artifact=False)
        assert expected_msg in str(exc_info.value)


class TestJSONLArtifactSerialization:
    """Test JSONL persistence, atomic replacement, and corruption defense."""

    def test_serialize_and_deserialize_round_trip(self, tmp_path: Path) -> None:
        """Chunks serialize to deterministic JSONL and deserialize accurately."""
        chunk1 = DocumentChunk(
            chunk_id="doc_p1_c0_abc123",
            document_id="doc",
            document_title="Title",
            page_number=1,
            source_url="https://example.gov.in",
            is_official_document=True,
            is_verified=True,
            is_indexed=False,
            text="First chunk content",
            chunk_index=0,
        )
        chunk2 = DocumentChunk(
            chunk_id="doc_p1_c1_def456",
            document_id="doc",
            document_title="Title",
            page_number=1,
            source_url="https://example.gov.in",
            is_official_document=True,
            is_verified=True,
            is_indexed=False,
            text="Second chunk content",
            chunk_index=1,
        )

        out_path = tmp_path / "chunks.jsonl"
        serialize_chunks_to_jsonl([chunk1, chunk2], out_path)
        assert out_path.is_file()

        loaded = deserialize_chunks_from_jsonl(out_path)
        assert len(loaded) == 2
        assert loaded[0] == chunk1
        assert loaded[1] == chunk2

    def test_deserialize_missing_file_raises_error(self, tmp_path: Path) -> None:
        """Attempting to deserialize a nonexistent JSONL file raises OutputSerializationError."""
        with pytest.raises(OutputSerializationError) as exc_info:
            deserialize_chunks_from_jsonl(tmp_path / "missing.jsonl")
        assert "not found" in str(exc_info.value)

    def test_deserialize_malformed_json_raises_error(self, tmp_path: Path) -> None:
        """A JSONL file containing invalid JSON syntax raises OutputSerializationError."""
        bad_file = tmp_path / "corrupt.jsonl"
        bad_file.write_text("{not valid json}\n", encoding="utf-8")

        with pytest.raises(OutputSerializationError) as exc_info:
            deserialize_chunks_from_jsonl(bad_file)
        assert "Malformed chunk record at line 1" in str(exc_info.value)

    def test_deserialize_schema_invalid_record_raises_error(self, tmp_path: Path) -> None:
        """A JSONL file containing JSON that fails DocumentChunk validation raises error."""
        invalid_file = tmp_path / "invalid_schema.jsonl"
        # Missing required chunk_id and text
        invalid_file.write_text(json.dumps({"document_id": "test"}) + "\n", encoding="utf-8")

        with pytest.raises(OutputSerializationError) as exc_info:
            deserialize_chunks_from_jsonl(invalid_file)
        assert "Malformed chunk record at line 1" in str(exc_info.value)

    def test_deserialize_skips_blank_lines(self, tmp_path: Path) -> None:
        """Blank or whitespace-only lines in JSONL are skipped."""
        chunk = DocumentChunk(
            chunk_id="doc_p1_c0_abc123",
            document_id="doc",
            document_title="Title",
            page_number=1,
            source_url="https://example.gov.in",
            is_official_document=True,
            is_verified=True,
            is_indexed=False,
            text="First chunk",
            chunk_index=0,
        )
        file_path = tmp_path / "blank_lines.jsonl"
        line = json.dumps(chunk.model_dump(mode="json"), sort_keys=True)
        file_path.write_text(f"\n   \n{line}\n\n", encoding="utf-8")

        loaded = deserialize_chunks_from_jsonl(file_path)
        assert len(loaded) == 1
        assert loaded[0] == chunk

    def test_serialize_io_error_handling(self, tmp_path: Path) -> None:
        """IO errors during serialization raise OutputSerializationError and clean temp files."""
        chunk = DocumentChunk(
            chunk_id="doc_p1_c0_abc123",
            document_id="doc",
            document_title="Title",
            page_number=1,
            source_url="https://example.gov.in",
            is_official_document=True,
            is_verified=True,
            is_indexed=False,
            text="First chunk",
            chunk_index=0,
        )

        # Case A: Open fails
        unwritable_path = tmp_path / "unwritable" / "target.jsonl"
        with patch("builtins.open", side_effect=OSError("Disk write error")):
            with pytest.raises(OutputSerializationError) as exc_info:
                serialize_chunks_to_jsonl([chunk], unwritable_path)
            assert "Failed to serialize chunks" in str(exc_info.value)

        # Case B: Write fails while temp file exists
        target_path = tmp_path / "write_fail" / "target.jsonl"
        orig_open = open

        def failing_open(path: Path | str, *args: Any, **kwargs: Any) -> Any:
            if str(path).endswith(".tmp"):
                f = orig_open(path, *args, **kwargs)
                f.close()
                raise OSError("Mid-stream write error")
            return orig_open(path, *args, **kwargs)

        with patch("builtins.open", side_effect=failing_open):
            with pytest.raises(OutputSerializationError):
                serialize_chunks_to_jsonl([chunk], target_path)
            assert not (target_path.with_suffix(".tmp")).exists()

    def test_deserialize_read_error(self, tmp_path: Path) -> None:
        """Read errors during deserialization raise OutputSerializationError."""
        file_path = tmp_path / "read_error.jsonl"
        file_path.write_text("{}", encoding="utf-8")

        with patch("builtins.open", side_effect=OSError("Read permission denied")):
            with pytest.raises(OutputSerializationError) as exc_info:
                deserialize_chunks_from_jsonl(file_path)
            assert "Failed to read chunk artifact" in str(exc_info.value)


class TestRetrievalComponentIntegration:
    """Test connecting ingested chunks to BM25, Semantic, and Hybrid retrievers."""

    def test_retrieval_with_development_opt_in(
        self, synthetic_pipeline_env: tuple[DocumentIngestionPipeline, Path]
    ) -> None:
        """Ingested chunks can be indexed and queried via BM25, Semantic, and Hybrid retrievers."""
        pipeline, _ = synthetic_pipeline_env
        result = pipeline.ingest_document("synthetic_verified_doc", write_artifact=False)

        # 1. BM25 retriever
        bm25 = pipeline.build_bm25_retriever(result.chunks, allow_unverified_dev_chunks=True)
        assert bm25.indexed_chunk_count == len(result.chunks)
        bm25_results = bm25.search("maternal care", top_k=3)
        assert len(bm25_results) > 0
        assert bm25_results[0].chunk.page_number == 1

        # 2. Semantic retriever with fast deterministic embedding model
        model = FakeEmbeddingModel(dimension=32)
        semantic = pipeline.build_semantic_retriever(
            result.chunks,
            allow_unverified_dev_chunks=True,
            embedding_model=model,
        )
        assert semantic.indexed_chunk_count == len(result.chunks)
        sem_results = semantic.search("diagnostic tests immunization", top_k=3)
        assert len(sem_results) > 0

        # 3. Hybrid retriever
        hybrid = pipeline.build_hybrid_retriever(
            result.chunks,
            allow_unverified_dev_chunks=True,
            embedding_model=model,
        )
        hybrid_results = hybrid.search("maternal care immunization", top_k=3)
        assert len(hybrid_results) > 0
        for res in hybrid_results:
            assert res.chunk.document_id == "synthetic_verified_doc"
            assert res.chunk.page_number in {1, 3}

    def test_unverified_chunks_excluded_from_production_retrieval(
        self, synthetic_pipeline_env: tuple[DocumentIngestionPipeline, Path]
    ) -> None:
        """In production (allow_unverified_dev_chunks=False), unindexed/unverified chunks are excluded."""
        pipeline, _ = synthetic_pipeline_env
        result = pipeline.ingest_document("synthetic_verified_doc", write_artifact=False)

        # Chunks currently have is_indexed=False because manifest is is_indexed=False
        bm25_prod = pipeline.build_bm25_retriever(result.chunks, allow_unverified_dev_chunks=False)
        assert bm25_prod.indexed_chunk_count == 0

        # Unverified chunk created manually
        unverified_chunk = DocumentChunk(
            chunk_id="unverified_p1_c0",
            document_id="synthetic_verified_doc",
            document_title="Title",
            page_number=1,
            source_url="https://example.gov.in",
            is_official_document=True,
            is_verified=False,  # Unverified
            is_indexed=False,
            text="Unverified clinical claim",
            chunk_index=0,
        )
        bm25_unverified = BM25Retriever(
            chunks=[unverified_chunk],
            allow_unverified_dev_chunks=False,
        )
        assert bm25_unverified.indexed_chunk_count == 0

    def test_retrieval_in_offline_evaluation_mode(
        self, synthetic_pipeline_env: tuple[DocumentIngestionPipeline, Path]
    ) -> None:
        """Verified candidate chunks are accepted in offline evaluation mode via convenience methods."""
        pipeline, _ = synthetic_pipeline_env
        result = pipeline.ingest_document("synthetic_verified_doc", write_artifact=False)

        bm25_eval = pipeline.build_evaluation_bm25_retriever(result.chunks)
        assert bm25_eval.offline_evaluation_mode is True
        assert bm25_eval.indexed_chunk_count == len(result.chunks)

        model = FakeEmbeddingModel(dimension=32)
        hybrid_eval = pipeline.build_evaluation_hybrid_retriever(
            result.chunks, embedding_model=model
        )
        assert hybrid_eval.offline_evaluation_mode is True
        assert hybrid_eval.bm25_retriever.indexed_chunk_count == len(result.chunks)
        assert hybrid_eval.semantic_retriever.indexed_chunk_count == len(result.chunks)


class TestCommandLineInterface:
    """Test CLI execution of ingestion_pipeline module."""

    def test_main_cli_execution_success(
        self, synthetic_pipeline_env: tuple[DocumentIngestionPipeline, Path]
    ) -> None:
        """main() succeeds with valid document ID and parameters."""
        pipeline, _ = synthetic_pipeline_env

        with (
            patch(
                "sys.argv",
                [
                    "ingestion_pipeline",
                    "--document-id",
                    "synthetic_verified_doc",
                    "--chunk-size",
                    "100",
                    "--chunk-overlap",
                    "20",
                ],
            ),
            patch(
                "app.ingestion.ingestion_pipeline.ManifestLoader",
                return_value=pipeline.loader,
            ),
        ):
            exit_code = main()
            assert exit_code == 0

    def test_main_cli_execution_failure(
        self, synthetic_pipeline_env: tuple[DocumentIngestionPipeline, Path]
    ) -> None:
        """main() exits with code 1 when document ID does not exist."""
        pipeline, _ = synthetic_pipeline_env

        with (
            patch(
                "sys.argv",
                ["ingestion_pipeline", "--document-id", "non_existent_doc"],
            ),
            patch(
                "app.ingestion.ingestion_pipeline.ManifestLoader",
                return_value=pipeline.loader,
            ),
        ):
            exit_code = main()
            assert exit_code == 1

    def test_module_main_invocation(self) -> None:
        """Running module directly as __main__ invokes sys.exit(main())."""
        import subprocess
        import sys

        backend_dir = Path(__file__).resolve().parent.parent
        res = subprocess.run(
            [sys.executable, "-m", "app.ingestion.ingestion_pipeline", "--help"],
            capture_output=True,
            text=True,
            check=False,
            cwd=str(backend_dir),
        )
        assert res.returncode == 0
        assert "ArogyaSaathi Offline Document Ingestion Pipeline" in res.stdout


class TestRealDocumentIntegration:
    """Integration check for the real registered IPHS 2022 Volume-IV document."""

    def test_real_iphs_document_ingestion(self) -> None:
        """Process the actual registered 5.1 MB IPHS 2022 Volume-IV PDF and verify metrics."""
        # Use default project data directory backend/data
        pipeline = DocumentIngestionPipeline(
            text_chunker=TextChunker(chunk_size=500, chunk_overlap=50)
        )

        real_pdf_path = pipeline.data_dir / "iphs_2022_shc_hwc_uhwc.pdf"
        if not real_pdf_path.is_file():
            pytest.skip(f"Real PDF not found at {real_pdf_path}")

        result = pipeline.ingest_document("iphs_2022_shc_hwc_uhwc", write_artifact=True)

        # Document Identity and Integrity
        assert result.stats.document_id == "iphs_2022_shc_hwc_uhwc"
        assert (
            result.stats.calculated_sha256
            == "8305677d7a095e8fb270d77d6f09bbd1dfe6b2b1606383ac7a6b0821da86dc54"
        )
        assert result.stats.calculated_sha256 == result.stats.expected_sha256

        # Physical Page Counts
        assert result.stats.total_pages == 120
        assert result.stats.pages_with_text == 99
        assert result.stats.blank_pages == 21
        assert result.stats.total_characters_extracted == 198819

        # Chunk Metrics
        assert result.stats.total_chunks > 400
        assert result.stats.chunk_size == 500
        assert result.stats.chunk_overlap == 50
        assert result.stats.min_chunk_length > 0
        assert result.stats.max_chunk_length <= 550  # Allows slight boundary buffer
        assert 300 <= result.stats.avg_chunk_length <= 500

        # Provenance on 100% of chunks
        for chunk in result.chunks:
            assert chunk.document_id == "iphs_2022_shc_hwc_uhwc"
            assert chunk.is_official_document is True
            assert chunk.is_verified is True
            assert 1 <= chunk.page_number <= 120
            assert chunk.character_count == len(chunk.text)

        # Artifact Validation
        assert result.stats.artifact_path is not None
        artifact_path = Path(result.stats.artifact_path)
        assert artifact_path.is_file()

        loaded_chunks = deserialize_chunks_from_jsonl(artifact_path)
        assert len(loaded_chunks) == len(result.chunks)

        # Hybrid Retrieval Smoke Test
        hybrid = pipeline.build_hybrid_retriever(
            chunks=result.chunks[:100],  # Smoke test over first 100 chunks for speed
            allow_unverified_dev_chunks=True,
            embedding_model=FakeEmbeddingModel(dimension=32),
        )
        search_res = hybrid.search("Sub-Health Centre immunization maternal", top_k=3)
        assert len(search_res) > 0
        assert search_res[0].chunk.document_id == "iphs_2022_shc_hwc_uhwc"
        assert 1 <= search_res[0].chunk.page_number <= 120
