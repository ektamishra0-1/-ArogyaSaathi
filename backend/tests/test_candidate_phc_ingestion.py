"""Regression tests for ArogyaSaathi Phase 7B: IPHS 2022 Volume III Candidate Ingestion & Evaluation.

Verifies:
- Candidate document registration and metadata integrity.
- Ingestion artifact generation, chunk uniqueness, deterministic IDs, and page bounds.
- Production trust boundary preservation: candidate chunks are rejected in production mode (is_indexed=False).
- Offline evaluation mode permits verified candidate evaluation without index promotion.
- Grounded retrieval evaluation benchmark execution on the candidate corpus.
- Preservation of existing Volume-IV document state and chunk artifact.
"""

from pathlib import Path

import pytest

from app.ingestion.ingestion_pipeline import deserialize_chunks_from_jsonl
from app.ingestion.manifest_loader import ChecksumStatus, ManifestLoader
from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.retrieval_evaluator import RetrievalEvaluator, run_evaluation
from app.schemas.documents import FacilityTier


class TestCandidatePHCIngestionAndTrustBoundary:
    """Test suite for Volume III candidate ingestion, trust boundaries, and offline evaluation."""

    @pytest.fixture
    def data_dir(self) -> Path:
        """Resolve backend data directory."""
        return Path(__file__).resolve().parent.parent / "data"

    @pytest.fixture
    def manifest_loader(self, data_dir: Path) -> ManifestLoader:
        """Initialize manifest loader pointing to backend/data."""
        return ManifestLoader(data_dir=data_dir)

    def test_candidate_manifest_registration_invariants(
        self, manifest_loader: ManifestLoader
    ) -> None:
        """Candidate record iphs_2022_phc_uphc must be verified, downloaded, but strictly unindexed."""
        registry = manifest_loader.load_manifest()

        assert len(registry.documents) == 8

        # Existing document must remain unchanged
        v4_doc = registry.get_document("iphs_2022_shc_hwc_uhwc")
        assert v4_doc is not None
        assert v4_doc.is_downloaded is True
        assert v4_doc.is_verified is True
        assert v4_doc.is_indexed is False
        assert set(v4_doc.facility_tier_scope) == {FacilityTier.SHC_HWC, FacilityTier.UHWC}

        # Candidate document must be strictly unindexed and restricted to PHC
        v3_doc = registry.get_document("iphs_2022_phc_uphc")
        assert v3_doc is not None
        assert v3_doc.document_id == "iphs_2022_phc_uphc"
        assert "(Volume-III)" in v3_doc.title
        assert v3_doc.is_downloaded is True
        assert v3_doc.is_verified is True
        assert v3_doc.is_indexed is False
        assert v3_doc.facility_tier_scope == [FacilityTier.PHC]
        assert v3_doc.expected_sha256 == (
            "a214d1bc8daf5fb193e5389a48e36c96591527c78aedb0d48774969ac0895ff5"
        )

        inspection = manifest_loader.inspect_local_file(v3_doc)
        assert inspection.file_exists is True
        assert inspection.checksum_status == ChecksumStatus.MATCH
        assert inspection.calculated_sha256 == v3_doc.expected_sha256

    def test_candidate_chunk_artifact_integrity(self, data_dir: Path) -> None:
        """The candidate chunk artifact must contain unique, deterministic, strictly unindexed chunks."""
        chunks_path = data_dir / "processed" / "iphs_2022_phc_uphc_chunks.jsonl"
        assert chunks_path.is_file(), f"Candidate chunks artifact missing at {chunks_path}"

        chunks = deserialize_chunks_from_jsonl(chunks_path)
        assert len(chunks) == 508

        seen_chunk_ids: set[str] = set()
        for chunk in chunks:
            assert chunk.document_id == "iphs_2022_phc_uphc"
            assert chunk.is_official_document is True
            assert chunk.is_verified is True
            # Mandatory trust invariant: candidate chunks MUST NOT be marked indexed
            assert chunk.is_indexed is False
            assert 1 <= chunk.page_number <= 128
            assert chunk.chunk_id not in seen_chunk_ids
            seen_chunk_ids.add(chunk.chunk_id)
            assert chunk.chunk_id.startswith(f"iphs_2022_phc_uphc_p{chunk.page_number}_c")

    def test_production_retriever_rejects_candidate_chunks(
        self, data_dir: Path, manifest_loader: ManifestLoader
    ) -> None:
        """In production mode (offline_evaluation_mode=False), BM25Retriever rejects unindexed chunks."""
        registry = manifest_loader.load_manifest()
        chunks_path = data_dir / "processed" / "iphs_2022_phc_uphc_chunks.jsonl"
        chunks = deserialize_chunks_from_jsonl(chunks_path)

        bm25_prod = BM25Retriever(
            chunks=chunks,
            document_registry=registry,
            allow_unverified_dev_chunks=False,
            offline_evaluation_mode=False,
        )

        # Unindexed candidate chunks must not be indexed in production mode
        assert bm25_prod.indexed_chunk_count == 0
        search_results = bm25_prod.search("Primary Health Centre Medical Officer staffing", top_k=5)
        assert len(search_results) == 0

    def test_offline_eval_mode_indexes_candidate_chunks(
        self, data_dir: Path, manifest_loader: ManifestLoader
    ) -> None:
        """In offline_evaluation_mode=True, verified candidate chunks are indexed without index promotion."""
        registry = manifest_loader.load_manifest()
        chunks_path = data_dir / "processed" / "iphs_2022_phc_uphc_chunks.jsonl"
        chunks = deserialize_chunks_from_jsonl(chunks_path)

        bm25_eval = BM25Retriever(
            chunks=chunks,
            document_registry=registry,
            allow_unverified_dev_chunks=False,
            offline_evaluation_mode=True,
        )

        assert bm25_eval.indexed_chunk_count == 508
        search_results = bm25_eval.search("Primary Health Centre population norms", top_k=5)
        assert len(search_results) > 0
        assert search_results[0].chunk.document_id == "iphs_2022_phc_uphc"
        # The returned chunk's is_indexed flag remains False
        assert search_results[0].chunk.is_indexed is False

    def test_retrieval_eval_phc_benchmark_execution(
        self, data_dir: Path, manifest_loader: ManifestLoader
    ) -> None:
        """The PHC retrieval evaluation benchmark runs cleanly and computes verified offline metrics."""
        dataset_path = data_dir / "evaluation" / "retrieval_eval_phc.json"
        assert dataset_path.is_file(), f"Evaluation dataset missing at {dataset_path}"

        dataset = RetrievalEvaluator.load_dataset(dataset_path)
        assert dataset.dataset_id == "iphs_2022_phc_retrieval_eval_v1"
        assert dataset.target_document_id == "iphs_2022_phc_uphc"
        assert len(dataset.questions) == 16

        answerable = [q for q in dataset.questions if q.is_answerable]
        unanswerable = [q for q in dataset.questions if not q.is_answerable]
        assert len(answerable) == 12
        assert len(unanswerable) == 4

        # Run evaluation via helper
        chunks_path = data_dir / "processed" / "iphs_2022_phc_uphc_chunks.jsonl"
        chunks = deserialize_chunks_from_jsonl(chunks_path)

        report = run_evaluation(
            chunks=chunks,
            dataset=dataset,
            top_k=5,
            manifest_path=data_dir / "document_manifest.json",
        )

        assert report.total_questions == 16
        assert report.answerable_questions == 12
        assert report.unanswerable_questions == 4
        assert report.top_k == 5
        # Improved metrics with table-aware chunking and query normalization
        assert report.hit_rate_at_k == 1.0
        assert report.mean_reciprocal_rank_at_k >= 0.85
        assert report.mean_page_recall_at_k >= 0.90
        assert len(report.unanswerable_retrieval_notes) == 4

    def test_three_previously_failing_queries_resolved(
        self, data_dir: Path, manifest_loader: ManifestLoader
    ) -> None:
        """Verify that the 3 previously failing Phase 7B queries now retrieve their expected pages."""
        registry = manifest_loader.load_manifest()
        chunks_path = data_dir / "processed" / "iphs_2022_phc_uphc_chunks.jsonl"
        chunks = deserialize_chunks_from_jsonl(chunks_path)

        bm25 = BM25Retriever(
            chunks=chunks,
            document_registry=registry,
            allow_unverified_dev_chunks=False,
            offline_evaluation_mode=True,
        )

        # 1. Staff nurses at 24x7 PHC (expected: page 94)
        q4_res = bm25.search(
            "How many staff nurses are required for a 24x7 Primary Health Centre under IPHS 2022?",
            top_k=5,
        )
        q4_pages = [r.chunk.page_number for r in q4_res]
        assert 94 in q4_pages, f"Expected page 94 in top 5, got {q4_pages}"

        # 2. Pharmacist staffing at PHC (expected: page 94)
        q5_res = bm25.search(
            "What are the staffing norms for a Pharmacist at a Primary Health Centre?",
            top_k=5,
        )
        q5_pages = [r.chunk.page_number for r in q5_res]
        assert 94 in q5_pages, f"Expected page 94 in top 5, got {q5_pages}"

        # 3. Medical Officer OPD benchmark at PHC (expected: page 51)
        q10_res = bm25.search(
            "What is the minimum performance benchmark for outpatient OPD attendance for a Medical Officer at a PHC?",
            top_k=5,
        )
        q10_pages = [r.chunk.page_number for r in q10_res]
        assert 51 in q10_pages, f"Expected page 51 in top 5, got {q10_pages}"
        assert q10_res[0].chunk.page_number == 51  # Rank 1 hit

    def test_unanswerable_queries_tracked_diagnostically_without_metrics_contamination(
        self, data_dir: Path, manifest_loader: ManifestLoader
    ) -> None:
        """Unanswerable queries must produce hit_at_k=False and zero MRR while recording diagnostic notes."""
        dataset_path = data_dir / "evaluation" / "retrieval_eval_phc.json"
        dataset = RetrievalEvaluator.load_dataset(dataset_path)
        chunks_path = data_dir / "processed" / "iphs_2022_phc_uphc_chunks.jsonl"
        chunks = deserialize_chunks_from_jsonl(chunks_path)

        report = run_evaluation(
            chunks=chunks,
            dataset=dataset,
            top_k=5,
            manifest_path=data_dir / "document_manifest.json",
        )

        unanswerable_results = [r for r in report.results if not r.is_answerable]
        assert len(unanswerable_results) == 4
        for r in unanswerable_results:
            assert r.hit_at_k is False
            assert r.reciprocal_rank == 0.0
            assert r.page_recall_at_k == 0.0
            assert r.expected_pages == []
            assert r.retrieved_expected_pages == []

        assert len(report.unanswerable_retrieval_notes) == 4
        for note in report.unanswerable_retrieval_notes:
            assert "question_id" in note
            assert "observation" in note

    def test_table_header_context_preservation_on_candidate_chunks(self, data_dir: Path) -> None:
        """Table continuation chunks retain table title and column header context."""
        chunks_path = data_dir / "processed" / "iphs_2022_phc_uphc_chunks.jsonl"
        chunks = deserialize_chunks_from_jsonl(chunks_path)

        # Check page 94 continuation chunks
        p94_chunks = [c for c in chunks if c.page_number == 94]
        assert len(p94_chunks) == 3
        # Chunk 2 (index 2) contains Staff Nurses and Pharmacist with table context
        p94_c2 = p94_chunks[2]
        assert "Table Context" in p94_c2.text
        assert "Roles & Responsibilities of staff at PHC/UPHC" in p94_c2.text
        assert "Staff Nurses" in p94_c2.text
        assert "Pharmacist" in p94_c2.text
        assert p94_c2.is_indexed is False

        # Check page 51 continuation chunks
        p51_chunks = [c for c in chunks if c.page_number == 51]
        assert len(p51_chunks) == 5
        # Chunk 1 (index 1) contains Medical Officer with table context
        p51_c1 = p51_chunks[1]
        assert "Table Context" in p51_c1.text
        assert "Minimum Performance Standards for human resource for health" in p51_c1.text
        assert "Medical Officer" in p51_c1.text
        assert p51_c1.is_indexed is False

    def test_existing_volume_iv_chunks_file_unmodified(self, data_dir: Path) -> None:
        """Existing Volume-IV chunks file is not deleted or overwritten by candidate ingestion."""
        v4_chunks_path = data_dir / "processed" / "iphs_2022_shc_hwc_uhwc_chunks.jsonl"
        assert v4_chunks_path.is_file()

        v4_chunks = deserialize_chunks_from_jsonl(v4_chunks_path)
        assert len(v4_chunks) == 497
        for c in v4_chunks:
            assert c.document_id == "iphs_2022_shc_hwc_uhwc"
            assert c.is_indexed is False
