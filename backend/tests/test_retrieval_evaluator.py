"""Tests for ArogyaSaathi Retrieval Evaluation Harness.

Validates schema contracts, metric calculations (HitRate@k, MRR@k, PageRecall@k),
multi-page ground-truth resolution, trust invariants, unanswerable query isolation,
deterministic report serialization, and offline evaluation mode.
"""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.embedding_model import FakeEmbeddingModel
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.retrieval_evaluator import (
    RetrievalEvaluator,
    run_evaluation,
)
from app.retrieval.retrieval_evaluator import (
    main as evaluator_main,
)
from app.retrieval.semantic_retriever import SemanticRetriever
from app.schemas.documents import (
    DocumentChunk,
    DocumentMetadata,
    DocumentRegistry,
    FacilityTier,
)
from app.schemas.evaluation import (
    EvalDataset,
    EvalQuestion,
    RetrievalEvaluationReport,
)

# ==============================================================================
# Fixtures
# ==============================================================================


@pytest.fixture
def mock_registry() -> DocumentRegistry:
    """Document registry containing a verified candidate document (is_indexed=False)."""
    doc = DocumentMetadata(
        document_id="doc_candidate",
        title="Official Health Guidelines Volume-I",
        authoritative_source_url="https://health.gov.in/guidelines_vol1.pdf",
        publication_year=2022,
        facility_tier_scope=[FacilityTier.SHC_HWC, FacilityTier.UHWC],
        is_verified=True,
        verification_basis="Ministry of Health and Family Welfare, Government of India",
        is_indexed=False,  # Candidate document not yet in production search store
        is_synthetic_demo=False,
    )
    return DocumentRegistry(documents=[doc])


@pytest.fixture
def candidate_chunks() -> list[DocumentChunk]:
    """Collection of verified candidate chunks matching mock_registry."""
    return [
        DocumentChunk(
            chunk_id="doc_candidate_p10_c0_aaaa",
            document_id="doc_candidate",
            document_title="Official Health Guidelines Volume-I",
            source_url="https://health.gov.in/guidelines_vol1.pdf",
            page_number=10,
            chunk_index=0,
            text="Comprehensive Primary Health Care packages include maternal care, child care, and immunization.",
            character_count=len(
                "Comprehensive Primary Health Care packages include maternal care, child care, and immunization."
            ),
            is_official_document=True,
            is_verified=True,
            is_indexed=False,
        ),
        DocumentChunk(
            chunk_id="doc_candidate_p20_c0_bbbb",
            document_id="doc_candidate",
            document_title="Official Health Guidelines Volume-I",
            source_url="https://health.gov.in/guidelines_vol1.pdf",
            page_number=20,
            chunk_index=0,
            text="Antenatal care guidelines mandate early registration, MCP card distribution, and 4 ANC checkups.",
            character_count=len(
                "Antenatal care guidelines mandate early registration, MCP card distribution, and 4 ANC checkups."
            ),
            is_official_document=True,
            is_verified=True,
            is_indexed=False,
        ),
        DocumentChunk(
            chunk_id="doc_candidate_p30_c0_cccc",
            document_id="doc_candidate",
            document_title="Official Health Guidelines Volume-I",
            source_url="https://health.gov.in/guidelines_vol1.pdf",
            page_number=30,
            chunk_index=0,
            text="Storage of medicines must follow first expiry first out FEFO principles and cold chain protocols.",
            character_count=len(
                "Storage of medicines must follow first expiry first out FEFO principles and cold chain protocols."
            ),
            is_official_document=True,
            is_verified=True,
            is_indexed=False,
        ),
        DocumentChunk(
            chunk_id="doc_candidate_p40_c0_dddd",
            document_id="doc_candidate",
            document_title="Official Health Guidelines Volume-I",
            source_url="https://health.gov.in/guidelines_vol1.pdf",
            page_number=40,
            chunk_index=0,
            text="Building ventilation and lighting standards for primary care outpatient consulting rooms.",
            character_count=len(
                "Building ventilation and lighting standards for primary care outpatient consulting rooms."
            ),
            is_official_document=True,
            is_verified=True,
            is_indexed=False,
        ),
    ]


@pytest.fixture
def synthetic_eval_dataset() -> EvalDataset:
    """Small synthetic dataset for deterministic unit testing."""
    return EvalDataset(
        dataset_id="test_dataset_v1",
        description="Synthetic evaluation dataset for testing metrics.",
        target_document_id="doc_candidate",
        questions=[
            EvalQuestion(
                question_id="q1_cphc",
                question="What services are in comprehensive primary health care packages?",
                is_answerable=True,
                expected_pages=[10],
                evidence_explanation="Page 10 describes comprehensive primary health care packages.",
                facility_scope=[FacilityTier.SHC_HWC],
                domain="services",
            ),
            EvalQuestion(
                question_id="q2_anc",
                question="What antenatal care checkups are required during pregnancy?",
                is_answerable=True,
                expected_pages=[20],
                evidence_explanation="Page 20 describes antenatal care guidelines and checkups.",
                facility_scope=[FacilityTier.SHC_HWC, FacilityTier.UHWC],
                domain="maternal_care",
            ),
            EvalQuestion(
                question_id="q3_multipage",
                question="What are maternal health and medicine storage standards?",
                is_answerable=True,
                expected_pages=[20, 30],
                evidence_explanation="Maternal care is on page 20; medicine storage is on page 30.",
                facility_scope=[FacilityTier.SHC_HWC],
                domain="services",
            ),
            EvalQuestion(
                question_id="q4_unanswerable",
                question="What are the mechanical ventilator protocols for tertiary ICU beds?",
                is_answerable=False,
                expected_pages=[],
                evidence_explanation="Unanswerable: Tertiary ICU protocols are outside primary care scope.",
                facility_scope=[],
                domain="unanswerable",
            ),
        ],
    )


# ==============================================================================
# 1. Schema Validation Tests
# ==============================================================================


class TestEvalDatasetSchemas:
    """Tests for EvalQuestion and EvalDataset validation rules."""

    def test_valid_eval_question(self) -> None:
        """Valid answerable and unanswerable questions instantiate cleanly."""
        q_ans = EvalQuestion(
            question_id="q_ans",
            question="What vaccines are required?",
            is_answerable=True,
            expected_pages=[10, 12],
            evidence_explanation="Page 10 and 12 describe vaccination.",
            domain="immunization",
        )
        assert q_ans.is_answerable is True
        assert q_ans.expected_pages == [10, 12]

        q_unans = EvalQuestion(
            question_id="q_unans",
            question="What is open heart surgery protocol?",
            is_answerable=False,
            expected_pages=[],
            evidence_explanation="Document does not cover tertiary open heart surgery.",
            domain="unanswerable",
        )
        assert q_unans.is_answerable is False
        assert q_unans.expected_pages == []

    def test_answerable_question_empty_pages_rejected(self) -> None:
        """An answerable question with empty expected_pages raises ValueError."""
        with pytest.raises(ValueError, match="marked answerable but expected_pages is empty"):
            EvalQuestion(
                question_id="q_bad",
                question="Valid question text",
                is_answerable=True,
                expected_pages=[],
                evidence_explanation="Some explanation",
                domain="services",
            )

    def test_unanswerable_question_non_empty_pages_rejected(self) -> None:
        """An unanswerable question with expected_pages raises ValueError."""
        with pytest.raises(ValueError, match="marked unanswerable but expected_pages is not empty"):
            EvalQuestion(
                question_id="q_bad",
                question="Valid question text",
                is_answerable=False,
                expected_pages=[5],
                evidence_explanation="Some explanation",
                domain="unanswerable",
            )

    def test_invalid_page_numbers_rejected(self) -> None:
        """Non-positive or non-integer page numbers are strictly rejected."""
        with pytest.raises(ValueError, match="positive integers"):
            EvalQuestion(
                question_id="q_bad",
                question="Valid question text",
                is_answerable=True,
                expected_pages=[0],
                evidence_explanation="Explanation",
                domain="services",
            )

        with pytest.raises(ValueError, match="positive integers"):
            EvalQuestion(
                question_id="q_bad",
                question="Valid question text",
                is_answerable=True,
                expected_pages=[-5],
                evidence_explanation="Explanation",
                domain="services",
            )

    def test_duplicate_question_ids_rejected_in_dataset(self) -> None:
        """EvalDataset rejects duplicate question_id values."""
        q1 = EvalQuestion(
            question_id="dup_id",
            question="Query 1",
            is_answerable=True,
            expected_pages=[1],
            evidence_explanation="Exp 1",
            domain="services",
        )
        q2 = EvalQuestion(
            question_id="dup_id",
            question="Query 2",
            is_answerable=False,
            expected_pages=[],
            evidence_explanation="Exp 2",
            domain="unanswerable",
        )
        with pytest.raises(ValueError, match="Duplicate question_id 'dup_id'"):
            EvalDataset(
                dataset_id="test_dup",
                description="Test",
                target_document_id="doc_test",
                questions=[q1, q2],
            )

    def test_dataset_properties(self, synthetic_eval_dataset: EvalDataset) -> None:
        """Dataset computes accurate counts for answerable and unanswerable questions."""
        assert synthetic_eval_dataset.total_count == 4
        assert synthetic_eval_dataset.answerable_count == 3
        assert synthetic_eval_dataset.unanswerable_count == 1

    def test_load_dataset_missing_file_raises_error(self, tmp_path: Path) -> None:
        """RetrievalEvaluator.load_dataset raises FileNotFoundError on missing file."""
        non_existent = tmp_path / "missing_dataset.json"
        with pytest.raises(FileNotFoundError, match="Evaluation dataset file not found"):
            RetrievalEvaluator.load_dataset(non_existent)

    def test_load_dataset_malformed_json_raises_error(self, tmp_path: Path) -> None:
        """RetrievalEvaluator.load_dataset raises ValueError on invalid JSON."""
        bad_json = tmp_path / "bad.json"
        bad_json.write_text("{not valid json", encoding="utf-8")
        with pytest.raises(ValueError, match="Malformed JSON"):
            RetrievalEvaluator.load_dataset(bad_json)

    def test_load_dataset_schema_mismatch_raises_error(self, tmp_path: Path) -> None:
        """RetrievalEvaluator.load_dataset raises ValueError on schema violation."""
        invalid_schema = tmp_path / "invalid_schema.json"
        invalid_schema.write_text(json.dumps({"dataset_id": "test"}), encoding="utf-8")
        with pytest.raises(ValueError, match="schema validation failed"):
            RetrievalEvaluator.load_dataset(invalid_schema)


# ==============================================================================
# 2. Metric Calculations & Evaluation Logic
# ==============================================================================


class TestRetrievalMetricsCalculation:
    """Tests evaluating HitRate@k, MRR@k, and PageRecall@k calculations."""

    def test_single_hit_at_rank_1(
        self,
        candidate_chunks: list[DocumentChunk],
        mock_registry: DocumentRegistry,
    ) -> None:
        """A relevant page returned at Rank 1 achieves perfect 1.0 metrics."""
        bm25 = BM25Retriever(
            chunks=candidate_chunks,
            document_registry=mock_registry,
            offline_evaluation_mode=True,
        )
        evaluator = RetrievalEvaluator(retriever=bm25, top_k=5)

        q = EvalQuestion(
            question_id="q_anc",
            question="antenatal care checkups pregnancy",
            is_answerable=True,
            expected_pages=[20],
            evidence_explanation="Page 20",
            domain="maternal_care",
        )
        res = evaluator.evaluate_question(q)
        assert res.hit_at_k is True
        assert res.reciprocal_rank == 1.0
        assert res.page_recall_at_k == 1.0
        assert res.retrieved_expected_pages == [20]

    def test_multi_page_partial_recall(
        self,
        candidate_chunks: list[DocumentChunk],
        mock_registry: DocumentRegistry,
    ) -> None:
        """When multiple pages are expected and only a subset is retrieved, recall is fractional."""
        bm25 = BM25Retriever(
            chunks=candidate_chunks,
            document_registry=mock_registry,
            offline_evaluation_mode=True,
        )
        evaluator = RetrievalEvaluator(retriever=bm25, top_k=5)

        # Query targets both maternal care (p20) and non-existent page 99
        q = EvalQuestion(
            question_id="q_partial",
            question="antenatal care checkups",
            is_answerable=True,
            expected_pages=[20, 99],
            evidence_explanation="Pages 20 and 99",
            domain="maternal_care",
        )
        res = evaluator.evaluate_question(q)
        assert res.hit_at_k is True
        assert res.reciprocal_rank == 1.0  # First hit is rank 1
        assert res.retrieved_expected_pages == [20]
        assert res.page_recall_at_k == 0.5  # 1 out of 2 expected pages retrieved

    def test_complete_miss_metrics(
        self,
        candidate_chunks: list[DocumentChunk],
        mock_registry: DocumentRegistry,
    ) -> None:
        """A complete miss produces 0.0 for hit, MRR, and recall."""
        bm25 = BM25Retriever(
            chunks=candidate_chunks,
            document_registry=mock_registry,
            offline_evaluation_mode=True,
        )
        evaluator = RetrievalEvaluator(retriever=bm25, top_k=5)

        # Expected page 99 is not in the corpus
        q = EvalQuestion(
            question_id="q_miss",
            question="antenatal care checkups",
            is_answerable=True,
            expected_pages=[99],
            evidence_explanation="Page 99",
            domain="maternal_care",
        )
        res = evaluator.evaluate_question(q)
        assert res.hit_at_k is False
        assert res.reciprocal_rank == 0.0
        assert res.page_recall_at_k == 0.0
        assert res.retrieved_expected_pages == []

    def test_unanswerable_question_isolation(
        self,
        candidate_chunks: list[DocumentChunk],
        mock_registry: DocumentRegistry,
    ) -> None:
        """Unanswerable questions return 0.0 for recall/MRR and don't count as hits."""
        bm25 = BM25Retriever(
            chunks=candidate_chunks,
            document_registry=mock_registry,
            offline_evaluation_mode=True,
        )
        evaluator = RetrievalEvaluator(retriever=bm25, top_k=5)

        q_unans = EvalQuestion(
            question_id="q_unans",
            question="tertiary ICU mechanical ventilator protocols",
            is_answerable=False,
            expected_pages=[],
            evidence_explanation="Not covered",
            domain="unanswerable",
        )
        res = evaluator.evaluate_question(q_unans)
        assert res.is_answerable is False
        assert res.hit_at_k is False
        assert res.reciprocal_rank == 0.0
        assert res.page_recall_at_k == 0.0
        assert res.retrieved_expected_pages == []
        # Chunks may be retrieved due to lexical overlap (e.g. "ventilation"), but hit_at_k remains False
        assert isinstance(res.retrieved_chunks, list)

    def test_evaluate_dataset_aggregation(
        self,
        candidate_chunks: list[DocumentChunk],
        mock_registry: DocumentRegistry,
        synthetic_eval_dataset: EvalDataset,
    ) -> None:
        """Full dataset evaluation aggregates metrics and tracks unanswerable results."""
        bm25 = BM25Retriever(
            chunks=candidate_chunks,
            document_registry=mock_registry,
            offline_evaluation_mode=True,
        )
        evaluator = RetrievalEvaluator(retriever=bm25, top_k=5)
        report = evaluator.evaluate_dataset(synthetic_eval_dataset)

        assert report.dataset_id == "test_dataset_v1"
        assert report.retriever_name == "BM25Retriever"
        assert report.evaluation_mode == "offline_candidate_evaluation"
        assert report.total_questions == 4
        assert report.answerable_questions == 3
        assert report.unanswerable_questions == 1
        assert 0.0 <= report.hit_rate_at_k <= 1.0
        assert 0.0 <= report.mean_reciprocal_rank_at_k <= 1.0
        assert 0.0 <= report.mean_page_recall_at_k <= 1.0
        assert len(report.results) == 4
        assert len(report.unanswerable_retrieval_notes) == 1

    def test_all_unanswerable_questions_edge_case(
        self,
        candidate_chunks: list[DocumentChunk],
        mock_registry: DocumentRegistry,
    ) -> None:
        """Dataset with only unanswerable questions avoids division by zero."""
        dataset = EvalDataset(
            dataset_id="all_unans",
            description="Only unanswerable questions",
            target_document_id="doc_candidate",
            questions=[
                EvalQuestion(
                    question_id="u1",
                    question="Question 1",
                    is_answerable=False,
                    expected_pages=[],
                    evidence_explanation="Unanswerable",
                    domain="unanswerable",
                )
            ],
        )
        bm25 = BM25Retriever(
            chunks=candidate_chunks,
            document_registry=mock_registry,
            offline_evaluation_mode=True,
        )
        evaluator = RetrievalEvaluator(retriever=bm25, top_k=5)
        report = evaluator.evaluate_dataset(dataset)

        assert report.answerable_questions == 0
        assert report.hit_rate_at_k == 0.0
        assert report.mean_reciprocal_rank_at_k == 0.0
        assert report.mean_page_recall_at_k == 0.0


# ==============================================================================
# 3. Trust, Governance, and Validation Tests
# ==============================================================================


class TestEvaluatorTrustAndGovernance:
    """Validates that evaluation strictly upholds production trust requirements."""

    def test_evaluator_rejects_allow_unverified_dev_chunks(
        self,
        candidate_chunks: list[DocumentChunk],
    ) -> None:
        """RetrievalEvaluator strictly raises ValueError if allow_unverified_dev_chunks is True."""
        bm25_dev = BM25Retriever(
            chunks=candidate_chunks,
            allow_unverified_dev_chunks=True,
        )
        with pytest.raises(ValueError, match="allow_unverified_dev_chunks=True is prohibited"):
            RetrievalEvaluator(retriever=bm25_dev)

    def test_evaluator_rejects_empty_retriever(
        self,
        mock_registry: DocumentRegistry,
    ) -> None:
        """RetrievalEvaluator raises ValueError if retriever has 0 indexed chunks."""
        bm25_empty = BM25Retriever(
            chunks=[],
            document_registry=mock_registry,
            offline_evaluation_mode=True,
        )
        with pytest.raises(ValueError, match="Retriever has 0 indexed chunks"):
            RetrievalEvaluator(retriever=bm25_empty)

    def test_evaluator_rejects_invalid_retriever_type(self) -> None:
        """RetrievalEvaluator raises TypeError on invalid retriever object."""
        with pytest.raises(TypeError, match="retriever must be BM25Retriever or HybridRetriever"):
            RetrievalEvaluator(retriever="not_a_retriever")  # type: ignore[arg-type]

    def test_evaluator_rejects_invalid_top_k(
        self,
        candidate_chunks: list[DocumentChunk],
        mock_registry: DocumentRegistry,
    ) -> None:
        """RetrievalEvaluator rejects invalid top-k parameter values."""
        bm25 = BM25Retriever(
            chunks=candidate_chunks,
            document_registry=mock_registry,
            offline_evaluation_mode=True,
        )
        with pytest.raises(ValueError, match="positive integer"):
            RetrievalEvaluator(retriever=bm25, top_k=0)

        with pytest.raises(ValueError, match="positive integer"):
            RetrievalEvaluator(retriever=bm25, top_k=-5)

        with pytest.raises(ValueError, match="positive integer"):
            RetrievalEvaluator(retriever=bm25, top_k=True)

    def test_evaluate_dataset_rejects_empty_questions(
        self,
        candidate_chunks: list[DocumentChunk],
        mock_registry: DocumentRegistry,
    ) -> None:
        """Evaluating a dataset with empty questions list raises ValueError."""
        bm25 = BM25Retriever(
            chunks=candidate_chunks,
            document_registry=mock_registry,
            offline_evaluation_mode=True,
        )
        evaluator = RetrievalEvaluator(retriever=bm25, top_k=5)

        # Create dataset with empty list via model_construct to bypass pydantic validation
        empty_ds = EvalDataset.model_construct(
            dataset_id="empty",
            description="Empty",
            target_document_id="doc_candidate",
            questions=[],
        )
        with pytest.raises(ValueError, match="contains no questions"):
            evaluator.evaluate_dataset(empty_ds)

    def test_evaluator_properties_and_parameter_validation(
        self,
        candidate_chunks: list[DocumentChunk],
        mock_registry: DocumentRegistry,
        synthetic_eval_dataset: EvalDataset,
    ) -> None:
        """Evaluator exposes properties and validates parameters on evaluate_question and evaluate_dataset."""
        bm25 = BM25Retriever(
            chunks=candidate_chunks,
            document_registry=mock_registry,
            offline_evaluation_mode=True,
        )
        evaluator = RetrievalEvaluator(retriever=bm25, top_k=3)
        assert evaluator.retriever is bm25
        assert evaluator.top_k == 3

        q = synthetic_eval_dataset.questions[0]
        # evaluate_question type validation
        with pytest.raises(TypeError, match="question must be an EvalQuestion"):
            evaluator.evaluate_question("not_a_question")  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="positive integer"):
            evaluator.evaluate_question(q, top_k=-1)

        # evaluate_dataset validation
        with pytest.raises(TypeError, match="dataset must be an EvalDataset"):
            evaluator.evaluate_dataset("not_a_dataset")  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="positive integer"):
            evaluator.evaluate_dataset(synthetic_eval_dataset, top_k=0)


# ==============================================================================
# 4. Offline Evaluation Mode Trust Verification
# ==============================================================================


class TestOfflineEvaluationTrustMode:
    """Verifies that offline_evaluation_mode strictly enforces provenance and verification."""

    def test_offline_eval_mode_rejects_synthetic_chunk(
        self,
        mock_registry: DocumentRegistry,
    ) -> None:
        """Offline evaluation mode strictly excludes synthetic chunks."""
        synthetic_chunk = DocumentChunk(
            chunk_id="synth_chunk",
            document_id="doc_candidate",
            document_title="Official Health Guidelines Volume-I",
            source_url="https://health.gov.in/guidelines_vol1.pdf",
            page_number=1,
            chunk_index=0,
            text="Synthetic sample text",
            is_official_document=False,  # Synthetic
            is_verified=False,
            is_indexed=False,
        )
        retriever = BM25Retriever(
            chunks=[synthetic_chunk],
            document_registry=mock_registry,
            offline_evaluation_mode=True,
        )
        assert retriever.indexed_chunk_count == 0

    def test_offline_eval_mode_rejects_unverified_chunk(
        self,
        mock_registry: DocumentRegistry,
    ) -> None:
        """Offline evaluation mode strictly excludes unverified chunks."""
        unverified_chunk = DocumentChunk(
            chunk_id="unverified_chunk",
            document_id="doc_candidate",
            document_title="Official Health Guidelines Volume-I",
            source_url="https://health.gov.in/guidelines_vol1.pdf",
            page_number=1,
            chunk_index=0,
            text="Unverified text",
            is_official_document=True,
            is_verified=False,  # Not verified
            is_indexed=False,
        )
        retriever = BM25Retriever(
            chunks=[unverified_chunk],
            document_registry=mock_registry,
            offline_evaluation_mode=True,
        )
        assert retriever.indexed_chunk_count == 0

    def test_offline_eval_mode_rejects_unregistered_document(
        self,
        mock_registry: DocumentRegistry,
    ) -> None:
        """Offline evaluation mode strictly excludes chunks from unregistered documents."""
        unregistered_chunk = DocumentChunk(
            chunk_id="unregistered_chunk",
            document_id="unregistered_doc_id",
            document_title="Unregistered Doc",
            source_url="https://example.com/unregistered.pdf",
            page_number=1,
            chunk_index=0,
            text="Unregistered document text",
            is_official_document=True,
            is_verified=True,
            is_indexed=False,
        )
        retriever = BM25Retriever(
            chunks=[unregistered_chunk],
            document_registry=mock_registry,
            offline_evaluation_mode=True,
        )
        assert retriever.indexed_chunk_count == 0

    def test_offline_eval_mode_rejects_title_or_url_mismatch(
        self,
        mock_registry: DocumentRegistry,
    ) -> None:
        """Offline evaluation mode excludes chunks with tampered title or source URL."""
        tampered_title = DocumentChunk(
            chunk_id="tampered_title_chunk",
            document_id="doc_candidate",
            document_title="Fabricated Title",  # Mismatch
            source_url="https://health.gov.in/guidelines_vol1.pdf",
            page_number=1,
            chunk_index=0,
            text="Tampered title text",
            is_official_document=True,
            is_verified=True,
            is_indexed=False,
        )
        retriever = BM25Retriever(
            chunks=[tampered_title],
            document_registry=mock_registry,
            offline_evaluation_mode=True,
        )
        assert retriever.indexed_chunk_count == 0

        tampered_url = DocumentChunk(
            chunk_id="tampered_url_chunk",
            document_id="doc_candidate",
            document_title="Official Health Guidelines Volume-I",
            source_url="https://evil.com/fake.pdf",  # Mismatch
            page_number=1,
            chunk_index=0,
            text="Tampered url text",
            is_official_document=True,
            is_verified=True,
            is_indexed=False,
        )
        retriever = BM25Retriever(
            chunks=[tampered_url],
            document_registry=mock_registry,
            offline_evaluation_mode=True,
        )
        assert retriever.indexed_chunk_count == 0

    def test_conflicting_mode_flags_raise_value_error(
        self,
        mock_registry: DocumentRegistry,
    ) -> None:
        """Enabling both allow_unverified_dev_chunks and offline_evaluation_mode raises ValueError."""
        with pytest.raises(ValueError, match="Cannot enable both"):
            BM25Retriever(
                document_registry=mock_registry,
                allow_unverified_dev_chunks=True,
                offline_evaluation_mode=True,
            )

        with pytest.raises(ValueError, match="Cannot enable both"):
            SemanticRetriever(
                embedding_model=FakeEmbeddingModel(),
                document_registry=mock_registry,
                allow_unverified_dev_chunks=True,
                offline_evaluation_mode=True,
            )

    def test_offline_eval_mode_rejects_indexing_flag_mismatch(
        self,
        mock_registry: DocumentRegistry,
    ) -> None:
        """Offline evaluation mode excludes chunks whose is_indexed does not match document is_indexed."""
        # doc_candidate has is_indexed=False, but chunk has is_indexed=True
        mismatched_chunk = DocumentChunk(
            chunk_id="mismatched_index_chunk",
            document_id="doc_candidate",
            document_title="Official Health Guidelines Volume-I",
            source_url="https://health.gov.in/guidelines_vol1.pdf",
            page_number=1,
            chunk_index=0,
            text="Mismatched indexing status",
            is_official_document=True,
            is_verified=True,
            is_indexed=True,  # Mismatch with doc.is_indexed (False)
        )
        bm25 = BM25Retriever(
            chunks=[mismatched_chunk],
            document_registry=mock_registry,
            offline_evaluation_mode=True,
        )
        assert bm25.indexed_chunk_count == 0

        semantic = SemanticRetriever(
            chunks=[mismatched_chunk],
            embedding_model=FakeEmbeddingModel(dimension=32),
            document_registry=mock_registry,
            offline_evaluation_mode=True,
        )
        assert semantic.indexed_chunk_count == 0

    def test_offline_eval_mode_type_and_conflict_validation(
        self,
        mock_registry: DocumentRegistry,
        candidate_chunks: list[DocumentChunk],
    ) -> None:
        """offline_evaluation_mode enforces bool types and mutual exclusivity with allow_unverified_dev_chunks."""
        with pytest.raises(TypeError, match="offline_evaluation_mode must be a bool"):
            BM25Retriever(
                document_registry=mock_registry,
                offline_evaluation_mode="invalid",  # type: ignore[arg-type]
            )

        with pytest.raises(TypeError, match="offline_evaluation_mode must be a boolean"):
            SemanticRetriever(
                embedding_model=FakeEmbeddingModel(dimension=32),
                document_registry=mock_registry,
                offline_evaluation_mode="invalid",  # type: ignore[arg-type]
            )

        bm25 = BM25Retriever(
            chunks=candidate_chunks,
            document_registry=mock_registry,
            offline_evaluation_mode=True,
        )
        sem = SemanticRetriever(
            chunks=candidate_chunks,
            embedding_model=FakeEmbeddingModel(dimension=32),
            document_registry=mock_registry,
            offline_evaluation_mode=True,
        )

        with pytest.raises(TypeError, match="offline_evaluation_mode must be a boolean or None"):
            HybridRetriever(
                bm25_retriever=bm25,
                semantic_retriever=sem,
                offline_evaluation_mode="invalid",  # type: ignore[arg-type]
            )

        with pytest.raises(ValueError, match="Cannot enable both"):
            HybridRetriever(
                bm25_retriever=bm25,
                semantic_retriever=sem,
                allow_unverified_dev_chunks=True,
                offline_evaluation_mode=True,
            )


# ==============================================================================
# 5. Hybrid Retriever Evaluation & Persistence
# ==============================================================================


class TestHybridRetrieverEvaluationAndReportPersistence:
    """Tests evaluating HybridRetriever and report saving/loading."""

    def test_hybrid_retriever_offline_evaluation(
        self,
        candidate_chunks: list[DocumentChunk],
        mock_registry: DocumentRegistry,
        synthetic_eval_dataset: EvalDataset,
    ) -> None:
        """HybridRetriever evaluates cleanly with FakeEmbeddingModel in offline mode."""
        bm25 = BM25Retriever(
            chunks=candidate_chunks,
            document_registry=mock_registry,
            offline_evaluation_mode=True,
        )
        fake_model = FakeEmbeddingModel(dimension=64)
        semantic = SemanticRetriever(
            embedding_model=fake_model,
            chunks=candidate_chunks,
            document_registry=mock_registry,
            offline_evaluation_mode=True,
        )
        hybrid = HybridRetriever(
            bm25_retriever=bm25,
            semantic_retriever=semantic,
            offline_evaluation_mode=True,
        )
        assert hybrid.offline_evaluation_mode is True

        evaluator = RetrievalEvaluator(retriever=hybrid, top_k=5)
        report = evaluator.evaluate_dataset(synthetic_eval_dataset)

        assert report.retriever_name == "HybridRetriever"
        assert report.total_questions == 4
        assert report.hit_rate_at_k > 0.0

    def test_save_report_creates_valid_json(
        self,
        candidate_chunks: list[DocumentChunk],
        mock_registry: DocumentRegistry,
        synthetic_eval_dataset: EvalDataset,
        tmp_path: Path,
    ) -> None:
        """RetrievalEvaluator.save_report serializes an atomic, valid JSON file."""
        bm25 = BM25Retriever(
            chunks=candidate_chunks,
            document_registry=mock_registry,
            offline_evaluation_mode=True,
        )
        evaluator = RetrievalEvaluator(retriever=bm25, top_k=5)
        report = evaluator.evaluate_dataset(synthetic_eval_dataset)

        out_file = tmp_path / "reports" / "eval_report.json"
        RetrievalEvaluator.save_report(report, out_file)

        assert out_file.is_file()
        data = json.loads(out_file.read_text(encoding="utf-8"))
        loaded_report = RetrievalEvaluationReport.model_validate(data)
        assert loaded_report.dataset_id == report.dataset_id
        assert loaded_report.hit_rate_at_k == report.hit_rate_at_k
        assert len(loaded_report.results) == len(report.results)

    def test_save_report_invalid_type_raises_type_error(self, tmp_path: Path) -> None:
        """save_report raises TypeError if report is not a RetrievalEvaluationReport."""
        with pytest.raises(TypeError, match="report must be a RetrievalEvaluationReport"):
            RetrievalEvaluator.save_report("invalid_report", tmp_path / "bad.json")  # type: ignore[arg-type]

    def test_save_report_atomic_cleanup_on_failure(
        self,
        candidate_chunks: list[DocumentChunk],
        mock_registry: DocumentRegistry,
        synthetic_eval_dataset: EvalDataset,
        tmp_path: Path,
    ) -> None:
        """save_report unlinks the temporary file if writing or replacing fails."""
        bm25 = BM25Retriever(
            chunks=candidate_chunks,
            document_registry=mock_registry,
            offline_evaluation_mode=True,
        )
        evaluator = RetrievalEvaluator(retriever=bm25, top_k=5)
        report = evaluator.evaluate_dataset(synthetic_eval_dataset)

        out_file = tmp_path / "reports" / "fail_report.json"
        with (
            patch("os.replace", side_effect=OSError("Disk write error")),
            pytest.raises(OSError, match="Disk write error"),
        ):
            RetrievalEvaluator.save_report(report, out_file)

        assert not out_file.exists()


# ==============================================================================
# 6. Evaluator CLI Tests
# ==============================================================================


class TestEvaluatorCLI:
    """Tests for evaluator CLI entrypoint."""

    def test_cli_missing_chunks_file_returns_error(self, tmp_path: Path) -> None:
        """CLI returns exit code 1 if chunks file does not exist."""
        with patch.object(
            sys,
            "argv",
            [
                "evaluator",
                "--chunks-path",
                str(tmp_path / "non_existent_chunks.jsonl"),
                "--dataset-path",
                str(tmp_path / "dataset.json"),
            ],
        ):
            code = evaluator_main()
            assert code == 1

    def test_cli_missing_dataset_file_returns_error(self, tmp_path: Path) -> None:
        """CLI returns exit code 1 if dataset file does not exist."""
        chunks_file = tmp_path / "chunks.jsonl"
        chunks_file.touch()

        with patch.object(
            sys,
            "argv",
            [
                "evaluator",
                "--chunks-path",
                str(chunks_file),
                "--dataset-path",
                str(tmp_path / "non_existent_dataset.json"),
            ],
        ):
            code = evaluator_main()
            assert code == 1

    def test_cli_successful_run(
        self,
        candidate_chunks: list[DocumentChunk],
        synthetic_eval_dataset: EvalDataset,
        mock_registry: DocumentRegistry,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """CLI successfully evaluates chunks, prints summary, and writes report."""
        from app.ingestion.ingestion_pipeline import serialize_chunks_to_jsonl

        chunks_file = tmp_path / "chunks.jsonl"
        serialize_chunks_to_jsonl(candidate_chunks, chunks_file)

        dataset_file = tmp_path / "dataset.json"
        dataset_file.write_text(synthetic_eval_dataset.model_dump_json(), encoding="utf-8")

        out_report = tmp_path / "out_report.json"

        with (
            patch.object(
                sys,
                "argv",
                [
                    "evaluator",
                    "--chunks-path",
                    str(chunks_file),
                    "--dataset-path",
                    str(dataset_file),
                    "--output-path",
                    str(out_report),
                    "--top-k",
                    "3",
                ],
            ),
            patch("app.retrieval.retrieval_evaluator.ManifestLoader") as mock_loader_cls,
        ):
            mock_loader_instance = mock_loader_cls.return_value
            mock_loader_instance.load_manifest.return_value = mock_registry
            exit_code = evaluator_main()

        assert exit_code == 0
        assert out_report.is_file()
        captured = capsys.readouterr()
        assert "Retrieval Evaluation Summary" in captured.out
        assert "HitRate@3" in captured.out

    def test_cli_evaluation_exception_handling(
        self,
        candidate_chunks: list[DocumentChunk],
        synthetic_eval_dataset: EvalDataset,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """CLI returns exit code 1 when run_evaluation raises an exception."""
        from app.ingestion.ingestion_pipeline import serialize_chunks_to_jsonl

        chunks_file = tmp_path / "chunks.jsonl"
        serialize_chunks_to_jsonl(candidate_chunks, chunks_file)

        dataset_file = tmp_path / "dataset.json"
        dataset_file.write_text(synthetic_eval_dataset.model_dump_json(), encoding="utf-8")

        with (
            patch.object(
                sys,
                "argv",
                [
                    "evaluator",
                    "--chunks-path",
                    str(chunks_file),
                    "--dataset-path",
                    str(dataset_file),
                ],
            ),
            patch(
                "app.retrieval.retrieval_evaluator.run_evaluation",
                side_effect=RuntimeError("Evaluator computation failed"),
            ),
        ):
            exit_code = evaluator_main()

        assert exit_code == 1
        captured = capsys.readouterr()
        assert "Evaluation failed: Evaluator computation failed" in captured.err


# ==============================================================================
# 7. Real Document Integration Test
# ==============================================================================


class TestRealDocumentEvaluationIntegration:
    """Integration test validating retrieval against the real IPHS 2022 dataset."""

    def test_real_bm25_retrieval_benchmark(self) -> None:
        """Evaluate BM25 against the real 497-chunk IPHS dataset and verified queries."""
        chunks_path = Path("data/processed/iphs_2022_shc_hwc_uhwc_chunks.jsonl")
        dataset_path = Path("data/evaluation/retrieval_eval_dataset.json")
        manifest_path = Path("data/document_manifest.json")

        if not (chunks_path.is_file() and dataset_path.is_file() and manifest_path.is_file()):
            pytest.skip("Real document artifacts not present in local test environment.")

        from app.ingestion.ingestion_pipeline import deserialize_chunks_from_jsonl

        chunks = deserialize_chunks_from_jsonl(chunks_path)
        dataset = RetrievalEvaluator.load_dataset(dataset_path)

        report = run_evaluation(
            chunks=chunks,
            dataset=dataset,
            top_k=5,
            manifest_path=manifest_path,
        )

        assert report.dataset_id == "iphs_2022_retrieval_eval_v1"
        assert report.total_questions == 20
        assert report.answerable_questions == 16
        assert report.unanswerable_questions == 4
        # High-precision retrieval expectations verified against real document
        assert report.hit_rate_at_k >= 0.90, f"HitRate@5 too low: {report.hit_rate_at_k}"
        assert report.mean_reciprocal_rank_at_k >= 0.70, (
            f"MRR@5 too low: {report.mean_reciprocal_rank_at_k}"
        )
        assert report.mean_page_recall_at_k >= 0.80, (
            f"PageRecall@5 too low: {report.mean_page_recall_at_k}"
        )
        assert len(report.unanswerable_retrieval_notes) == 4
