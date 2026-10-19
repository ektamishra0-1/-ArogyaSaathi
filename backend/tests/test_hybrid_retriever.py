"""Unit and regression tests for Phase 3F Hybrid Retrieval (Reciprocal Rank Fusion).

Verifies:
1. RRF Mathematics: exact single score, combined score across different ranks,
   weight multipliers, and independence from raw BM25/cosine scores.
2. Ranking and Deduplication: deduplication across retrievers, correct source ranks,
   deterministic tie-breaking, top-k truncation, and empty result handling.
3. Input Validation: validation of k, component weights, top_k, candidate_top_k,
   invalid ranks, conflicting chunk IDs, and component-level duplicates.
4. Safety and Failures: trust policy preservation, transparent failure propagation,
   partial-results opt-in handling, result provenance immutability, and 100% offline safety.
"""

import math
import socket
from typing import Any

import pytest
from pydantic import ValidationError

from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.embedding_model import (
    EmbeddingInferenceError,
    FakeEmbeddingModel,
)
from app.retrieval.hybrid_retriever import (
    ConflictingChunkError,
    HybridRetrievalError,
    HybridRetriever,
    PartialRetrievalFailureError,
)
from app.retrieval.semantic_retriever import SemanticRetriever
from app.schemas.documents import DocumentChunk
from app.schemas.retrieval import (
    BM25SearchResult,
    HybridSearchResponse,
    HybridSearchResult,
    SemanticSearchResult,
)

# ==============================================================================
# Synthetic Test Fixtures
# ==============================================================================


@pytest.fixture
def sample_chunk_a() -> DocumentChunk:
    """Synthetic official, verified, indexed document chunk A."""
    return DocumentChunk(
        chunk_id="synthetic_doc1_p1_c0",
        document_id="synthetic_iphs_2022",
        document_title="SYNTHETIC IPHS Guidelines 2022",
        page_number=1,
        source_url="https://example.gov.in/synthetic_iphs.pdf",
        is_official_document=True,
        is_verified=True,
        is_indexed=True,
        text="Sub-Health Centre provides maternal, child health, and basic screening.",
        chunk_index=0,
    )


@pytest.fixture
def sample_chunk_b() -> DocumentChunk:
    """Synthetic official, verified, indexed document chunk B."""
    return DocumentChunk(
        chunk_id="synthetic_doc1_p2_c0",
        document_id="synthetic_iphs_2022",
        document_title="SYNTHETIC IPHS Guidelines 2022",
        page_number=2,
        source_url="https://example.gov.in/synthetic_iphs.pdf",
        is_official_document=True,
        is_verified=True,
        is_indexed=True,
        text="Primary Health Centre provides outpatient care, 24x7 emergency and delivery.",
        chunk_index=0,
    )


@pytest.fixture
def sample_chunk_c() -> DocumentChunk:
    """Synthetic official, verified, indexed document chunk C."""
    return DocumentChunk(
        chunk_id="synthetic_doc2_p1_c0",
        document_id="synthetic_uhwc_2022",
        document_title="SYNTHETIC UHWC Guidelines 2022",
        page_number=1,
        source_url="https://example.gov.in/synthetic_uhwc.pdf",
        is_official_document=True,
        is_verified=True,
        is_indexed=True,
        text="Urban Health and Wellness Centre delivers primary healthcare to vulnerable urban groups.",
        chunk_index=0,
    )


@pytest.fixture
def fake_embedding_model() -> FakeEmbeddingModel:
    """Deterministic offline fake embedding model for tests."""
    return FakeEmbeddingModel(dimension=16)


@pytest.fixture
def hybrid_retriever(
    sample_chunk_a: DocumentChunk,
    sample_chunk_b: DocumentChunk,
    sample_chunk_c: DocumentChunk,
    fake_embedding_model: FakeEmbeddingModel,
) -> HybridRetriever:
    """Configured HybridRetriever over sample synthetic chunks."""
    chunks = [sample_chunk_a, sample_chunk_b, sample_chunk_c]
    bm25 = BM25Retriever(chunks)
    semantic = SemanticRetriever(fake_embedding_model, chunks)
    return HybridRetriever(bm25, semantic, k=60, bm25_weight=1.0, semantic_weight=1.0)


# ==============================================================================
# A. RRF Mathematics Tests
# ==============================================================================


class TestRRFMathematics:
    """Tests verifying the Reciprocal Rank Fusion scoring formula."""

    def test_single_result_exact_score(
        self,
        hybrid_retriever: HybridRetriever,
        sample_chunk_a: DocumentChunk,
    ) -> None:
        """A chunk appearing only in BM25 at rank 1 receives exactly weight / (k + 1)."""
        # BM25 rank 1, score 12.5. k = 60, weight = 1.0.
        # Expected: 1.0 / (60 + 1) = 1/61
        bm25_res = [BM25SearchResult(chunk=sample_chunk_a, score=12.5, rank=1)]
        fused = hybrid_retriever.combine_results(bm25_results=bm25_res, semantic_results=[])

        assert len(fused) == 1
        assert isinstance(fused[0], HybridSearchResult)
        expected_score = 1.0 / 61.0
        assert math.isclose(fused[0].score, expected_score, rel_tol=1e-9)
        assert fused[0].bm25_rank == 1
        assert fused[0].semantic_rank is None
        assert fused[0].rank == 1

    def test_combined_score_two_lists_different_ranks(
        self,
        hybrid_retriever: HybridRetriever,
        sample_chunk_a: DocumentChunk,
    ) -> None:
        """A chunk appearing in both lists combines its reciprocal rank scores."""
        # BM25 rank 1, Semantic rank 3. k = 60, w_bm25 = 1.0, w_semantic = 1.0.
        # Expected: 1/(60 + 1) + 1/(60 + 3) = 1/61 + 1/63 = 124 / 3843
        bm25_res = [BM25SearchResult(chunk=sample_chunk_a, score=15.0, rank=1)]
        semantic_res = [SemanticSearchResult(chunk=sample_chunk_a, score=0.85, rank=3)]

        fused = hybrid_retriever.combine_results(
            bm25_results=bm25_res,
            semantic_results=semantic_res,
        )

        assert len(fused) == 1
        expected_score = (1.0 / 61.0) + (1.0 / 63.0)
        assert math.isclose(fused[0].score, expected_score, rel_tol=1e-9)
        assert fused[0].bm25_rank == 1
        assert fused[0].semantic_rank == 3
        assert fused[0].bm25_score == 15.0
        assert fused[0].semantic_score == 0.85

    def test_component_weights_applied_correctly(
        self,
        hybrid_retriever: HybridRetriever,
        sample_chunk_a: DocumentChunk,
    ) -> None:
        """Component weights scale their respective reciprocal rank contributions."""
        # BM25 rank 1 (weight 2.5), Semantic rank 2 (weight 0.5), k = 50.
        # Expected: 2.5 / (50 + 1) + 0.5 / (50 + 2) = 2.5 / 51 + 0.5 / 52
        bm25_res = [BM25SearchResult(chunk=sample_chunk_a, score=10.0, rank=1)]
        semantic_res = [SemanticSearchResult(chunk=sample_chunk_a, score=0.9, rank=2)]

        fused = hybrid_retriever.combine_results(
            bm25_results=bm25_res,
            semantic_results=semantic_res,
            k=50,
            bm25_weight=2.5,
            semantic_weight=0.5,
        )

        assert len(fused) == 1
        expected_score = (2.5 / 51.0) + (0.5 / 52.0)
        assert math.isclose(fused[0].score, expected_score, rel_tol=1e-9)

    def test_raw_scores_do_not_determine_fusion_formula(
        self,
        hybrid_retriever: HybridRetriever,
        sample_chunk_a: DocumentChunk,
        sample_chunk_b: DocumentChunk,
    ) -> None:
        """Raw BM25 and cosine similarity scores do NOT alter the rank-based RRF score."""
        # Chunk A: rank 1, but low raw score 0.01
        # Chunk B: rank 2, but massive raw score 9999.0
        # In RRF, rank 1 must strictly outscore rank 2 regardless of raw score
        bm25_res = [
            BM25SearchResult(chunk=sample_chunk_a, score=0.01, rank=1),
            BM25SearchResult(chunk=sample_chunk_b, score=9999.0, rank=2),
        ]

        fused = hybrid_retriever.combine_results(bm25_results=bm25_res, semantic_results=[])
        assert len(fused) == 2
        assert fused[0].chunk_id == sample_chunk_a.chunk_id
        assert fused[1].chunk_id == sample_chunk_b.chunk_id
        assert fused[0].score > fused[1].score


# ==============================================================================
# B. Ranking and Deduplication Tests
# ==============================================================================


class TestRankingAndDeduplication:
    """Tests verifying deduplication, tie-breaking, truncation, and empty result handling."""

    def test_deduplicate_same_chunk_preserves_score_and_source_ranks(
        self,
        hybrid_retriever: HybridRetriever,
        sample_chunk_a: DocumentChunk,
        sample_chunk_b: DocumentChunk,
    ) -> None:
        """Chunks present in both result lists are fused into a single entry with both ranks."""
        bm25_res = [
            BM25SearchResult(chunk=sample_chunk_a, score=10.0, rank=1),
            BM25SearchResult(chunk=sample_chunk_b, score=5.0, rank=2),
        ]
        semantic_res = [
            SemanticSearchResult(chunk=sample_chunk_b, score=0.95, rank=1),
            SemanticSearchResult(chunk=sample_chunk_a, score=0.70, rank=2),
        ]

        fused = hybrid_retriever.combine_results(
            bm25_results=bm25_res,
            semantic_results=semantic_res,
        )

        assert len(fused) == 2
        chunk_ids = [r.chunk_id for r in fused]
        assert chunk_ids.count(sample_chunk_a.chunk_id) == 1
        assert chunk_ids.count(sample_chunk_b.chunk_id) == 1

        for r in fused:
            assert r.bm25_rank is not None
            assert r.semantic_rank is not None

    def test_deterministic_ordering_for_tied_scores(
        self,
        hybrid_retriever: HybridRetriever,
        sample_chunk_a: DocumentChunk,
        sample_chunk_b: DocumentChunk,
    ) -> None:
        """Tied RRF scores are broken deterministically by document_id, page, chunk_index, chunk_id."""
        # Chunk A is rank 1 in BM25 only -> score = 1/61
        # Chunk B is rank 1 in Semantic only -> score = 1/61
        # Weights are equal (1.0), so their scores are tied at exactly 1/61.
        bm25_res = [BM25SearchResult(chunk=sample_chunk_a, score=10.0, rank=1)]
        semantic_res = [SemanticSearchResult(chunk=sample_chunk_b, score=0.9, rank=1)]

        fused_1 = hybrid_retriever.combine_results(
            bm25_results=bm25_res, semantic_results=semantic_res
        )
        fused_2 = hybrid_retriever.combine_results(
            bm25_results=bm25_res, semantic_results=semantic_res
        )

        assert len(fused_1) == 2
        assert fused_1[0].score == fused_1[1].score
        # Check that ordering is identical across repeated runs
        assert [r.chunk_id for r in fused_1] == [r.chunk_id for r in fused_2]
        # Chunk A (page 1) must break tie before Chunk B (page 2)
        assert fused_1[0].chunk_id == sample_chunk_a.chunk_id
        assert fused_1[1].chunk_id == sample_chunk_b.chunk_id

    def test_correct_top_k_truncation(
        self,
        hybrid_retriever: HybridRetriever,
        sample_chunk_a: DocumentChunk,
        sample_chunk_b: DocumentChunk,
        sample_chunk_c: DocumentChunk,
    ) -> None:
        """top_k restricts the output list to the specified number of top matches."""
        bm25_res = [
            BM25SearchResult(chunk=sample_chunk_a, score=10.0, rank=1),
            BM25SearchResult(chunk=sample_chunk_b, score=8.0, rank=2),
            BM25SearchResult(chunk=sample_chunk_c, score=6.0, rank=3),
        ]

        fused = hybrid_retriever.combine_results(
            bm25_results=bm25_res, semantic_results=[], top_k=2
        )
        assert len(fused) == 2
        assert fused[0].rank == 1
        assert fused[1].rank == 2
        assert fused[0].chunk_id == sample_chunk_a.chunk_id
        assert fused[1].chunk_id == sample_chunk_b.chunk_id

    def test_empty_bm25_results(
        self,
        hybrid_retriever: HybridRetriever,
        sample_chunk_a: DocumentChunk,
    ) -> None:
        """Empty BM25 results gracefully produces results from semantic search."""
        semantic_res = [SemanticSearchResult(chunk=sample_chunk_a, score=0.9, rank=1)]
        fused = hybrid_retriever.combine_results(bm25_results=[], semantic_results=semantic_res)

        assert len(fused) == 1
        assert fused[0].chunk_id == sample_chunk_a.chunk_id
        assert fused[0].bm25_rank is None
        assert fused[0].semantic_rank == 1
        assert fused[0].score == 1.0 / 61.0

    def test_empty_semantic_results(
        self,
        hybrid_retriever: HybridRetriever,
        sample_chunk_a: DocumentChunk,
    ) -> None:
        """Empty semantic results gracefully produces results from BM25 search."""
        bm25_res = [BM25SearchResult(chunk=sample_chunk_a, score=12.0, rank=1)]
        fused = hybrid_retriever.combine_results(bm25_results=bm25_res, semantic_results=[])

        assert len(fused) == 1
        assert fused[0].chunk_id == sample_chunk_a.chunk_id
        assert fused[0].bm25_rank == 1
        assert fused[0].semantic_rank is None
        assert fused[0].score == 1.0 / 61.0

    def test_both_lists_empty(self, hybrid_retriever: HybridRetriever) -> None:
        """When both component result lists are empty, an empty list is returned."""
        fused = hybrid_retriever.combine_results(bm25_results=[], semantic_results=[])
        assert fused == []

        fused_none = hybrid_retriever.combine_results(bm25_results=None, semantic_results=None)
        assert fused_none == []

    def test_end_to_end_search_integration(
        self,
        hybrid_retriever: HybridRetriever,
        sample_chunk_a: DocumentChunk,
    ) -> None:
        """End-to-end search executes underlying BM25 and Semantic retrievers and fuses results."""
        results = hybrid_retriever.search("maternal screening", top_k=3)
        assert len(results) > 0
        assert results[0].rank == 1
        assert results[0].score > 0.0
        assert results[0].chunk_id == sample_chunk_a.chunk_id


# ==============================================================================
# C. Input Validation Tests
# ==============================================================================


class TestInputValidation:
    """Tests verifying parameter validation, boundary conditions, and type checks."""

    def test_reject_k_less_equal_zero(
        self,
        sample_chunk_a: DocumentChunk,
        fake_embedding_model: FakeEmbeddingModel,
    ) -> None:
        """RRF constant k <= 0 raises ValueError."""
        bm25 = BM25Retriever([sample_chunk_a])
        sem = SemanticRetriever(fake_embedding_model, [sample_chunk_a])

        with pytest.raises(ValueError) as exc:
            HybridRetriever(bm25, sem, k=0)
        assert "k must be a positive integer" in str(exc.value)

        with pytest.raises(ValueError):
            HybridRetriever(bm25, sem, k=-10)

    def test_reject_non_integer_or_boolean_k(
        self,
        sample_chunk_a: DocumentChunk,
        fake_embedding_model: FakeEmbeddingModel,
    ) -> None:
        """Non-integer or boolean k raises TypeError."""
        bm25 = BM25Retriever([sample_chunk_a])
        sem = SemanticRetriever(fake_embedding_model, [sample_chunk_a])

        with pytest.raises(TypeError) as exc:
            HybridRetriever(bm25, sem, k=True)
        assert "k must be an integer" in str(exc.value)

        with pytest.raises(TypeError):
            HybridRetriever(bm25, sem, k=60.5)  # type: ignore[arg-type]

        with pytest.raises(TypeError):
            HybridRetriever(bm25, sem, k="60")  # type: ignore[arg-type]

    def test_reject_negative_or_non_finite_weights(
        self,
        sample_chunk_a: DocumentChunk,
        fake_embedding_model: FakeEmbeddingModel,
    ) -> None:
        """Negative, NaN, infinite, or non-numeric weights raise errors."""
        bm25 = BM25Retriever([sample_chunk_a])
        sem = SemanticRetriever(fake_embedding_model, [sample_chunk_a])

        with pytest.raises(ValueError) as exc:
            HybridRetriever(bm25, sem, bm25_weight=-0.5)
        assert "bm25_weight must be a finite, non-negative number" in str(exc.value)

        for bad_val in [float("nan"), float("inf"), float("-inf")]:
            with pytest.raises(ValueError):
                HybridRetriever(bm25, sem, semantic_weight=bad_val)

        with pytest.raises(TypeError):
            HybridRetriever(bm25, sem, bm25_weight=True)

        with pytest.raises(TypeError):
            HybridRetriever(bm25, sem, semantic_weight="heavy")  # type: ignore[arg-type]

    def test_reject_both_weights_zero(
        self,
        sample_chunk_a: DocumentChunk,
        fake_embedding_model: FakeEmbeddingModel,
    ) -> None:
        """Setting both component weights to zero raises ValueError."""
        bm25 = BM25Retriever([sample_chunk_a])
        sem = SemanticRetriever(fake_embedding_model, [sample_chunk_a])

        with pytest.raises(ValueError) as exc:
            HybridRetriever(bm25, sem, bm25_weight=0.0, semantic_weight=0.0)
        assert "At least one component weight must be positive" in str(exc.value)

        # Single weight zero is allowed (e.g. semantic-only or bm25-only)
        h_sem_only = HybridRetriever(bm25, sem, bm25_weight=0.0, semantic_weight=1.0)
        assert h_sem_only.bm25_weight == 0.0

        h_bm25_only = HybridRetriever(bm25, sem, bm25_weight=1.0, semantic_weight=0.0)
        assert h_bm25_only.semantic_weight == 0.0

    def test_reject_invalid_top_k(self, hybrid_retriever: HybridRetriever) -> None:
        """Invalid top_k values raise appropriate errors."""
        with pytest.raises(ValueError) as exc:
            hybrid_retriever.search("health", top_k=0)
        assert "top_k must be a positive integer" in str(exc.value)

        with pytest.raises(ValueError):
            hybrid_retriever.search("health", top_k=-5)

        with pytest.raises(TypeError):
            hybrid_retriever.search("health", top_k=True)

        with pytest.raises(TypeError):
            hybrid_retriever.search("health", top_k="five")  # type: ignore[arg-type]

    def test_reject_invalid_candidate_top_k(self, hybrid_retriever: HybridRetriever) -> None:
        """Invalid candidate_top_k raises appropriate errors."""
        with pytest.raises(ValueError) as exc:
            hybrid_retriever.search("health", candidate_top_k=0)
        assert "candidate_top_k must be a positive integer" in str(exc.value)

        with pytest.raises(TypeError):
            hybrid_retriever.search("health", candidate_top_k=True)

    def test_reject_invalid_result_ranks(
        self,
        hybrid_retriever: HybridRetriever,
        sample_chunk_a: DocumentChunk,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Results with invalid ranks (< 1 or non-integer) raise ValueError."""
        res = BM25SearchResult(chunk=sample_chunk_a, score=10.0, rank=1)
        # Low-level attribute bypass to simulate corrupted rank
        object.__setattr__(res, "rank", 0)

        with pytest.raises(ValueError) as exc:
            hybrid_retriever.combine_results(bm25_results=[res], semantic_results=[])
        assert "Rank must be an integer >= 1" in str(exc.value)

    def test_reject_conflicting_chunk_ids_between_retrievers(
        self,
        hybrid_retriever: HybridRetriever,
        sample_chunk_a: DocumentChunk,
    ) -> None:
        """Two results with the same chunk_id but differing content/provenance raise ConflictingChunkError."""
        # Create chunk with same chunk_id as sample_chunk_a, but divergent text
        conflicting_chunk = DocumentChunk(
            chunk_id=sample_chunk_a.chunk_id,
            document_id=sample_chunk_a.document_id,
            document_title=sample_chunk_a.document_title,
            page_number=sample_chunk_a.page_number,
            source_url=sample_chunk_a.source_url,
            is_official_document=True,
            is_verified=True,
            is_indexed=True,
            text="Completely conflicting text content for the same ID.",
            chunk_index=0,
        )

        bm25_res = [BM25SearchResult(chunk=sample_chunk_a, score=10.0, rank=1)]
        semantic_res = [SemanticSearchResult(chunk=conflicting_chunk, score=0.9, rank=1)]

        with pytest.raises(ConflictingChunkError) as exc:
            hybrid_retriever.combine_results(
                bm25_results=bm25_res,
                semantic_results=semantic_res,
            )
        assert isinstance(exc.value, HybridRetrievalError)
        assert "Conflicting chunk detected between BM25 and semantic" in str(exc.value)

    def test_reject_conflicting_chunk_ids_within_single_component(
        self,
        hybrid_retriever: HybridRetriever,
        sample_chunk_a: DocumentChunk,
    ) -> None:
        """Duplicate results within one component having divergent text raise ConflictingChunkError."""
        conflicting_chunk = DocumentChunk(
            chunk_id=sample_chunk_a.chunk_id,
            document_id="divergent_doc",
            document_title="Divergent Title",
            page_number=sample_chunk_a.page_number,
            source_url=sample_chunk_a.source_url,
            is_official_document=True,
            is_verified=True,
            is_indexed=True,
            text=sample_chunk_a.text,
            chunk_index=0,
        )

        bm25_res = [
            BM25SearchResult(chunk=sample_chunk_a, score=10.0, rank=1),
            BM25SearchResult(chunk=conflicting_chunk, score=5.0, rank=2),
        ]

        with pytest.raises(ConflictingChunkError) as exc:
            hybrid_retriever.combine_results(bm25_results=bm25_res, semantic_results=[])
        assert "Conflicting duplicate chunk detected in BM25" in str(exc.value)

    def test_identical_duplicates_within_single_component_do_not_double_count(
        self,
        hybrid_retriever: HybridRetriever,
        sample_chunk_a: DocumentChunk,
    ) -> None:
        """Duplicate identical chunks in a single component list do not double-count RRF scores."""
        bm25_res = [
            BM25SearchResult(chunk=sample_chunk_a, score=10.0, rank=1),
            BM25SearchResult(chunk=sample_chunk_a, score=5.0, rank=3),
        ]

        fused = hybrid_retriever.combine_results(bm25_results=bm25_res, semantic_results=[])
        assert len(fused) == 1
        # Should count ONLY rank 1 contribution (1/61), not (1/61 + 1/63)
        assert math.isclose(fused[0].score, 1.0 / 61.0, rel_tol=1e-9)

    def test_invalid_constructor_types(
        self,
        sample_chunk_a: DocumentChunk,
        fake_embedding_model: FakeEmbeddingModel,
    ) -> None:
        """Invalid types passed to HybridRetriever constructor raise TypeError."""
        bm25 = BM25Retriever([sample_chunk_a])
        sem = SemanticRetriever(fake_embedding_model, [sample_chunk_a])

        with pytest.raises(TypeError) as exc:
            HybridRetriever("not_bm25", sem)  # type: ignore[arg-type]
        assert "bm25_retriever must be an instance of BM25Retriever" in str(exc.value)

        with pytest.raises(TypeError) as exc:
            HybridRetriever(bm25, "not_semantic")  # type: ignore[arg-type]
        assert "semantic_retriever must be an instance of SemanticRetriever" in str(exc.value)

        with pytest.raises(TypeError):
            HybridRetriever(bm25, sem, allow_unverified_dev_chunks="invalid")  # type: ignore[arg-type]

    def test_invalid_query_type_raises(self, hybrid_retriever: HybridRetriever) -> None:
        """Non-string search query raises TypeError."""
        with pytest.raises(TypeError) as exc:
            hybrid_retriever.search(None)  # type: ignore[arg-type]
        assert "Search query must be a string" in str(exc.value)

    def test_invalid_result_sequence_types(self, hybrid_retriever: HybridRetriever) -> None:
        """Non-sequence results passed to combine_results raise TypeError."""
        with pytest.raises(TypeError):
            hybrid_retriever.combine_results(bm25_results="invalid", semantic_results=[])  # type: ignore[arg-type]

        with pytest.raises(TypeError):
            hybrid_retriever.combine_results(bm25_results=[], semantic_results="invalid")  # type: ignore[arg-type]

        with pytest.raises(TypeError):
            hybrid_retriever.combine_results(bm25_results=[123], semantic_results=[])  # type: ignore[list-item]

        with pytest.raises(TypeError):
            hybrid_retriever.combine_results(bm25_results=[], semantic_results=[123])  # type: ignore[list-item]


# ==============================================================================
# D. Safety, Trust, Provenance, and Failure Tests
# ==============================================================================


class TestSafetyAndFailures:
    """Tests verifying trust policy enforcement, error propagation, and immutability."""

    def test_unverified_unofficial_unindexed_results_not_elevated_to_trusted(
        self,
        hybrid_retriever: HybridRetriever,
    ) -> None:
        """Untrusted chunks are excluded and never elevated to trusted status in production mode."""
        untrusted_chunk = DocumentChunk(
            chunk_id="synthetic_fake_c1",
            document_id="synthetic_fake_doc",
            document_title="Synthetic Unverified Guidance",
            page_number=1,
            source_url="https://example.gov.in/fake.pdf",
            is_official_document=False,  # Not official!
            is_verified=False,  # Not verified!
            is_indexed=False,  # Not indexed!
            text="Unverified medical claims from an unofficial source.",
            chunk_index=0,
        )

        bm25_res = [BM25SearchResult(chunk=untrusted_chunk, score=10.0, rank=1)]
        semantic_res = [SemanticSearchResult(chunk=untrusted_chunk, score=0.9, rank=1)]

        # HybridRetriever initialized with allow_unverified_dev_chunks=False (default production)
        fused = hybrid_retriever.combine_results(
            bm25_results=bm25_res,
            semantic_results=semantic_res,
        )

        # Must be completely excluded!
        assert fused == []

    def test_dev_opt_in_allows_unverified_chunks_without_mutating_provenance(
        self,
        sample_chunk_a: DocumentChunk,
        fake_embedding_model: FakeEmbeddingModel,
    ) -> None:
        """In development mode, unverified chunks are accepted for testing without mutating metadata."""
        untrusted_chunk = DocumentChunk(
            chunk_id="synthetic_fake_c1",
            document_id="synthetic_fake_doc",
            document_title="Synthetic Guidance",
            page_number=1,
            source_url="https://example.gov.in/fake.pdf",
            is_official_document=False,
            is_verified=False,
            is_indexed=False,
            text="Unverified test content.",
            chunk_index=0,
        )

        bm25 = BM25Retriever([sample_chunk_a], allow_unverified_dev_chunks=True)
        sem = SemanticRetriever(
            fake_embedding_model, [sample_chunk_a], allow_unverified_dev_chunks=True
        )
        hybrid_dev = HybridRetriever(bm25, sem, allow_unverified_dev_chunks=True)
        assert hybrid_dev.allow_unverified_dev_chunks is True

        bm25_res = [BM25SearchResult(chunk=untrusted_chunk, score=10.0, rank=1)]
        fused = hybrid_dev.combine_results(bm25_results=bm25_res, semantic_results=[])

        assert len(fused) == 1
        # Metadata must NOT be elevated
        assert fused[0].is_verified is False
        assert fused[0].is_official_document is False
        assert fused[0].is_indexed is False

    def test_component_exception_propagates_by_default(
        self,
        sample_chunk_a: DocumentChunk,
        fake_embedding_model: FakeEmbeddingModel,
    ) -> None:
        """When allow_partial_results is False, an underlying retriever error propagates directly."""
        bm25 = BM25Retriever([sample_chunk_a])
        sem = SemanticRetriever(fake_embedding_model, [sample_chunk_a])
        hybrid = HybridRetriever(bm25, sem)

        fake_embedding_model.simulate_inference_failure = True

        with pytest.raises(EmbeddingInferenceError):
            hybrid.search("health", allow_partial_results=False)

    def test_allow_partial_results_survives_single_component_failure(
        self,
        sample_chunk_a: DocumentChunk,
        fake_embedding_model: FakeEmbeddingModel,
    ) -> None:
        """When allow_partial_results is True, failure in one component allows other component to succeed."""
        bm25 = BM25Retriever([sample_chunk_a])
        sem = SemanticRetriever(fake_embedding_model, [sample_chunk_a])
        hybrid = HybridRetriever(bm25, sem)

        fake_embedding_model.simulate_inference_failure = True

        # Semantic fails, but BM25 succeeds
        results = hybrid.search("maternal screening", allow_partial_results=True)
        assert len(results) > 0
        assert results[0].bm25_rank is not None
        assert results[0].semantic_rank is None

    def test_allow_partial_results_raises_when_all_components_fail(
        self,
        sample_chunk_a: DocumentChunk,
        fake_embedding_model: FakeEmbeddingModel,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """When allow_partial_results is True and ALL components fail, PartialRetrievalFailureError is raised."""
        bm25 = BM25Retriever([sample_chunk_a])
        sem = SemanticRetriever(fake_embedding_model, [sample_chunk_a])
        hybrid = HybridRetriever(bm25, sem)

        fake_embedding_model.simulate_inference_failure = True
        monkeypatch.setattr(
            bm25,
            "search",
            lambda query, **kw: (_ for _ in ()).throw(RuntimeError("BM25 failure")),
        )

        with pytest.raises(PartialRetrievalFailureError) as exc:
            hybrid.search("health", allow_partial_results=True)
        assert "All active retrieval components failed" in str(exc.value)

    def test_search_with_status_complete_success(
        self,
        hybrid_retriever: HybridRetriever,
        sample_chunk_a: DocumentChunk,
    ) -> None:
        """When both retrievers succeed, is_partial is False and failed_components is empty."""
        response = hybrid_retriever.search_with_status("maternal screening", top_k=3)
        assert isinstance(response, HybridSearchResponse)
        assert response.is_partial is False
        assert response.failed_components == []
        assert len(response.results) > 0
        assert response.results[0].chunk_id == sample_chunk_a.chunk_id

    def test_search_with_status_empty_results_when_both_succeed(
        self,
        fake_embedding_model: FakeEmbeddingModel,
    ) -> None:
        """When both succeed but no documents match, is_partial is False and failed_components is empty."""
        empty_bm25 = BM25Retriever([])
        empty_sem = SemanticRetriever(fake_embedding_model, [])
        empty_hybrid = HybridRetriever(empty_bm25, empty_sem)

        response = empty_hybrid.search_with_status("maternal screening", top_k=3)
        assert isinstance(response, HybridSearchResponse)
        assert response.is_partial is False
        assert response.failed_components == []
        assert response.results == []

        # Blank query also returns complete empty response
        blank_response = empty_hybrid.search_with_status("   ", top_k=3)
        assert blank_response.is_partial is False
        assert blank_response.failed_components == []
        assert blank_response.results == []

    def test_search_with_status_single_component_failure_partial(
        self,
        sample_chunk_a: DocumentChunk,
        fake_embedding_model: FakeEmbeddingModel,
    ) -> None:
        """When one component fails and partial results are allowed, is_partial is True and component is named."""
        bm25 = BM25Retriever([sample_chunk_a])
        sem = SemanticRetriever(fake_embedding_model, [sample_chunk_a])
        hybrid = HybridRetriever(bm25, sem)

        fake_embedding_model.simulate_inference_failure = True

        response = hybrid.search_with_status("maternal screening", allow_partial_results=True)
        assert isinstance(response, HybridSearchResponse)
        assert response.is_partial is True
        assert response.failed_components == ["semantic"]
        assert len(response.results) > 0
        assert response.results[0].bm25_rank is not None
        assert response.results[0].semantic_rank is None

    def test_search_with_status_bm25_failure_partial(
        self,
        sample_chunk_a: DocumentChunk,
        fake_embedding_model: FakeEmbeddingModel,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """When BM25 fails and partial results are allowed, failed_components identifies ['bm25']."""
        bm25 = BM25Retriever([sample_chunk_a])
        sem = SemanticRetriever(fake_embedding_model, [sample_chunk_a])
        hybrid = HybridRetriever(bm25, sem)

        monkeypatch.setattr(
            bm25,
            "search",
            lambda query, **kw: (_ for _ in ()).throw(RuntimeError("BM25 outage")),
        )

        response = hybrid.search_with_status("maternal screening", allow_partial_results=True)
        assert response.is_partial is True
        assert response.failed_components == ["bm25"]
        assert len(response.results) > 0
        assert response.results[0].semantic_rank is not None
        assert response.results[0].bm25_rank is None

    def test_search_with_status_strict_default_raises_on_failure(
        self,
        sample_chunk_a: DocumentChunk,
        fake_embedding_model: FakeEmbeddingModel,
    ) -> None:
        """When allow_partial_results is False (default), search_with_status raises error."""
        bm25 = BM25Retriever([sample_chunk_a])
        sem = SemanticRetriever(fake_embedding_model, [sample_chunk_a])
        hybrid = HybridRetriever(bm25, sem)

        fake_embedding_model.simulate_inference_failure = True

        with pytest.raises(EmbeddingInferenceError):
            hybrid.search_with_status("health")

    def test_search_with_status_all_components_fail_raises(
        self,
        sample_chunk_a: DocumentChunk,
        fake_embedding_model: FakeEmbeddingModel,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """When allow_partial_results is True and both fail, PartialRetrievalFailureError is raised."""
        bm25 = BM25Retriever([sample_chunk_a])
        sem = SemanticRetriever(fake_embedding_model, [sample_chunk_a])
        hybrid = HybridRetriever(bm25, sem)

        fake_embedding_model.simulate_inference_failure = True
        monkeypatch.setattr(
            bm25,
            "search",
            lambda query, **kw: (_ for _ in ()).throw(RuntimeError("BM25 failure")),
        )

        with pytest.raises(PartialRetrievalFailureError) as exc:
            hybrid.search_with_status("health", allow_partial_results=True)
        assert "All active retrieval components failed" in str(exc.value)

    def test_search_with_status_single_active_component_failure_raises(
        self,
        sample_chunk_a: DocumentChunk,
        fake_embedding_model: FakeEmbeddingModel,
    ) -> None:
        """When only one component is active (weight > 0) and it fails, it raises PartialRetrievalFailureError."""
        bm25 = BM25Retriever([sample_chunk_a])
        sem = SemanticRetriever(fake_embedding_model, [sample_chunk_a])
        # Only semantic is active
        hybrid = HybridRetriever(bm25, sem, bm25_weight=0.0, semantic_weight=1.0)

        fake_embedding_model.simulate_inference_failure = True

        with pytest.raises(PartialRetrievalFailureError) as exc:
            hybrid.search_with_status("health", allow_partial_results=True)
        assert "All active retrieval components failed" in str(exc.value)

    def test_search_preserves_backward_compatibility(
        self,
        hybrid_retriever: HybridRetriever,
    ) -> None:
        """Existing search() returns list[HybridSearchResult] for complete and partial search."""
        results = hybrid_retriever.search("maternal screening", top_k=2)
        assert isinstance(results, list)
        assert len(results) > 0
        assert isinstance(results[0], HybridSearchResult)

    def test_hybrid_search_response_model_validation(
        self,
        sample_chunk_a: DocumentChunk,
    ) -> None:
        """HybridSearchResponse model validates consistency between is_partial and failed_components."""
        res = HybridSearchResult(
            chunk=sample_chunk_a,
            score=0.5,
            rank=1,
        )

        # Valid complete response
        valid_complete = HybridSearchResponse(results=[res], is_partial=False, failed_components=[])
        assert valid_complete.is_partial is False
        assert valid_complete.failed_components == []

        # Valid partial response
        valid_partial = HybridSearchResponse(
            results=[res], is_partial=True, failed_components=["bm25"]
        )
        assert valid_partial.is_partial is True
        assert valid_partial.failed_components == ["bm25"]

        # Inconsistent: is_partial=True but failed_components=[]
        with pytest.raises(ValidationError) as exc:
            HybridSearchResponse(results=[res], is_partial=True, failed_components=[])
        assert "failed_components must not be empty when is_partial is True" in str(exc.value)

        # Inconsistent: is_partial=False but failed_components has items
        with pytest.raises(ValidationError) as exc:
            HybridSearchResponse(results=[res], is_partial=False, failed_components=["bm25"])
        assert "failed_components must be empty when is_partial is False" in str(exc.value)

    def test_result_provenance_preserved(
        self,
        hybrid_retriever: HybridRetriever,
        sample_chunk_a: DocumentChunk,
    ) -> None:
        """All provenance fields are fully accessible on HybridSearchResult."""
        bm25_res = [BM25SearchResult(chunk=sample_chunk_a, score=10.0, rank=1)]
        fused = hybrid_retriever.combine_results(bm25_results=bm25_res, semantic_results=[])

        res = fused[0]
        assert res.chunk_id == sample_chunk_a.chunk_id
        assert res.document_id == sample_chunk_a.document_id
        assert res.document_title == sample_chunk_a.document_title
        assert res.page_number == sample_chunk_a.page_number
        assert res.source_url == sample_chunk_a.source_url
        assert res.is_official_document is True
        assert res.is_verified is True
        assert res.is_indexed is True
        assert res.text == sample_chunk_a.text
        assert res.character_count == sample_chunk_a.character_count
        assert res.chunk_index == sample_chunk_a.chunk_index

    def test_immutability_returned_chunks_are_deep_copies(
        self,
        hybrid_retriever: HybridRetriever,
        sample_chunk_a: DocumentChunk,
    ) -> None:
        """Returned HybridSearchResult objects are frozen and contain deep copies of chunks."""
        bm25_res = [BM25SearchResult(chunk=sample_chunk_a, score=10.0, rank=1)]
        fused = hybrid_retriever.combine_results(bm25_results=bm25_res, semantic_results=[])
        res = fused[0]

        # Mutating frozen result model raises ValidationError
        with pytest.raises(ValidationError):
            res.score = 99.0  # type: ignore[misc]

        with pytest.raises(ValidationError):
            res.chunk.text = "Tampered text"  # type: ignore[misc]

        # Low-level attribute mutation does not affect original chunk
        object.__setattr__(res.chunk, "text", "Tampered text via object.__setattr__")
        assert sample_chunk_a.text != "Tampered text via object.__setattr__"

    def test_no_network_access_required(
        self,
        monkeypatch: pytest.MonkeyPatch,
        hybrid_retriever: HybridRetriever,
    ) -> None:
        """Socket connections are blocked; hybrid retrieval operates 100% offline."""

        def _guarded_socket(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("OFFLINE VIOLATION: Socket call attempted in hybrid retrieval!")

        monkeypatch.setattr(socket, "socket", _guarded_socket)
        results = hybrid_retriever.search("maternal health", top_k=2)
        assert isinstance(results, list)

    def test_blank_query_returns_empty_results(self, hybrid_retriever: HybridRetriever) -> None:
        """Blank or whitespace-only search query returns empty list without error."""
        assert hybrid_retriever.search("") == []
        assert hybrid_retriever.search("   ") == []
        assert hybrid_retriever.search("\t\r\n") == []

    def test_allow_partial_results_invalid_type_raises(
        self, hybrid_retriever: HybridRetriever
    ) -> None:
        """Passing non-boolean to allow_partial_results raises TypeError."""
        with pytest.raises(TypeError):
            hybrid_retriever.search("health", allow_partial_results="yes")  # type: ignore[arg-type]

    def test_bm25_component_exception_propagates_by_default(
        self,
        sample_chunk_a: DocumentChunk,
        fake_embedding_model: FakeEmbeddingModel,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """When allow_partial_results is False, a BM25 retriever error propagates directly."""
        bm25 = BM25Retriever([sample_chunk_a])
        sem = SemanticRetriever(fake_embedding_model, [sample_chunk_a])
        hybrid = HybridRetriever(bm25, sem)

        monkeypatch.setattr(
            bm25,
            "search",
            lambda query, **kw: (_ for _ in ()).throw(RuntimeError("BM25 failure")),
        )

        with pytest.raises(RuntimeError) as exc:
            hybrid.search("health", allow_partial_results=False)
        assert "BM25 failure" in str(exc.value)

    def test_hybrid_retriever_properties(
        self,
        sample_chunk_a: DocumentChunk,
        fake_embedding_model: FakeEmbeddingModel,
    ) -> None:
        """Properties on HybridRetriever reflect constructor arguments."""
        bm25 = BM25Retriever([sample_chunk_a])
        sem = SemanticRetriever(fake_embedding_model, [sample_chunk_a])
        hybrid = HybridRetriever(
            bm25,
            sem,
            k=45,
            bm25_weight=1.5,
            semantic_weight=2.5,
            allow_unverified_dev_chunks=False,
        )

        assert hybrid.bm25_retriever is bm25
        assert hybrid.semantic_retriever is sem
        assert hybrid.k == 45
        assert hybrid.bm25_weight == 1.5
        assert hybrid.semantic_weight == 2.5
        assert hybrid.allow_unverified_dev_chunks is False

    def test_combine_results_invalid_top_k(self, hybrid_retriever: HybridRetriever) -> None:
        """combine_results validates top_k parameter."""
        with pytest.raises(ValueError):
            hybrid_retriever.combine_results([], [], top_k=0)

        with pytest.raises(TypeError):
            hybrid_retriever.combine_results([], [], top_k=True)

    def test_reject_invalid_semantic_result_ranks(
        self,
        hybrid_retriever: HybridRetriever,
        sample_chunk_a: DocumentChunk,
    ) -> None:
        """Semantic results with invalid ranks (< 1 or non-integer) raise ValueError."""
        res = SemanticSearchResult(chunk=sample_chunk_a, score=0.9, rank=1)
        object.__setattr__(res, "rank", 0)

        with pytest.raises(ValueError) as exc:
            hybrid_retriever.combine_results(bm25_results=[], semantic_results=[res])
        assert "Rank must be an integer >= 1" in str(exc.value)

    def test_reject_conflicting_chunk_ids_within_single_semantic_component(
        self,
        hybrid_retriever: HybridRetriever,
        sample_chunk_a: DocumentChunk,
    ) -> None:
        """Duplicate results within semantic component having divergent text raise ConflictingChunkError."""
        conflicting_chunk = DocumentChunk(
            chunk_id=sample_chunk_a.chunk_id,
            document_id="divergent_doc",
            document_title="Divergent Title",
            page_number=sample_chunk_a.page_number,
            source_url=sample_chunk_a.source_url,
            is_official_document=True,
            is_verified=True,
            is_indexed=True,
            text=sample_chunk_a.text,
            chunk_index=0,
        )

        semantic_res = [
            SemanticSearchResult(chunk=sample_chunk_a, score=0.9, rank=1),
            SemanticSearchResult(chunk=conflicting_chunk, score=0.7, rank=2),
        ]

        with pytest.raises(ConflictingChunkError) as exc:
            hybrid_retriever.combine_results(bm25_results=[], semantic_results=semantic_res)
        assert "Conflicting duplicate chunk detected in semantic" in str(exc.value)

    def test_identical_duplicates_within_single_semantic_component_do_not_double_count(
        self,
        hybrid_retriever: HybridRetriever,
        sample_chunk_a: DocumentChunk,
    ) -> None:
        """Duplicate identical chunks in semantic results list do not double-count RRF scores."""
        semantic_res = [
            SemanticSearchResult(chunk=sample_chunk_a, score=0.9, rank=1),
            SemanticSearchResult(chunk=sample_chunk_a, score=0.7, rank=3),
        ]

        fused = hybrid_retriever.combine_results(bm25_results=[], semantic_results=semantic_res)
        assert len(fused) == 1
        assert math.isclose(fused[0].score, 1.0 / 61.0, rel_tol=1e-9)
