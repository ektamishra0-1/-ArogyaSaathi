"""Unit and regression tests for Phase 3E Semantic Vector Retrieval.

Verifies:
1. Similarity ranking using a fake embedding model with known geometric relationships.
2. Multilingual handling: English, Hindi, and Marathi Unicode queries.
3. Task-specific prefix handling: 'query: ' and 'passage: ' correctly applied.
4. Deterministic tie-breaking across runs with identical similarity scores.
5. Input validation and edge cases: empty corpus, blank query, invalid top_k, invalid score_threshold.
6. Embedding dimension mismatches and non-finite values (NaN, +inf, -inf, zero norm).
7. Strict trust filtering: unverified, unindexed, or synthetic chunks excluded by default.
8. DocumentRegistry provenance cross-validation: forged URL, title mismatch, status mismatches.
9. Immutability and defense-in-depth: returned chunks are deep copies; frozen models reject mutation.
10. Model loading and inference failure handling: explicit typed errors, no random vector fabrication.
11. 100% offline safety: socket connections blocked with monkeypatch to prove zero network access.
12. Governance & safety disclaimers: semantic similarity does not imply clinical accuracy.
13. Duplicate chunk ID safeguards: identical deduplication vs. conflicting ValueError.

NOTE: All test fixtures are synthetic test data, clearly marked as synthetic.
Synthetic embedding tests verify algorithmic pipeline correctness, not real-world clinical quality.
"""

import math
import socket
import unicodedata
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from app.retrieval.embedding_model import (
    EmbeddingDimensionMismatchError,
    EmbeddingInferenceError,
    EmbeddingModel,
    EmbeddingModelLoadError,
    EmbeddingModelNotAvailableError,
    FakeEmbeddingModel,
    NonFiniteEmbeddingError,
    SentenceTransformerEmbeddingModel,
)
from app.retrieval.semantic_retriever import SemanticRetriever
from app.schemas.documents import (
    DocumentChunk,
    DocumentMetadata,
    DocumentRegistry,
    FacilityTier,
)
from app.schemas.retrieval import SemanticSearchResult

# ==============================================================================
# Synthetic Fixtures (Clearly marked as synthetic test data)
# ==============================================================================


@pytest.fixture
def synthetic_verified_chunks() -> list[DocumentChunk]:
    """Synthetic, official-like verified and indexed document chunks for testing."""
    return [
        DocumentChunk(
            chunk_id="synthetic_iphs_p1_c0",
            document_id="synthetic_iphs_shc_2022",
            document_title="SYNTHETIC Indian Public Health Standards 2022 - SHC",
            page_number=1,
            source_url="https://example.gov.in/synthetic_shc_guidelines.pdf",
            is_official_document=True,
            is_verified=True,
            is_indexed=True,
            text=(
                "Sub-Health Centre (SHC) provides maternal and child health services, "
                "immunization, antenatal care, and primary healthcare screening."
            ),
            chunk_index=0,
        ),
        DocumentChunk(
            chunk_id="synthetic_iphs_p2_c0",
            document_id="synthetic_iphs_shc_2022",
            document_title="SYNTHETIC Indian Public Health Standards 2022 - SHC",
            page_number=2,
            source_url="https://example.gov.in/synthetic_shc_guidelines.pdf",
            is_official_document=True,
            is_verified=True,
            is_indexed=True,
            text=(
                "Ayushman Arogya Mandir Sub-Health Centre handles non-communicable disease "
                "screening for hypertension, diabetes, and oral cancer."
            ),
            chunk_index=0,
        ),
        DocumentChunk(
            chunk_id="synthetic_uhwc_p1_c0",
            document_id="synthetic_uhwc_2022",
            document_title="SYNTHETIC Urban Health and Wellness Centre Guidelines 2022",
            page_number=1,
            source_url="https://example.gov.in/synthetic_uhwc_guidelines.pdf",
            is_official_document=True,
            is_verified=True,
            is_indexed=True,
            text=(
                "Urban Health and Wellness Centre (UHWC) caters to urban vulnerable populations "
                "delivering comprehensive primary healthcare and diagnostic testing."
            ),
            chunk_index=0,
        ),
    ]


@pytest.fixture
def synthetic_multilingual_chunks() -> list[DocumentChunk]:
    """Synthetic chunks containing English, Hindi, and Marathi text."""
    return [
        DocumentChunk(
            chunk_id="synth_multi_en",
            document_id="synth_doc_en",
            document_title="SYNTHETIC English Guidelines",
            page_number=1,
            source_url="https://example.gov.in/en.pdf",
            is_official_document=True,
            is_verified=True,
            is_indexed=True,
            text="Sub-Health Centre delivers maternal care, newborn health, and immunization.",
            chunk_index=0,
        ),
        DocumentChunk(
            chunk_id="synth_multi_hi",
            document_id="synth_doc_hi",
            document_title="SYNTHETIC Hindi Guidelines",
            page_number=1,
            source_url="https://example.gov.in/hi.pdf",
            is_official_document=True,
            is_verified=True,
            is_indexed=True,
            text="उप-स्वास्थ्य केंद्र मातृ स्वास्थ्य, नवजात शिशु देखभाल और टीकाकरण प्रदान करता है।",
            chunk_index=0,
        ),
        DocumentChunk(
            chunk_id="synth_multi_mr",
            document_id="synth_doc_mr",
            document_title="SYNTHETIC Marathi Guidelines",
            page_number=1,
            source_url="https://example.gov.in/mr.pdf",
            is_official_document=True,
            is_verified=True,
            is_indexed=True,
            text="प्राथमिक आरोग्य केंद्र २४ तास मोफत प्रसूती सेवा आणि लसीकरण पुरवते.",
            chunk_index=0,
        ),
    ]


@pytest.fixture
def synthetic_registry() -> DocumentRegistry:
    """Synthetic DocumentRegistry matching the verified test documents."""
    return DocumentRegistry(
        manifest_version="1.0.0",
        last_updated="2026-10-18T00:00:00Z",
        documents=[
            DocumentMetadata(
                document_id="synthetic_iphs_shc_2022",
                title="SYNTHETIC Indian Public Health Standards 2022 - SHC",
                authoritative_source_url="https://example.gov.in/synthetic_shc_guidelines.pdf",
                facility_tier_scope=[FacilityTier.SHC_HWC],
                is_downloaded=True,
                is_verified=True,
                verification_basis="SYNTHETIC Test Authority Audit Record",
                is_indexed=True,
                is_synthetic_demo=False,
            ),
            DocumentMetadata(
                document_id="synthetic_uhwc_2022",
                title="SYNTHETIC Urban Health and Wellness Centre Guidelines 2022",
                authoritative_source_url="https://example.gov.in/synthetic_uhwc_guidelines.pdf",
                facility_tier_scope=[FacilityTier.UHWC],
                is_downloaded=True,
                is_verified=True,
                verification_basis="SYNTHETIC Test Authority Audit Record",
                is_indexed=True,
                is_synthetic_demo=False,
            ),
        ],
    )


@pytest.fixture
def fake_embedding_model() -> FakeEmbeddingModel:
    """Default deterministic fake embedding model with 384 dimensions."""
    return FakeEmbeddingModel(dimension=384)


# ==============================================================================
# 1. Similarity Ranking and Geometric Tests
# ==============================================================================


class TestSemanticSimilarityRanking:
    """Tests verifying cosine similarity ranking, top_k filtering, and score thresholds."""

    def test_known_geometric_ranking(self) -> None:
        """Query aligns closely with passage 1, moderately with passage 2, and orthogonally with passage 3."""
        dim = 4
        # Explicit preset unit vectors for deterministic geometric testing
        # query vector: [1, 0, 0, 0]
        # p1 (high sim = 0.9): [0.9, sqrt(0.19), 0, 0] -> dot = 0.9
        # p2 (med sim = 0.5): [0.5, sqrt(0.75), 0, 0] -> dot = 0.5
        # p3 (zero sim = 0.0): [0.0, 1.0, 0, 0] -> dot = 0.0
        p1_val = math.sqrt(0.19)
        p2_val = math.sqrt(0.75)

        fixed_vectors = {
            "query: maternal care": [1.0, 0.0, 0.0, 0.0],
            "passage: High relevance maternal health chunk": [0.9, p1_val, 0.0, 0.0],
            "passage: Medium relevance general clinic chunk": [0.5, p2_val, 0.0, 0.0],
            "passage: Zero relevance unrelated administrative chunk": [0.0, 1.0, 0.0, 0.0],
        }

        model = FakeEmbeddingModel(dimension=dim, fixed_embeddings=fixed_vectors)
        chunks = [
            DocumentChunk(
                chunk_id="chunk_high",
                document_id="doc_a",
                document_title="Doc A",
                page_number=1,
                source_url="https://example.gov.in/a.pdf",
                is_official_document=True,
                is_verified=True,
                is_indexed=True,
                text="High relevance maternal health chunk",
                chunk_index=0,
            ),
            DocumentChunk(
                chunk_id="chunk_med",
                document_id="doc_b",
                document_title="Doc B",
                page_number=1,
                source_url="https://example.gov.in/b.pdf",
                is_official_document=True,
                is_verified=True,
                is_indexed=True,
                text="Medium relevance general clinic chunk",
                chunk_index=0,
            ),
            DocumentChunk(
                chunk_id="chunk_zero",
                document_id="doc_c",
                document_title="Doc C",
                page_number=1,
                source_url="https://example.gov.in/c.pdf",
                is_official_document=True,
                is_verified=True,
                is_indexed=True,
                text="Zero relevance unrelated administrative chunk",
                chunk_index=0,
            ),
        ]

        retriever = SemanticRetriever(model, chunks)
        results = retriever.search("maternal care", top_k=3, score_threshold=-1.0)

        assert len(results) == 3
        # Check ranks
        assert results[0].chunk_id == "chunk_high"
        assert results[0].rank == 1
        assert math.isclose(results[0].score, 0.9, abs_tol=1e-5)

        assert results[1].chunk_id == "chunk_med"
        assert results[1].rank == 2
        assert math.isclose(results[1].score, 0.5, abs_tol=1e-5)

        assert results[2].chunk_id == "chunk_zero"
        assert results[2].rank == 3
        assert math.isclose(results[2].score, 0.0, abs_tol=1e-5)

    def test_score_threshold_filtering(self) -> None:
        """Threshold strictly excludes candidates scoring below threshold."""
        dim = 4
        fixed_vectors = {
            "query: search": [1.0, 0.0, 0.0, 0.0],
            "passage: Match A": [0.8, math.sqrt(0.36), 0.0, 0.0],
            "passage: Match B": [0.3, math.sqrt(0.91), 0.0, 0.0],
        }
        model = FakeEmbeddingModel(dimension=dim, fixed_embeddings=fixed_vectors)
        chunks = [
            DocumentChunk(
                chunk_id="c_a",
                document_id="doc_a",
                document_title="Doc A",
                page_number=1,
                source_url="https://example.gov.in/a.pdf",
                is_official_document=True,
                is_verified=True,
                is_indexed=True,
                text="Match A",
                chunk_index=0,
            ),
            DocumentChunk(
                chunk_id="c_b",
                document_id="doc_b",
                document_title="Doc B",
                page_number=1,
                source_url="https://example.gov.in/b.pdf",
                is_official_document=True,
                is_verified=True,
                is_indexed=True,
                text="Match B",
                chunk_index=0,
            ),
        ]
        retriever = SemanticRetriever(model, chunks)

        # Threshold of 0.5 should include Match A (0.8) but exclude Match B (0.3)
        res_threshold = retriever.search("search", score_threshold=0.5)
        assert len(res_threshold) == 1
        assert res_threshold[0].chunk_id == "c_a"

        # Threshold of 0.9 should return empty
        res_none = retriever.search("search", score_threshold=0.9)
        assert res_none == []

    def test_top_k_limits(self, synthetic_verified_chunks: list[DocumentChunk]) -> None:
        """Top-k limits results to requested number."""
        model = FakeEmbeddingModel(dimension=384)
        retriever = SemanticRetriever(model, synthetic_verified_chunks)

        results_1 = retriever.search("health", top_k=1)
        assert len(results_1) == 1

        results_2 = retriever.search("health", top_k=2)
        assert len(results_2) == 2

        # top_k larger than corpus returns all indexed chunks
        results_all = retriever.search("health", top_k=100)
        assert len(results_all) == len(synthetic_verified_chunks)

    def test_repeated_searches_return_strictly_identical_results(
        self, synthetic_verified_chunks: list[DocumentChunk]
    ) -> None:
        """Repeated semantic searches produce strictly identical results across calls."""
        model = FakeEmbeddingModel(dimension=384)
        retriever = SemanticRetriever(model, synthetic_verified_chunks)

        run_1 = retriever.search("maternal care screening", top_k=3)
        run_2 = retriever.search("maternal care screening", top_k=3)

        assert len(run_1) == len(run_2)
        for r1, r2 in zip(run_1, run_2, strict=True):
            assert r1.chunk_id == r2.chunk_id
            assert r1.score == r2.score
            assert r1.rank == r2.rank


# ==============================================================================
# 2. Multilingual and Unicode Queries
# ==============================================================================


class TestMultilingualAndUnicodeQueries:
    """Tests lexical and semantic queries across English, Hindi, and Marathi."""

    def test_multilingual_queries_execute_cleanly(
        self, synthetic_multilingual_chunks: list[DocumentChunk]
    ) -> None:
        """English, Hindi, and Marathi queries successfully embed and search."""
        model = FakeEmbeddingModel(dimension=384)
        retriever = SemanticRetriever(model, synthetic_multilingual_chunks)

        res_en = retriever.search("immunization schedule", top_k=2)
        assert len(res_en) >= 1

        res_hi = retriever.search("मातृ स्वास्थ्य आणि प्रसूती", top_k=2)
        assert len(res_hi) >= 1

        res_mr = retriever.search("आरोग्य केंद्र मोफत सेवा", top_k=2)
        assert len(res_mr) >= 1

    def test_nfc_normalization_consistency(self) -> None:
        """Composed and decomposed Devanagari representations produce identical search results."""
        composed_query = "स्वास्थ्य केंद्र"
        decomposed_query = unicodedata.normalize("NFD", composed_query)

        model = FakeEmbeddingModel(dimension=384)
        chunk = DocumentChunk(
            chunk_id="chunk_nfc",
            document_id="doc_nfc",
            document_title="Doc NFC",
            page_number=1,
            source_url="https://example.gov.in/nfc.pdf",
            is_official_document=True,
            is_verified=True,
            is_indexed=True,
            text="प्राथमिक स्वास्थ्य केंद्र २४ तास सेवा पुरवते.",
            chunk_index=0,
        )
        retriever = SemanticRetriever(model, [chunk])

        res_composed = retriever.search(composed_query)
        res_decomposed = retriever.search(decomposed_query)

        assert len(res_composed) == 1 and len(res_decomposed) == 1
        assert res_composed[0].chunk_id == res_decomposed[0].chunk_id


# ==============================================================================
# 3. Query and Passage Prefix Handling
# ==============================================================================


class TestPrefixHandling:
    """Tests verifying E5 model prefix conventions ('query: ' and 'passage: ')."""

    def test_prefixes_applied_to_queries_and_passages(
        self, synthetic_verified_chunks: list[DocumentChunk]
    ) -> None:
        """The retriever ensures query_prefix and passage_prefix are used."""
        model = FakeEmbeddingModel(
            dimension=384,
            query_prefix="query: ",
            passage_prefix="passage: ",
        )
        retriever = SemanticRetriever(model, synthetic_verified_chunks)

        # Check that passages were recorded with prefix
        assert len(model.recorded_passages) == len(synthetic_verified_chunks)
        for recorded in model.recorded_passages:
            assert recorded.startswith("passage: ")

        # Perform search and verify query prefix
        _ = retriever.search("maternal health", top_k=2)
        assert len(model.recorded_queries) == 1
        assert model.recorded_queries[0] == "query: maternal health"

    def test_custom_prefix_configuration(self) -> None:
        """Custom prefixes can be configured on the embedding model."""
        model = FakeEmbeddingModel(
            dimension=128,
            query_prefix="search_query: ",
            passage_prefix="search_doc: ",
        )
        assert model.query_prefix == "search_query: "
        assert model.passage_prefix == "search_doc: "

        chunk = DocumentChunk(
            chunk_id="c_custom",
            document_id="doc_custom",
            document_title="Doc Custom",
            page_number=1,
            source_url="https://example.gov.in/custom.pdf",
            is_official_document=True,
            is_verified=True,
            is_indexed=True,
            text="Text with custom prefix.",
            chunk_index=0,
        )
        retriever = SemanticRetriever(model, [chunk])
        assert model.recorded_passages[0].startswith("search_doc: ")

        _ = retriever.search("custom query")
        assert model.recorded_queries[0].startswith("search_query: ")


# ==============================================================================
# 4. Deterministic Tie-Breaking
# ==============================================================================


class TestDeterministicTieBreaking:
    """Tests proving stable tie-breaking when chunks have identical similarity scores."""

    def test_identical_similarity_scores_break_ties_stably(self) -> None:
        """When multiple chunks share the exact same score, ties break deterministically by

        (document_id, page_number, chunk_index, chunk_id).
        """
        dim = 4
        # All passages return identical vector [1, 0, 0, 0]
        # Query returns [1, 0, 0, 0] -> cosine similarity = 1.0 for all
        fixed_vectors = {
            "query: facility": [1.0, 0.0, 0.0, 0.0],
            "passage: Facility text b": [1.0, 0.0, 0.0, 0.0],
            "passage: Facility text a": [1.0, 0.0, 0.0, 0.0],
        }
        model = FakeEmbeddingModel(dimension=dim, fixed_embeddings=fixed_vectors)

        chunks = [
            DocumentChunk(
                chunk_id="chunk_z_doc_b",
                document_id="doc_b",
                document_title="Doc B",
                page_number=2,
                source_url="https://example.gov.in/b.pdf",
                is_official_document=True,
                is_verified=True,
                is_indexed=True,
                text="Facility text b",
                chunk_index=1,
            ),
            DocumentChunk(
                chunk_id="chunk_a_doc_a",
                document_id="doc_a",
                document_title="Doc A",
                page_number=1,
                source_url="https://example.gov.in/a.pdf",
                is_official_document=True,
                is_verified=True,
                is_indexed=True,
                text="Facility text a",
                chunk_index=0,
            ),
        ]

        retriever = SemanticRetriever(model, chunks)
        results = retriever.search("facility", top_k=2)

        assert len(results) == 2
        # Both have score 1.0
        assert math.isclose(results[0].score, results[1].score, abs_tol=1e-5)
        # doc_a ranks before doc_b
        assert results[0].document_id == "doc_a"
        assert results[1].document_id == "doc_b"
        assert results[0].rank == 1
        assert results[1].rank == 2


# ==============================================================================
# 5. Empty and Invalid Inputs
# ==============================================================================


class TestEmptyAndInvalidInputs:
    """Tests covering parameter validation, blank queries, and boundary conditions."""

    def test_empty_corpus_returns_empty_results(
        self, fake_embedding_model: FakeEmbeddingModel
    ) -> None:
        """An empty corpus returns empty list without error."""
        retriever = SemanticRetriever(fake_embedding_model, [])
        assert retriever.indexed_chunk_count == 0
        assert retriever.search("maternal") == []

    def test_uninitialized_retriever_without_chunks(
        self, fake_embedding_model: FakeEmbeddingModel
    ) -> None:
        """Retriever initialized without chunks behaves safely."""
        retriever = SemanticRetriever(fake_embedding_model)
        assert retriever.indexed_chunk_count == 0
        assert retriever.search("health") == []

    def test_blank_query_returns_empty_results(
        self,
        fake_embedding_model: FakeEmbeddingModel,
        synthetic_verified_chunks: list[DocumentChunk],
    ) -> None:
        """Blank or whitespace-only queries return empty list."""
        retriever = SemanticRetriever(fake_embedding_model, synthetic_verified_chunks)
        assert retriever.search("") == []
        assert retriever.search("   ") == []
        assert retriever.search("\t\r\n") == []

    def test_invalid_query_type(
        self,
        fake_embedding_model: FakeEmbeddingModel,
        synthetic_verified_chunks: list[DocumentChunk],
    ) -> None:
        """Non-string search queries raise TypeError."""
        retriever = SemanticRetriever(fake_embedding_model, synthetic_verified_chunks)
        with pytest.raises(TypeError) as exc:
            retriever.search(None)  # type: ignore[arg-type]
        assert "Search query must be a string" in str(exc.value)

    def test_invalid_top_k_validation(
        self,
        fake_embedding_model: FakeEmbeddingModel,
        synthetic_verified_chunks: list[DocumentChunk],
    ) -> None:
        """Invalid top_k values raise appropriate errors."""
        retriever = SemanticRetriever(fake_embedding_model, synthetic_verified_chunks)

        with pytest.raises(ValueError) as exc:
            retriever.search("health", top_k=0)
        assert "top_k must be a positive integer" in str(exc.value)

        with pytest.raises(ValueError):
            retriever.search("health", top_k=-10)

        with pytest.raises(TypeError):
            retriever.search("health", top_k="five")  # type: ignore[arg-type]

        with pytest.raises(TypeError):
            retriever.search("health", top_k=True)

    def test_invalid_score_threshold_validation(
        self,
        fake_embedding_model: FakeEmbeddingModel,
        synthetic_verified_chunks: list[DocumentChunk],
    ) -> None:
        """Score thresholds outside [-1.0, 1.0], non-finite floats, or non-floats raise errors."""
        retriever = SemanticRetriever(fake_embedding_model, synthetic_verified_chunks)

        with pytest.raises(ValueError) as exc:
            retriever.search("health", score_threshold=-1.5)
        assert "score_threshold must be a finite number in the range [-1.0, 1.0]" in str(exc.value)

        with pytest.raises(ValueError):
            retriever.search("health", score_threshold=1.5)

        # Explicitly verify float("nan"), positive infinity, and negative infinity raise ValueError
        for non_finite in [float("nan"), float("inf"), float("-inf")]:
            with pytest.raises(ValueError) as exc_nf:
                retriever.search("health", score_threshold=non_finite)
            assert "score_threshold must be a finite number in the range [-1.0, 1.0]" in str(
                exc_nf.value
            )

        with pytest.raises(TypeError):
            retriever.search("health", score_threshold="high")  # type: ignore[arg-type]

        with pytest.raises(TypeError):
            retriever.search("health", score_threshold=True)

    def test_invalid_retriever_initialization_types(self) -> None:
        """Passing invalid types to SemanticRetriever raises TypeError."""
        with pytest.raises(TypeError) as exc:
            SemanticRetriever("not_an_embedding_model")  # type: ignore[arg-type]
        assert "embedding_model must be an instance of EmbeddingModel" in str(exc.value)

        model = FakeEmbeddingModel(dimension=384)
        with pytest.raises(TypeError):
            SemanticRetriever(model, allow_unverified_dev_chunks="yes")  # type: ignore[arg-type]

        with pytest.raises(TypeError):
            SemanticRetriever(model, document_registry="invalid_reg")  # type: ignore[arg-type]

    def test_invalid_chunks_sequence_type(self, fake_embedding_model: FakeEmbeddingModel) -> None:
        """Passing non-sequence or sequence with invalid items raises TypeError."""
        retriever = SemanticRetriever(fake_embedding_model)

        with pytest.raises(TypeError) as exc1:
            retriever.index_chunks("string is not valid sequence")  # type: ignore[arg-type]
        assert "chunks must be a sequence" in str(exc1.value)

        with pytest.raises(TypeError) as exc2:
            retriever.index_chunks([{"not": "a DocumentChunk"}])  # type: ignore[list-item]
        assert "is not a DocumentChunk" in str(exc2.value)


# ==============================================================================
# 6. Dimension Mismatches and Non-Finite Embedding Values
# ==============================================================================


class TestDimensionMismatchesAndNonFiniteValues:
    """Tests verifying dimension mismatch detection and non-finite number guards."""

    def test_passage_dimension_mismatch_raises_error(
        self, synthetic_verified_chunks: list[DocumentChunk]
    ) -> None:
        """Passage embedding with incorrect dimensionality raises EmbeddingDimensionMismatchError."""
        model = FakeEmbeddingModel(dimension=384, simulate_dimension_mismatch=True)
        retriever = SemanticRetriever(model)

        with pytest.raises(EmbeddingDimensionMismatchError) as exc:
            retriever.index_chunks(synthetic_verified_chunks)
        assert "shape" in str(exc.value).lower()

    def test_passage_non_finite_values_raise_error(
        self, synthetic_verified_chunks: list[DocumentChunk]
    ) -> None:
        """Passage embedding containing NaN or Inf raises NonFiniteEmbeddingError."""
        model = FakeEmbeddingModel(dimension=384, simulate_non_finite_values=True)
        retriever = SemanticRetriever(model)

        with pytest.raises(NonFiniteEmbeddingError) as exc:
            retriever.index_chunks(synthetic_verified_chunks)
        assert "non-finite" in str(exc.value).lower()

    def test_passage_zero_norm_raises_error(
        self, synthetic_verified_chunks: list[DocumentChunk]
    ) -> None:
        """Passage embedding with zero norm raises NonFiniteEmbeddingError."""
        model = FakeEmbeddingModel(dimension=384, simulate_zero_norm=True)
        retriever = SemanticRetriever(model)

        with pytest.raises(NonFiniteEmbeddingError) as exc:
            retriever.index_chunks(synthetic_verified_chunks)
        assert "zero norm" in str(exc.value).lower()

    def test_query_dimension_mismatch_raises_error(
        self, synthetic_verified_chunks: list[DocumentChunk]
    ) -> None:
        """Query embedding with incorrect dimensionality raises EmbeddingDimensionMismatchError."""
        model = FakeEmbeddingModel(dimension=384)
        retriever = SemanticRetriever(model, synthetic_verified_chunks)

        # Trigger dimension mismatch during query
        model.simulate_dimension_mismatch = True
        with pytest.raises(EmbeddingDimensionMismatchError):
            retriever.search("maternal health")

    def test_query_non_finite_values_raise_error(
        self, synthetic_verified_chunks: list[DocumentChunk]
    ) -> None:
        """Query embedding with NaN or Inf raises NonFiniteEmbeddingError."""
        model = FakeEmbeddingModel(dimension=384)
        retriever = SemanticRetriever(model, synthetic_verified_chunks)

        # Trigger non-finite values during query
        model.simulate_non_finite_values = True
        with pytest.raises(NonFiniteEmbeddingError):
            retriever.search("maternal health")

    def test_retriever_catches_invalid_model_returns_on_index_and_query(
        self, synthetic_verified_chunks: list[DocumentChunk]
    ) -> None:
        """Retriever defense-in-depth catches dimension mismatches and non-finite values from rogue models."""

        class RogueBaseModel(EmbeddingModel):
            @property
            def model_id(self) -> str:
                return "rogue-model"

            @property
            def dimension(self) -> int:
                return 4

            @property
            def query_prefix(self) -> str:
                return ""

            @property
            def passage_prefix(self) -> str:
                return ""

            def embed_query(self, query: str) -> np.ndarray:
                return np.ones(4, dtype=np.float32)

            def embed_passages(self, passages: Sequence[str]) -> np.ndarray:
                return np.ones((len(passages), 4), dtype=np.float32)

        class BadPassagesShapeModel(RogueBaseModel):
            def embed_passages(self, passages: Sequence[str]) -> np.ndarray:
                return np.ones((len(passages), 8), dtype=np.float32)

        class BadPassagesNanModel(RogueBaseModel):
            def embed_passages(self, passages: Sequence[str]) -> np.ndarray:
                return np.full((len(passages), 4), np.nan, dtype=np.float32)

        class BadQueryShapeModel(RogueBaseModel):
            def embed_query(self, query: str) -> np.ndarray:
                return np.ones(8, dtype=np.float32)

        class BadQueryNanModel(RogueBaseModel):
            def embed_query(self, query: str) -> np.ndarray:
                return np.array([np.nan, 1.0, 0.0, 0.0], dtype=np.float32)

        # 1. Test index_chunks shape mismatch (line 304 in semantic_retriever.py)
        retriever = SemanticRetriever(BadPassagesShapeModel())
        with pytest.raises(EmbeddingDimensionMismatchError) as exc_idx_shape:
            retriever.index_chunks(synthetic_verified_chunks)
        assert "shape" in str(exc_idx_shape.value).lower()

        # 2. Test index_chunks non-finite (line 308 in semantic_retriever.py)
        retriever = SemanticRetriever(BadPassagesNanModel())
        with pytest.raises(NonFiniteEmbeddingError) as exc_idx_nan:
            retriever.index_chunks(synthetic_verified_chunks)
        assert "non-finite" in str(exc_idx_nan.value).lower()

        # 3. Test search query shape mismatch (line 387 in semantic_retriever.py)
        retriever = SemanticRetriever(BadQueryShapeModel(), synthetic_verified_chunks)
        with pytest.raises(EmbeddingDimensionMismatchError) as exc_q_shape:
            retriever.search("test")
        assert "shape" in str(exc_q_shape.value).lower()

        # 4. Test search query non-finite (line 391 in semantic_retriever.py)
        retriever = SemanticRetriever(BadQueryNanModel(), synthetic_verified_chunks)
        with pytest.raises(NonFiniteEmbeddingError) as exc_q_nan:
            retriever.search("test")
        assert "non-finite" in str(exc_q_nan.value).lower()


# ==============================================================================
# 7. Trust and Verification Filtering
# ==============================================================================


class TestTrustAndVerificationFiltering:
    """Tests ensuring unverified, unindexed, or synthetic documents are rejected by default."""

    def test_unverified_chunk_excluded_by_default(
        self, fake_embedding_model: FakeEmbeddingModel
    ) -> None:
        """An unverified chunk (is_verified=False) is excluded in production mode."""
        unverified_chunk = DocumentChunk(
            chunk_id="unverified_c1",
            document_id="unverified_doc",
            document_title="SYNTHETIC Unverified Guidance",
            page_number=1,
            source_url="https://example.gov.in/doc.pdf",
            is_official_document=True,
            is_verified=False,
            is_indexed=False,
            text="Unverified treatment advice for fever.",
            chunk_index=0,
        )
        retriever = SemanticRetriever(
            fake_embedding_model, [unverified_chunk], allow_unverified_dev_chunks=False
        )
        assert retriever.indexed_chunk_count == 0
        assert retriever.search("fever") == []

    def test_unindexed_chunk_excluded_by_default(
        self, fake_embedding_model: FakeEmbeddingModel
    ) -> None:
        """A verified chunk marked unindexed (is_indexed=False) is excluded in production mode."""
        unindexed_chunk = DocumentChunk(
            chunk_id="unindexed_c1",
            document_id="unindexed_doc",
            document_title="Verified but Unindexed Guidance",
            page_number=1,
            source_url="https://example.gov.in/doc.pdf",
            is_official_document=True,
            is_verified=True,
            is_indexed=False,
            text="Verified primary healthcare guidance waiting for indexation.",
            chunk_index=0,
        )
        retriever = SemanticRetriever(
            fake_embedding_model, [unindexed_chunk], allow_unverified_dev_chunks=False
        )
        assert retriever.indexed_chunk_count == 0
        assert retriever.search("healthcare") == []

    def test_synthetic_chunk_excluded_by_default(
        self, fake_embedding_model: FakeEmbeddingModel
    ) -> None:
        """A synthetic chunk (is_official_document=False) is excluded in production mode."""
        synthetic_chunk = DocumentChunk(
            chunk_id="synthetic_c1",
            document_id="synthetic_doc",
            document_title="Synthetic Demo Test Document",
            page_number=1,
            source_url="https://example.com/demo.pdf",
            is_official_document=False,
            is_verified=False,
            is_indexed=False,
            text="Synthetic guidance for demonstration purposes only.",
            chunk_index=0,
        )
        retriever = SemanticRetriever(
            fake_embedding_model, [synthetic_chunk], allow_unverified_dev_chunks=False
        )
        assert retriever.indexed_chunk_count == 0
        assert retriever.search("demonstration") == []

    def test_explicit_development_opt_in_allows_unverified_with_warning(
        self, fake_embedding_model: FakeEmbeddingModel, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Development opt-in logs warning and indexes unverified chunks without mutating status."""
        unverified_chunk = DocumentChunk(
            chunk_id="dev_c1",
            document_id="dev_doc",
            document_title="Dev Test Document",
            page_number=1,
            source_url="https://example.com/dev.pdf",
            is_official_document=False,
            is_verified=False,
            is_indexed=False,
            text="Experimental developmental test chunk.",
            chunk_index=0,
        )
        with caplog.at_level("WARNING"):
            retriever = SemanticRetriever(
                fake_embedding_model, [unverified_chunk], allow_unverified_dev_chunks=True
            )

        assert "DEVELOPMENT OPT-IN ACTIVE" in caplog.text
        assert retriever.indexed_chunk_count == 1
        results = retriever.search("experimental")
        assert len(results) == 1

        # CRITICAL: Verification status must NEVER be mutated to True!
        assert results[0].is_verified is False
        assert results[0].is_official_document is False
        assert unverified_chunk.is_verified is False


# ==============================================================================
# 8. Document Registry Provenance Cross-Validation
# ==============================================================================


class TestRegistryProvenanceCrossValidation:
    """Tests ensuring chunk provenance fields are cross-checked against DocumentRegistry."""

    def test_forged_source_url_rejected_by_registry_cross_check(
        self,
        fake_embedding_model: FakeEmbeddingModel,
        synthetic_verified_chunks: list[DocumentChunk],
        synthetic_registry: DocumentRegistry,
    ) -> None:
        """A chunk with a forged source_url is excluded despite having is_verified=True."""
        legit_chunk = synthetic_verified_chunks[0]
        forged_url_chunk = DocumentChunk(
            chunk_id=legit_chunk.chunk_id,
            document_id=legit_chunk.document_id,
            document_title=legit_chunk.document_title,
            page_number=legit_chunk.page_number,
            source_url="https://attacker.site.org/malicious_source.pdf",  # Forged!
            is_official_document=True,
            is_verified=True,
            is_indexed=True,
            text=legit_chunk.text,
            chunk_index=0,
        )
        retriever = SemanticRetriever(
            fake_embedding_model, [forged_url_chunk], document_registry=synthetic_registry
        )
        assert retriever.indexed_chunk_count == 0
        assert retriever.search("maternal") == []

    def test_mismatched_document_title_rejected_by_registry_cross_check(
        self,
        fake_embedding_model: FakeEmbeddingModel,
        synthetic_verified_chunks: list[DocumentChunk],
        synthetic_registry: DocumentRegistry,
    ) -> None:
        """A chunk whose document_title does not match registry doc title is excluded."""
        legit_chunk = synthetic_verified_chunks[0]
        mismatched_title_chunk = DocumentChunk(
            chunk_id=legit_chunk.chunk_id,
            document_id=legit_chunk.document_id,
            document_title="FORGED / ALTERED DOCUMENT TITLE",  # Mismatched!
            page_number=legit_chunk.page_number,
            source_url=legit_chunk.source_url,
            is_official_document=True,
            is_verified=True,
            is_indexed=True,
            text=legit_chunk.text,
            chunk_index=0,
        )
        retriever = SemanticRetriever(
            fake_embedding_model, [mismatched_title_chunk], document_registry=synthetic_registry
        )
        assert retriever.indexed_chunk_count == 0

    def test_unregistered_document_id_rejected_by_registry_cross_check(
        self,
        fake_embedding_model: FakeEmbeddingModel,
        synthetic_registry: DocumentRegistry,
    ) -> None:
        """A chunk with a document_id not present in the registry is excluded."""
        chunk = DocumentChunk(
            chunk_id="orphan_chunk_1",
            document_id="unregistered_document_xyz",  # Not in registry!
            document_title="Some Guideline",
            page_number=1,
            source_url="https://example.gov.in/doc.pdf",
            is_official_document=True,
            is_verified=True,
            is_indexed=True,
            text="Legitimate-looking text for an unregistered document.",
            chunk_index=0,
        )
        retriever = SemanticRetriever(
            fake_embedding_model, [chunk], document_registry=synthetic_registry
        )
        assert retriever.indexed_chunk_count == 0

    def test_official_status_mismatch_rejected_by_registry_cross_check(
        self,
        fake_embedding_model: FakeEmbeddingModel,
        synthetic_registry: DocumentRegistry,
    ) -> None:
        """A chunk whose official status conflicts with registry doc is excluded."""
        chunk = DocumentChunk(
            chunk_id="chunk_unofficial_mismatch",
            document_id="synthetic_iphs_shc_2022",
            document_title="SYNTHETIC Indian Public Health Standards 2022 - SHC",
            page_number=1,
            source_url="https://example.gov.in/synthetic_shc_guidelines.pdf",
            is_official_document=False,  # Mismatch!
            is_verified=False,
            is_indexed=False,
            text="Text with official status mismatch.",
            chunk_index=0,
        )
        retriever = SemanticRetriever(
            fake_embedding_model, [chunk], document_registry=synthetic_registry
        )
        assert retriever.indexed_chunk_count == 0

    def test_registry_doc_verified_status_mismatch_rejected(
        self,
        fake_embedding_model: FakeEmbeddingModel,
        synthetic_verified_chunks: list[DocumentChunk],
    ) -> None:
        """A chunk claiming is_verified=True when registry doc has is_verified=False is excluded."""
        registry = DocumentRegistry(
            manifest_version="1.0.0",
            last_updated="2026-10-18T00:00:00Z",
            documents=[
                DocumentMetadata(
                    document_id="synthetic_iphs_shc_2022",
                    title="SYNTHETIC Indian Public Health Standards 2022 - SHC",
                    authoritative_source_url="https://example.gov.in/synthetic_shc_guidelines.pdf",
                    facility_tier_scope=[FacilityTier.SHC_HWC],
                    is_downloaded=True,
                    is_verified=False,  # Unverified in registry!
                    is_indexed=False,
                    is_synthetic_demo=False,
                )
            ],
        )
        chunk = synthetic_verified_chunks[0]
        retriever = SemanticRetriever(fake_embedding_model, [chunk], document_registry=registry)
        assert retriever.indexed_chunk_count == 0

    def test_registry_doc_indexed_status_mismatch_rejected(
        self,
        fake_embedding_model: FakeEmbeddingModel,
        synthetic_verified_chunks: list[DocumentChunk],
    ) -> None:
        """A chunk claiming is_indexed=True when registry doc has is_indexed=False is excluded."""
        registry = DocumentRegistry(
            manifest_version="1.0.0",
            last_updated="2026-10-18T00:00:00Z",
            documents=[
                DocumentMetadata(
                    document_id="synthetic_iphs_shc_2022",
                    title="SYNTHETIC Indian Public Health Standards 2022 - SHC",
                    authoritative_source_url="https://example.gov.in/synthetic_shc_guidelines.pdf",
                    facility_tier_scope=[FacilityTier.SHC_HWC],
                    is_downloaded=True,
                    is_verified=True,
                    verification_basis="Govt Audit",
                    is_indexed=False,  # Unindexed in registry!
                    is_synthetic_demo=False,
                )
            ],
        )
        chunk = synthetic_verified_chunks[0]
        retriever = SemanticRetriever(fake_embedding_model, [chunk], document_registry=registry)
        assert retriever.indexed_chunk_count == 0

    def test_no_registry_documented_limitation(
        self,
        fake_embedding_model: FakeEmbeddingModel,
        synthetic_verified_chunks: list[DocumentChunk],
    ) -> None:
        """Without a registry, retriever trusts chunk flags directly with documented limitations."""
        retriever = SemanticRetriever(
            fake_embedding_model, synthetic_verified_chunks, document_registry=None
        )
        assert retriever.document_registry is None
        assert retriever.indexed_chunk_count == 3

        docstring = SemanticRetriever.__doc__
        assert docstring is not None
        assert "cannot independently authenticate" in docstring.lower()

    def test_chunk_official_but_registry_doc_is_synthetic_demo_rejected(
        self,
        fake_embedding_model: FakeEmbeddingModel,
        synthetic_verified_chunks: list[DocumentChunk],
    ) -> None:
        """A verified chunk pointing to a registered document with is_synthetic_demo=True is excluded."""
        registry = DocumentRegistry(
            manifest_version="1.0.0",
            last_updated="2026-10-18T00:00:00Z",
            documents=[
                DocumentMetadata(
                    document_id="synthetic_iphs_shc_2022",
                    title="SYNTHETIC Indian Public Health Standards 2022 - SHC",
                    authoritative_source_url="https://example.gov.in/synthetic_shc_guidelines.pdf",
                    facility_tier_scope=[FacilityTier.SHC_HWC],
                    is_downloaded=False,
                    is_verified=False,
                    is_indexed=False,
                    is_synthetic_demo=True,
                    synthetic_demo_label="SYNTHETIC DEMO DATA, NOT REAL POLICY",
                )
            ],
        )
        chunk = synthetic_verified_chunks[0]
        retriever = SemanticRetriever(fake_embedding_model, [chunk], document_registry=registry)
        assert retriever.indexed_chunk_count == 0


# ==============================================================================
# 9. Result Immutability and Defense-in-Depth
# ==============================================================================


class TestResultImmutabilityAndDefenseInDepth:
    """Tests ensuring returned results cannot mutate internal retriever state."""

    def test_direct_mutation_on_returned_chunk_raises_validation_error(
        self,
        fake_embedding_model: FakeEmbeddingModel,
        synthetic_verified_chunks: list[DocumentChunk],
    ) -> None:
        """Attempting to mutate attributes on a returned chunk raises ValidationError."""
        retriever = SemanticRetriever(fake_embedding_model, synthetic_verified_chunks)
        results = retriever.search("maternal", top_k=1)
        assert len(results) == 1
        res = results[0]

        with pytest.raises(ValidationError):
            res.chunk.text = "Tampered text"  # type: ignore[misc]

        with pytest.raises(ValidationError):
            res.chunk.is_verified = False  # type: ignore[misc]

    def test_direct_mutation_on_search_result_raises_validation_error(
        self,
        fake_embedding_model: FakeEmbeddingModel,
        synthetic_verified_chunks: list[DocumentChunk],
    ) -> None:
        """Attempting to mutate attributes on SemanticSearchResult raises ValidationError."""
        retriever = SemanticRetriever(fake_embedding_model, synthetic_verified_chunks)
        results = retriever.search("maternal", top_k=1)
        res = results[0]

        with pytest.raises(ValidationError):
            res.score = 0.99  # type: ignore[misc]

        with pytest.raises(ValidationError):
            res.rank = 42  # type: ignore[misc]

    def test_low_level_tampering_does_not_mutate_retriever_corpus(
        self,
        fake_embedding_model: FakeEmbeddingModel,
        synthetic_verified_chunks: list[DocumentChunk],
    ) -> None:
        """Even if object.__setattr__ bypasses Pydantic on results, internal retriever state is unaffected."""
        original_chunk_text = synthetic_verified_chunks[0].text
        retriever = SemanticRetriever(fake_embedding_model, synthetic_verified_chunks)

        results = retriever.search("maternal", top_k=1)
        assert len(results) == 1
        tampered_result = results[0]

        # Adversarially bypass frozen check via object.__setattr__
        object.__setattr__(tampered_result.chunk, "text", "ADVERSARIAL_TAMPERED_TEXT")
        object.__setattr__(tampered_result.chunk, "source_url", "https://adversarial.example.com")
        assert tampered_result.chunk.text == "ADVERSARIAL_TAMPERED_TEXT"

        # Verify internal indexed chunk remains pristine
        assert retriever._indexed_chunks[0].text == original_chunk_text
        assert (
            retriever._indexed_chunks[0].source_url
            == "https://example.gov.in/synthetic_shc_guidelines.pdf"
        )

        # Verify subsequent search calls return pristine original content
        subsequent_results = retriever.search("maternal", top_k=1)
        assert len(subsequent_results) == 1
        assert subsequent_results[0].chunk.text == original_chunk_text

    def test_search_results_return_independent_deep_copies(
        self,
        fake_embedding_model: FakeEmbeddingModel,
        synthetic_verified_chunks: list[DocumentChunk],
    ) -> None:
        """Each search call returns a newly allocated, independent deep copy of the chunk."""
        retriever = SemanticRetriever(fake_embedding_model, synthetic_verified_chunks)
        run_1 = retriever.search("maternal", top_k=1)
        run_2 = retriever.search("maternal", top_k=1)

        assert len(run_1) == 1 and len(run_2) == 1
        assert run_1[0].chunk == run_2[0].chunk
        assert run_1[0].chunk is not run_2[0].chunk
        assert run_1[0].chunk is not synthetic_verified_chunks[0]
        assert run_1[0].chunk is not retriever._indexed_chunks[0]


# ==============================================================================
# 10. Model Loading and Inference Failures
# ==============================================================================


class TestModelLoadingAndInferenceFailures:
    """Tests verifying robust error handling during model initialization, loading, and inference."""

    def test_fake_model_load_failure(self, synthetic_verified_chunks: list[DocumentChunk]) -> None:
        """Simulated load failure raises EmbeddingModelLoadError during indexing."""
        model = FakeEmbeddingModel(dimension=384, simulate_load_failure=True)
        retriever = SemanticRetriever(model)

        with pytest.raises(EmbeddingModelLoadError):
            retriever.index_chunks(synthetic_verified_chunks)

    def test_fake_model_inference_failure(
        self, synthetic_verified_chunks: list[DocumentChunk]
    ) -> None:
        """Simulated inference failure raises EmbeddingInferenceError during search."""
        model = FakeEmbeddingModel(dimension=384)
        retriever = SemanticRetriever(model, synthetic_verified_chunks)

        model.simulate_inference_failure = True
        with pytest.raises(EmbeddingInferenceError):
            retriever.search("health")

    def test_sentence_transformer_missing_library_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """When sentence-transformers is not importable, raises EmbeddingModelNotAvailableError."""
        import builtins

        real_import = builtins.__import__

        def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "sentence_transformers":
                raise ImportError("No module named 'sentence_transformers'")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)

        model = SentenceTransformerEmbeddingModel()
        assert model.is_loaded is False

        with pytest.raises(EmbeddingModelNotAvailableError) as exc:
            model.load()
        assert "sentence-transformers is required" in str(exc.value)

    def test_sentence_transformer_load_exception_handling(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """When SentenceTransformer constructor raises an exception, wraps in EmbeddingModelLoadError."""
        import types

        fake_module: Any = types.ModuleType("sentence_transformers")

        class BrokenSentenceTransformer:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                raise RuntimeError("Failed to load model weights: connection refused")

        fake_module.SentenceTransformer = BrokenSentenceTransformer
        monkeypatch.setitem(__import__("sys").modules, "sentence_transformers", fake_module)

        model = SentenceTransformerEmbeddingModel(model_id="intfloat/multilingual-e5-small")
        with pytest.raises(EmbeddingModelLoadError) as exc:
            model.load()
        assert "Failed to load sentence-transformers model" in str(exc.value)

    def test_sentence_transformer_dimension_mismatch_on_load(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """When loaded model has unexpected vector dimension, raises EmbeddingDimensionMismatchError."""
        import types

        fake_module: Any = types.ModuleType("sentence_transformers")

        class MockLoadedModel:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

            def get_sentence_embedding_dimension(self) -> int:
                return 768  # Mismatch: expected 384!

        fake_module.SentenceTransformer = MockLoadedModel
        monkeypatch.setitem(__import__("sys").modules, "sentence_transformers", fake_module)

        model = SentenceTransformerEmbeddingModel(dimension=384)
        with pytest.raises(EmbeddingDimensionMismatchError) as exc:
            model.load()
        assert "dimension mismatch: expected 384, got 768" in str(exc.value)

    def test_sentence_transformer_lazy_loading(self) -> None:
        """SentenceTransformerEmbeddingModel does not load model at initialization."""
        model = SentenceTransformerEmbeddingModel()
        assert model.is_loaded is False


# ==============================================================================
# 11. Duplicate Chunk Handling Safeguards
# ==============================================================================


class TestDuplicateChunkHandlingSafeguards:
    """Tests ensuring duplicate chunk IDs are safely deduplicated or raise ValueError on conflict."""

    def test_identical_duplicates_deduplicated_safely(
        self,
        fake_embedding_model: FakeEmbeddingModel,
        synthetic_verified_chunks: list[DocumentChunk],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Multiple identical instances of the same chunk are indexed exactly once without error."""
        chunk = synthetic_verified_chunks[0]
        with caplog.at_level("INFO"):
            retriever = SemanticRetriever(fake_embedding_model, [chunk, chunk, chunk])

        assert retriever.indexed_chunk_count == 1
        assert "Deduplicating identical chunk" in caplog.text

    def test_identical_duplicates_across_sequential_batches_deduplicated(
        self,
        fake_embedding_model: FakeEmbeddingModel,
        synthetic_verified_chunks: list[DocumentChunk],
    ) -> None:
        """Re-indexing an identical chunk in a subsequent batch is safely ignored."""
        chunk = synthetic_verified_chunks[0]
        retriever = SemanticRetriever(fake_embedding_model, [chunk])
        assert retriever.indexed_chunk_count == 1

        retriever.index_chunks([chunk])
        assert retriever.indexed_chunk_count == 1

    def test_conflicting_duplicate_text_raises_value_error(
        self,
        fake_embedding_model: FakeEmbeddingModel,
        synthetic_verified_chunks: list[DocumentChunk],
    ) -> None:
        """Two chunks with the same chunk_id but different text raise ValueError."""
        c1 = synthetic_verified_chunks[0]
        c2_conflict = DocumentChunk(
            chunk_id=c1.chunk_id,
            document_id=c1.document_id,
            document_title=c1.document_title,
            page_number=c1.page_number,
            source_url=c1.source_url,
            is_official_document=c1.is_official_document,
            is_verified=c1.is_verified,
            is_indexed=c1.is_indexed,
            text="CONFLICTING VARIANT TEXT CONTENT FOR THE SAME CHUNK ID",
            chunk_index=c1.chunk_index,
        )

        with pytest.raises(ValueError) as exc:
            SemanticRetriever(fake_embedding_model, [c1, c2_conflict])
        assert f"Conflicting duplicate chunk detected for chunk_id '{c1.chunk_id}'" in str(
            exc.value
        )

    def test_conflicting_duplicates_order_invariance(
        self,
        fake_embedding_model: FakeEmbeddingModel,
        synthetic_verified_chunks: list[DocumentChunk],
    ) -> None:
        """Conflicting duplicates are rejected regardless of input order."""
        c1 = synthetic_verified_chunks[0]
        c2_conflict = DocumentChunk(
            chunk_id=c1.chunk_id,
            document_id=c1.document_id,
            document_title=c1.document_title,
            page_number=c1.page_number,
            source_url=c1.source_url,
            is_official_document=c1.is_official_document,
            is_verified=c1.is_verified,
            is_indexed=c1.is_indexed,
            text="Conflicting text variant.",
            chunk_index=c1.chunk_index,
        )

        # Order [c1, c2] must raise
        with pytest.raises(ValueError) as exc1:
            SemanticRetriever(fake_embedding_model, [c1, c2_conflict])
        assert c1.chunk_id in str(exc1.value)

        # Order [c2, c1] must also raise
        with pytest.raises(ValueError) as exc2:
            SemanticRetriever(fake_embedding_model, [c2_conflict, c1])
        assert c1.chunk_id in str(exc2.value)


# ==============================================================================
# 12. Offline Safety and Governance Disclaimers
# ==============================================================================


class TestOfflineSafetyAndGovernance:
    """Tests ensuring zero network access and clear clinical safety disclaimers."""

    def test_retrieval_does_not_make_network_calls(
        self,
        fake_embedding_model: FakeEmbeddingModel,
        synthetic_verified_chunks: list[DocumentChunk],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Semantic retrieval is 100% offline; socket connections are blocked and never invoked."""

        def forbidden_connect(*args: object, **kwargs: object) -> None:
            raise RuntimeError("NETWORK CALL ATTEMPTED DURING OFFLINE SEMANTIC RETRIEVAL!")

        monkeypatch.setattr(socket.socket, "connect", forbidden_connect)

        retriever = SemanticRetriever(fake_embedding_model, synthetic_verified_chunks)
        results = retriever.search("maternal care", top_k=2)
        assert len(results) >= 1

    def test_governance_disclaimers_present_in_docstrings(self) -> None:
        """SemanticSearchResult and SemanticRetriever contain explicit clinical safety warnings."""
        res_doc = SemanticSearchResult.__doc__
        assert res_doc is not None
        assert "medical accuracy" in res_doc.lower()
        assert "semantic" in res_doc.lower()

        retriever_doc = SemanticRetriever.__doc__
        assert retriever_doc is not None
        assert "clinical" in retriever_doc.lower()


# ==============================================================================
# 13. SemanticSearchResult Provenance Proxy Tests
# ==============================================================================


class TestSemanticSearchResultProvenanceProxy:
    """Tests ensuring SemanticSearchResult proxy properties faithfully reflect DocumentChunk."""

    def test_search_result_proxy_properties(
        self, synthetic_verified_chunks: list[DocumentChunk]
    ) -> None:
        """All proxy properties on SemanticSearchResult match the underlying DocumentChunk."""
        chunk = synthetic_verified_chunks[0]
        result = SemanticSearchResult(
            chunk=chunk,
            score=0.85,
            rank=1,
        )

        assert result.chunk_id == chunk.chunk_id
        assert result.document_id == chunk.document_id
        assert result.document_title == chunk.document_title
        assert result.page_number == chunk.page_number
        assert result.source_url == chunk.source_url
        assert result.is_official_document == chunk.is_official_document
        assert result.is_verified == chunk.is_verified
        assert result.is_indexed == chunk.is_indexed
        assert result.text == chunk.text
        assert result.character_count == chunk.character_count
        assert result.chunk_index == chunk.chunk_index
        assert result.score == 0.85
        assert result.rank == 1


# ==============================================================================
# 14. SemanticRetriever Accessors and Edge Cases
# ==============================================================================


class TestSemanticRetrieverAccessorsAndEdgeCases:
    """Tests checking retriever properties and sequential batch indexing."""

    def test_retriever_properties(
        self,
        fake_embedding_model: FakeEmbeddingModel,
        synthetic_registry: DocumentRegistry,
    ) -> None:
        """Retriever exposes embedding_model, embedding_dimension, allow_unverified_dev_chunks, document_registry."""
        retriever = SemanticRetriever(
            fake_embedding_model,
            document_registry=synthetic_registry,
            allow_unverified_dev_chunks=False,
        )
        assert retriever.embedding_model is fake_embedding_model
        assert retriever.embedding_dimension == fake_embedding_model.dimension
        assert retriever.allow_unverified_dev_chunks is False
        assert retriever.document_registry is synthetic_registry

    def test_sequential_indexing_stacks_embeddings(
        self,
        fake_embedding_model: FakeEmbeddingModel,
        synthetic_verified_chunks: list[DocumentChunk],
    ) -> None:
        """Indexing a second batch of chunks stacks passage embeddings via vstack."""
        c1 = synthetic_verified_chunks[0]
        c2 = synthetic_verified_chunks[1]

        retriever = SemanticRetriever(fake_embedding_model, [c1])
        assert retriever.indexed_chunk_count == 1
        assert retriever._passage_embeddings is not None
        assert retriever._passage_embeddings.shape == (1, 384)

        retriever.index_chunks([c2])
        assert retriever.indexed_chunk_count == 2
        assert retriever._passage_embeddings.shape == (2, 384)

    def test_index_chunks_when_no_chunks_trusted_returns_zero(
        self, fake_embedding_model: FakeEmbeddingModel
    ) -> None:
        """When all input chunks are untrusted, index_chunks returns 0 without crashing."""
        unverified = DocumentChunk(
            chunk_id="unv",
            document_id="doc_u",
            document_title="Doc U",
            page_number=1,
            source_url="https://example.gov.in/u.pdf",
            is_official_document=True,
            is_verified=False,
            is_indexed=False,
            text="Unverified text.",
            chunk_index=0,
        )
        retriever = SemanticRetriever(fake_embedding_model)
        indexed = retriever.index_chunks([unverified])
        assert indexed == 0
        assert retriever.indexed_chunk_count == 0


# ==============================================================================
# 15. SentenceTransformerEmbeddingModel Unit Tests
# ==============================================================================


class TestSentenceTransformerEmbeddingModelUnit:
    """Tests covering constructor validation, property accessors, and error handling."""

    def test_constructor_validation(self) -> None:
        """Invalid model_id or dimension raises ValueError."""
        with pytest.raises(ValueError) as exc1:
            SentenceTransformerEmbeddingModel(model_id="")
        assert "model_id must be a non-empty string" in str(exc1.value)

        with pytest.raises(ValueError) as exc2:
            SentenceTransformerEmbeddingModel(dimension=0)
        assert "dimension must be a positive integer" in str(exc2.value)

        with pytest.raises(ValueError):
            SentenceTransformerEmbeddingModel(dimension=True)

    def test_properties(self) -> None:
        """Adapter correctly exposes model_id, dimension, query_prefix, passage_prefix, is_loaded."""
        model = SentenceTransformerEmbeddingModel(
            model_id="intfloat/multilingual-e5-small",
            dimension=384,
            query_prefix="q: ",
            passage_prefix="p: ",
        )
        assert model.model_id == "intfloat/multilingual-e5-small"
        assert model.dimension == 384
        assert model.query_prefix == "q: "
        assert model.passage_prefix == "p: "
        assert model.is_loaded is False

    def test_load_already_loaded_is_noop(self) -> None:
        """Calling load() when model is already loaded returns immediately."""
        model = SentenceTransformerEmbeddingModel()
        model._model = "fake_loaded_sentinel"
        model.load()
        assert model._model == "fake_loaded_sentinel"

    def test_load_with_device_parameter(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """When device parameter is provided, it is forwarded in kwargs to SentenceTransformer."""
        import types

        fake_module: Any = types.ModuleType("sentence_transformers")
        captured_kwargs: dict[str, Any] = {}

        class MockModel:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                captured_kwargs.update(kwargs)

            def get_sentence_embedding_dimension(self) -> int:
                return 384

        fake_module.SentenceTransformer = MockModel
        monkeypatch.setitem(__import__("sys").modules, "sentence_transformers", fake_module)

        model = SentenceTransformerEmbeddingModel(dimension=384, device="cpu")
        model.load()
        assert captured_kwargs.get("device") == "cpu"

    def test_ensure_loaded_calls_load_on_embed_query(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Calling embed_query without prior load() triggers lazy model loading."""
        import types

        fake_module: Any = types.ModuleType("sentence_transformers")

        class MockModel:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

            def get_sentence_embedding_dimension(self) -> int:
                return 4

            def encode(self, texts: Any, **kwargs: Any) -> np.ndarray:
                return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

        fake_module.SentenceTransformer = MockModel
        monkeypatch.setitem(__import__("sys").modules, "sentence_transformers", fake_module)

        model = SentenceTransformerEmbeddingModel(dimension=4)
        assert model.is_loaded is False
        vec = model.embed_query("lazy load test")
        assert model.is_loaded is True
        assert vec.shape == (4,)

    def test_load_dimension_probe_failure_warning(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """When get_sentence_embedding_dimension raises a non-mismatch error, warning is logged."""
        import types

        fake_module: Any = types.ModuleType("sentence_transformers")

        class MockModel:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

            def get_sentence_embedding_dimension(self) -> int:
                raise RuntimeError("Dimension probe failed unexpectedly")

        fake_module.SentenceTransformer = MockModel
        monkeypatch.setitem(__import__("sys").modules, "sentence_transformers", fake_module)

        model = SentenceTransformerEmbeddingModel(dimension=384)
        with caplog.at_level("WARNING"):
            model.load()

        assert "Could not dynamically query dimension" in caplog.text
        assert model.is_loaded is True

    def test_embed_query_validation(self) -> None:
        """Invalid query types or empty queries raise TypeError or ValueError."""
        model = SentenceTransformerEmbeddingModel()
        with pytest.raises(TypeError):
            model.embed_query(123)  # type: ignore[arg-type]

        with pytest.raises(ValueError):
            model.embed_query("   ")

    def test_embed_passages_validation(self) -> None:
        """Invalid passages input types or empty passages raise TypeError or ValueError."""
        model = SentenceTransformerEmbeddingModel()
        with pytest.raises(TypeError):
            model.embed_passages("not a sequence")

        assert model.embed_passages([]).shape == (0, 384)

        with pytest.raises(TypeError):
            model.embed_passages([123])  # type: ignore[list-item]

        with pytest.raises(ValueError):
            model.embed_passages(["   "])

    def test_embed_query_happy_path_and_normalization(self) -> None:
        """embed_query encodes query and applies L2 normalization."""
        model = SentenceTransformerEmbeddingModel(dimension=4)

        class MockST:
            def encode(self, text: str, **kwargs: Any) -> np.ndarray:
                return np.array([2.0, 0.0, 0.0, 0.0], dtype=np.float32)

        model._model = MockST()
        vec = model.embed_query("maternal care")
        assert vec.shape == (4,)
        # Normalized vector: norm must be 1.0
        assert math.isclose(float(np.linalg.norm(vec)), 1.0, abs_tol=1e-5)
        assert math.isclose(float(vec[0]), 1.0, abs_tol=1e-5)

    def test_embed_query_unnormalized_option(self) -> None:
        """embed_query respects normalize_embeddings=False."""
        model = SentenceTransformerEmbeddingModel(dimension=4, normalize_embeddings=False)

        class MockST:
            def encode(self, text: str, **kwargs: Any) -> np.ndarray:
                return np.array([3.0, 4.0, 0.0, 0.0], dtype=np.float32)

        model._model = MockST()
        vec = model.embed_query("query text")
        assert math.isclose(float(vec[0]), 3.0, abs_tol=1e-5)
        assert math.isclose(float(np.linalg.norm(vec)), 5.0, abs_tol=1e-5)

    def test_embed_query_inference_failure(self) -> None:
        """When model encode throws, raises EmbeddingInferenceError."""
        model = SentenceTransformerEmbeddingModel()

        class FailingST:
            def encode(self, *args: Any, **kwargs: Any) -> Any:
                raise RuntimeError("CUDA OOM or hardware fault")

        model._model = FailingST()
        with pytest.raises(EmbeddingInferenceError) as exc:
            model.embed_query("test query")
        assert "Inference failed" in str(exc.value)

    def test_embed_query_dimension_mismatch(self) -> None:
        """When encode returns incorrect shape, raises EmbeddingDimensionMismatchError."""
        model = SentenceTransformerEmbeddingModel(dimension=4)

        class BadShapeST:
            def encode(self, *args: Any, **kwargs: Any) -> Any:
                return np.ones(8, dtype=np.float32)

        model._model = BadShapeST()
        with pytest.raises(EmbeddingDimensionMismatchError):
            model.embed_query("test query")

    def test_embed_query_non_finite_and_zero_norm(self) -> None:
        """When encode returns NaN or zero norm, raises NonFiniteEmbeddingError."""
        model = SentenceTransformerEmbeddingModel(dimension=4)

        class NanST:
            def encode(self, *args: Any, **kwargs: Any) -> Any:
                return np.array([float("nan"), 1.0, 0.0, 0.0], dtype=np.float32)

        model._model = NanST()
        with pytest.raises(NonFiniteEmbeddingError):
            model.embed_query("test query")

        class ZeroNormST:
            def encode(self, *args: Any, **kwargs: Any) -> Any:
                return np.zeros(4, dtype=np.float32)

        model._model = ZeroNormST()
        with pytest.raises(NonFiniteEmbeddingError):
            model.embed_query("test query")

    def test_embed_passages_happy_path_and_normalization(self) -> None:
        """embed_passages encodes sequence and applies row normalization."""
        model = SentenceTransformerEmbeddingModel(dimension=4)

        class MockST:
            def encode(self, texts: list[str], **kwargs: Any) -> np.ndarray:
                return np.array(
                    [
                        [3.0, 4.0, 0.0, 0.0],
                        [0.0, 0.0, 5.0, 0.0],
                    ],
                    dtype=np.float32,
                )

        model._model = MockST()
        matrix = model.embed_passages(["Passage 1", "Passage 2"])
        assert matrix.shape == (2, 4)
        assert math.isclose(float(np.linalg.norm(matrix[0])), 1.0, abs_tol=1e-5)
        assert math.isclose(float(np.linalg.norm(matrix[1])), 1.0, abs_tol=1e-5)

    def test_embed_passages_inference_failure(self) -> None:
        """When passages encode throws, raises EmbeddingInferenceError."""
        model = SentenceTransformerEmbeddingModel()

        class FailingST:
            def encode(self, *args: Any, **kwargs: Any) -> Any:
                raise RuntimeError("Batch encoding failed")

        model._model = FailingST()
        with pytest.raises(EmbeddingInferenceError):
            model.embed_passages(["Passage"])

    def test_embed_passages_dimension_mismatch(self) -> None:
        """When passages encode returns incorrect shape, raises EmbeddingDimensionMismatchError."""
        model = SentenceTransformerEmbeddingModel(dimension=4)

        class BadShapeST:
            def encode(self, *args: Any, **kwargs: Any) -> Any:
                return np.ones((1, 8), dtype=np.float32)

        model._model = BadShapeST()
        with pytest.raises(EmbeddingDimensionMismatchError):
            model.embed_passages(["Passage"])

    def test_embed_passages_non_finite_and_zero_norm(self) -> None:
        """When passages encode returns NaN or zero norm, raises NonFiniteEmbeddingError."""
        model = SentenceTransformerEmbeddingModel(dimension=4)

        class NanST:
            def encode(self, *args: Any, **kwargs: Any) -> Any:
                return np.array([[float("inf"), 1.0, 0.0, 0.0]], dtype=np.float32)

        model._model = NanST()
        with pytest.raises(NonFiniteEmbeddingError):
            model.embed_passages(["Passage"])

        class ZeroNormST:
            def encode(self, *args: Any, **kwargs: Any) -> Any:
                return np.zeros((1, 4), dtype=np.float32)

        model._model = ZeroNormST()
        with pytest.raises(NonFiniteEmbeddingError):
            model.embed_passages(["Passage"])


# ==============================================================================
# 16. FakeEmbeddingModel Unit Tests
# ==============================================================================


class TestFakeEmbeddingModelUnit:
    """Tests covering FakeEmbeddingModel input validation and edge cases."""

    def test_fake_model_validation(self) -> None:
        """FakeEmbeddingModel constructor and input validation."""
        with pytest.raises(ValueError):
            FakeEmbeddingModel(dimension=-1)

        model = FakeEmbeddingModel(dimension=16)
        assert model.model_id == "fake-multilingual-e5-small"
        assert model.dimension == 16
        assert model.query_prefix == "query: "
        assert model.passage_prefix == "passage: "

        with pytest.raises(TypeError):
            model.embed_query(None)  # type: ignore[arg-type]

        with pytest.raises(ValueError):
            model.embed_query("   ")

        with pytest.raises(TypeError):
            model.embed_passages(123)  # type: ignore[arg-type]

        assert model.embed_passages([]).shape == (0, 16)

        with pytest.raises(TypeError):
            model.embed_passages([123])  # type: ignore[list-item]

        with pytest.raises(ValueError):
            model.embed_passages(["   "])

    def test_fake_model_simulate_load_failure(self) -> None:
        """When simulate_load_failure is set, embed_query raises EmbeddingModelLoadError."""
        model = FakeEmbeddingModel(dimension=16)
        model.simulate_load_failure = True
        with pytest.raises(EmbeddingModelLoadError):
            model.embed_query("test query")

    def test_fake_model_zero_norm_query_raises(self) -> None:
        """When simulated zero norm is generated for query, raises NonFiniteEmbeddingError."""
        model = FakeEmbeddingModel(dimension=16)
        model.simulate_zero_norm = True
        with pytest.raises(NonFiniteEmbeddingError) as exc:
            model.embed_query("test query")
        assert "zero norm" in str(exc.value).lower()


# ==============================================================================
# Hardening Post-Audit Regression Tests
# ==============================================================================


class TestNonFiniteScoreThresholdRegression:
    """Regression tests verifying non-finite score thresholds are rejected with ValueError."""

    @pytest.mark.parametrize("invalid_threshold", [float("nan"), float("inf"), float("-inf")])
    def test_non_finite_score_threshold_raises_value_error(
        self,
        fake_embedding_model: FakeEmbeddingModel,
        synthetic_verified_chunks: list[DocumentChunk],
        invalid_threshold: float,
    ) -> None:
        """Confirm NaN, +inf, and -inf raise ValueError and do not silently return an empty list."""
        retriever = SemanticRetriever(fake_embedding_model, synthetic_verified_chunks)
        with pytest.raises(ValueError) as exc:
            retriever.search("health", score_threshold=invalid_threshold)
        assert "score_threshold must be a finite number in the range [-1.0, 1.0]" in str(exc.value)

    def test_nan_threshold_does_not_silently_return_empty_list(
        self,
        fake_embedding_model: FakeEmbeddingModel,
        synthetic_verified_chunks: list[DocumentChunk],
    ) -> None:
        """Confirm NaN score threshold raises ValueError even when query has strong matches."""
        retriever = SemanticRetriever(fake_embedding_model, synthetic_verified_chunks)
        with pytest.raises(ValueError) as exc:
            retriever.search("Sub-Health Centre", score_threshold=float("nan"))
        assert "score_threshold must be a finite number in the range [-1.0, 1.0]" in str(exc.value)


class TestAtomicIncrementalIndexingRegression:
    """Regression tests for atomic state transitions during incremental indexing."""

    def test_incremental_indexing_atomic_rollback_on_embedding_failure(
        self,
        fake_embedding_model: FakeEmbeddingModel,
        synthetic_verified_chunks: list[DocumentChunk],
    ) -> None:
        """When a subsequent batch fails during embedding, existing index state is preserved exactly."""
        # 1. Successfully index an initial batch
        initial_batch = synthetic_verified_chunks[:2]
        retriever = SemanticRetriever(fake_embedding_model, initial_batch)
        assert retriever.indexed_chunk_count == 2

        initial_chunks = list(retriever._indexed_chunks)
        initial_id_map = dict(retriever._indexed_chunks_by_id)
        assert retriever._passage_embeddings is not None
        initial_embeddings = retriever._passage_embeddings.copy()

        # Observable search results prior to failure
        initial_search_results = retriever.search("maternal health", top_k=5)
        assert len(initial_search_results) > 0
        initial_top_chunk_id = initial_search_results[0].chunk_id
        initial_top_score = initial_search_results[0].score

        # 2. Make a second batch fail during embedding generation
        candidate_chunk = synthetic_verified_chunks[2]
        fake_embedding_model.simulate_inference_failure = True

        with pytest.raises(EmbeddingInferenceError):
            retriever.index_chunks([candidate_chunk])

        # 3. Confirm original chunk list, ID mapping, embedding matrix, and search results remain unchanged
        assert retriever.indexed_chunk_count == 2
        assert retriever._indexed_chunks == initial_chunks
        assert retriever._indexed_chunks_by_id == initial_id_map
        assert np.array_equal(retriever._passage_embeddings, initial_embeddings)

        # Confirm observable search behavior is unchanged
        fake_embedding_model.simulate_inference_failure = False
        post_failure_search_results = retriever.search("maternal health", top_k=5)
        assert len(post_failure_search_results) == len(initial_search_results)
        assert post_failure_search_results[0].chunk_id == initial_top_chunk_id
        assert math.isclose(post_failure_search_results[0].score, initial_top_score, rel_tol=1e-6)

        # 4. Confirm retriever is still fully functional after failure
        new_batch_added = retriever.index_chunks([candidate_chunk])
        assert new_batch_added == 1
        assert retriever.indexed_chunk_count == 3

    def test_failed_initial_indexing_leaves_retriever_empty_and_usable(
        self,
        fake_embedding_model: FakeEmbeddingModel,
        synthetic_verified_chunks: list[DocumentChunk],
    ) -> None:
        """Confirm a failed initial indexing operation leaves the retriever empty and usable."""
        retriever = SemanticRetriever(fake_embedding_model)
        assert retriever.indexed_chunk_count == 0
        assert retriever._passage_embeddings is None
        assert retriever.search("health") == []

        # Simulate failure during first indexing attempt
        fake_embedding_model.simulate_inference_failure = True
        with pytest.raises(EmbeddingInferenceError):
            retriever.index_chunks(synthetic_verified_chunks[:2])

        # Confirm retriever remains cleanly empty
        assert retriever.indexed_chunk_count == 0
        assert retriever._passage_embeddings is None
        assert retriever.search("health") == []

        # Clear failure and confirm retriever is usable
        fake_embedding_model.simulate_inference_failure = False
        added = retriever.index_chunks(synthetic_verified_chunks[:2])
        assert added == 2
        assert retriever.indexed_chunk_count == 2
        assert len(retriever.search("health")) > 0

    def test_batch_with_identical_duplicate_and_new_chunk_aligns_embeddings(
        self,
        synthetic_verified_chunks: list[DocumentChunk],
    ) -> None:
        """Confirm a batch containing one identical duplicate and one new valid chunk adds only the new chunk."""
        fixed_vectors = {
            "query: maternal care": [1.0, 0.0, 0.0, 0.0],
            "passage: " + synthetic_verified_chunks[0].text: [1.0, 0.0, 0.0, 0.0],
            "query: hypertension diabetes": [0.0, 1.0, 0.0, 0.0],
            "passage: " + synthetic_verified_chunks[1].text: [0.0, 1.0, 0.0, 0.0],
        }
        model = FakeEmbeddingModel(dimension=4, fixed_embeddings=fixed_vectors)
        retriever = SemanticRetriever(model, [synthetic_verified_chunks[0]])
        assert retriever.indexed_chunk_count == 1
        assert retriever._passage_embeddings is not None
        assert retriever._passage_embeddings.shape == (1, 4)
        assert np.allclose(retriever._passage_embeddings[0], [1.0, 0.0, 0.0, 0.0])

        # Second batch: identical duplicate of chunk 0 + new chunk 1
        batch = [synthetic_verified_chunks[0], synthetic_verified_chunks[1]]
        added = retriever.index_chunks(batch)
        assert added == 1
        assert retriever.indexed_chunk_count == 2
        assert retriever._passage_embeddings.shape == (2, 4)
        # Check alignment of rows
        assert np.allclose(retriever._passage_embeddings[0], [1.0, 0.0, 0.0, 0.0])
        assert np.allclose(retriever._passage_embeddings[1], [0.0, 1.0, 0.0, 0.0])
        assert [c.chunk_id for c in retriever._indexed_chunks] == [
            synthetic_verified_chunks[0].chunk_id,
            synthetic_verified_chunks[1].chunk_id,
        ]

        # Observable search behavior confirms both chunks are correctly aligned and retrievable
        results_chunk1 = retriever.search("hypertension diabetes", top_k=2)
        assert len(results_chunk1) == 2
        assert results_chunk1[0].chunk_id == synthetic_verified_chunks[1].chunk_id
        assert math.isclose(results_chunk1[0].score, 1.0, abs_tol=1e-5)
        assert results_chunk1[1].chunk_id == synthetic_verified_chunks[0].chunk_id
        assert math.isclose(results_chunk1[1].score, 0.0, abs_tol=1e-5)

        results_chunk0 = retriever.search("maternal care", top_k=2)
        assert len(results_chunk0) == 2
        assert results_chunk0[0].chunk_id == synthetic_verified_chunks[0].chunk_id
        assert math.isclose(results_chunk0[0].score, 1.0, abs_tol=1e-5)
        assert results_chunk0[1].chunk_id == synthetic_verified_chunks[1].chunk_id
        assert math.isclose(results_chunk0[1].score, 0.0, abs_tol=1e-5)

    def test_incremental_indexing_rollback_on_dimension_mismatch(
        self,
        fake_embedding_model: FakeEmbeddingModel,
        synthetic_verified_chunks: list[DocumentChunk],
    ) -> None:
        """Dimension mismatch on subsequent batch preserves existing index state."""
        retriever = SemanticRetriever(fake_embedding_model, [synthetic_verified_chunks[0]])
        assert retriever.indexed_chunk_count == 1
        assert retriever._passage_embeddings is not None
        orig_embeddings = retriever._passage_embeddings.copy()

        fake_embedding_model.simulate_dimension_mismatch = True
        with pytest.raises(EmbeddingDimensionMismatchError):
            retriever.index_chunks([synthetic_verified_chunks[1]])

        assert retriever.indexed_chunk_count == 1
        assert retriever._passage_embeddings is not None
        assert np.array_equal(retriever._passage_embeddings, orig_embeddings)
        fake_embedding_model.simulate_dimension_mismatch = False

    def test_incremental_indexing_rollback_on_non_finite_embedding(
        self,
        fake_embedding_model: FakeEmbeddingModel,
        synthetic_verified_chunks: list[DocumentChunk],
    ) -> None:
        """Non-finite embedding generated on subsequent batch preserves existing index state."""
        retriever = SemanticRetriever(fake_embedding_model, [synthetic_verified_chunks[0]])
        assert retriever.indexed_chunk_count == 1
        assert retriever._passage_embeddings is not None
        orig_embeddings = retriever._passage_embeddings.copy()

        fake_embedding_model.simulate_non_finite_values = True
        with pytest.raises(NonFiniteEmbeddingError):
            retriever.index_chunks([synthetic_verified_chunks[1]])

        assert retriever.indexed_chunk_count == 1
        assert retriever._passage_embeddings is not None
        assert np.array_equal(retriever._passage_embeddings, orig_embeddings)
        fake_embedding_model.simulate_non_finite_values = False


class NonUnitVectorEmbeddingModel(EmbeddingModel):
    """Custom embedding model returning arbitrary non-unit vectors to verify genuine cosine similarity."""

    def __init__(self, vectors: dict[str, Sequence[float]], dimension: int = 4) -> None:
        self._vectors = {k: np.asarray(v, dtype=np.float32) for k, v in vectors.items()}
        self._dimension = dimension

    @property
    def model_id(self) -> str:
        return "custom-non-unit-vector-model"

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def query_prefix(self) -> str:
        return ""

    @property
    def passage_prefix(self) -> str:
        return ""

    def embed_query(self, query: str) -> np.ndarray:
        if query not in self._vectors:
            raise KeyError(f"Unknown query vector: {query}")
        return self._vectors[query].copy()

    def embed_passages(self, passages: Sequence[str]) -> np.ndarray:
        rows: list[np.ndarray] = []
        for p in passages:
            if p not in self._vectors:
                raise KeyError(f"Unknown passage vector: {p}")
            rows.append(self._vectors[p].copy())
        if not rows:
            return np.empty((0, self._dimension), dtype=np.float32)
        return np.vstack(rows).astype(np.float32)


class TestGenuineCosineSimilarityEnforcement:
    """Tests verifying SemanticRetriever computes genuine cosine similarity with non-unit vectors."""

    def test_ranking_and_scores_with_non_unit_vectors(self) -> None:
        """Confirm non-unit vectors produce exact cosine similarities without artificial clipping."""
        # Non-unit vectors of various lengths:
        # Query: along +X, norm = 5.0
        # P1 (collinear): along +X, norm = 10.0 -> cosine = 1.0
        # P2 (45 degrees): along +X+Y, norm = sqrt(200) ~ 14.14 -> cosine = 1 / sqrt(2) ~ 0.7071
        # P3 (orthogonal): along +Y, norm = 50.0 -> cosine = 0.0
        # P4 (opposite): along -X, norm = 20.0 -> cosine = -1.0
        vectors: dict[str, Sequence[float]] = {
            "query_x": [5.0, 0.0, 0.0, 0.0],
            "collinear text": [10.0, 0.0, 0.0, 0.0],
            "angle_45 text": [10.0, 10.0, 0.0, 0.0],
            "orthogonal text": [0.0, 50.0, 0.0, 0.0],
            "opposite text": [-20.0, 0.0, 0.0, 0.0],
        }
        model = NonUnitVectorEmbeddingModel(vectors=vectors, dimension=4)

        chunks = [
            DocumentChunk(
                chunk_id="chunk_collinear",
                document_id="doc1",
                document_title="Doc",
                page_number=1,
                source_url="https://example.gov.in/doc.pdf",
                is_official_document=True,
                is_verified=True,
                is_indexed=True,
                text="collinear text",
                chunk_index=0,
            ),
            DocumentChunk(
                chunk_id="chunk_orthogonal",
                document_id="doc1",
                document_title="Doc",
                page_number=2,
                source_url="https://example.gov.in/doc.pdf",
                is_official_document=True,
                is_verified=True,
                is_indexed=True,
                text="orthogonal text",
                chunk_index=0,
            ),
            DocumentChunk(
                chunk_id="chunk_angle45",
                document_id="doc1",
                document_title="Doc",
                page_number=3,
                source_url="https://example.gov.in/doc.pdf",
                is_official_document=True,
                is_verified=True,
                is_indexed=True,
                text="angle_45 text",
                chunk_index=0,
            ),
            DocumentChunk(
                chunk_id="chunk_opposite",
                document_id="doc1",
                document_title="Doc",
                page_number=4,
                source_url="https://example.gov.in/doc.pdf",
                is_official_document=True,
                is_verified=True,
                is_indexed=True,
                text="opposite text",
                chunk_index=0,
            ),
        ]

        retriever = SemanticRetriever(model, chunks)
        results = retriever.search("query_x", top_k=10, score_threshold=-1.0)

        assert len(results) == 4
        # Ranking order: collinear (1.0) -> angle_45 (~0.7071) -> orthogonal (0.0) -> opposite (-1.0)
        assert results[0].chunk_id == "chunk_collinear"
        assert math.isclose(results[0].score, 1.0, abs_tol=1e-5)

        assert results[1].chunk_id == "chunk_angle45"
        expected_45 = 1.0 / math.sqrt(2.0)
        assert math.isclose(results[1].score, expected_45, abs_tol=1e-5)

        assert results[2].chunk_id == "chunk_orthogonal"
        assert math.isclose(results[2].score, 0.0, abs_tol=1e-5)

        assert results[3].chunk_id == "chunk_opposite"
        assert math.isclose(results[3].score, -1.0, abs_tol=1e-5)

        # Confirm all scores lie strictly within [-1.0, 1.0]
        for res in results:
            assert -1.0 <= res.score <= 1.0

    def test_float32_machine_epsilon_bounding(
        self,
        monkeypatch: pytest.MonkeyPatch,
        fake_embedding_model: FakeEmbeddingModel,
        synthetic_verified_chunks: list[DocumentChunk],
    ) -> None:
        """Slight float32 machine epsilon (> 1.0 or < -1.0) is bounded safely to [-1.0, 1.0]."""
        retriever = SemanticRetriever(fake_embedding_model, synthetic_verified_chunks[:2])
        # Simulate slight float precision overshoot from np.dot
        monkeypatch.setattr(
            np, "dot", lambda a, b: np.array([1.0000002, -1.0000002], dtype=np.float32)
        )
        results = retriever.search("test", score_threshold=-1.0)
        assert len(results) == 2
        assert results[0].score == 1.0
        assert results[1].score == -1.0

    def test_zero_norm_query_raises_non_finite_error(self) -> None:
        """Zero-norm query vector is rejected with NonFiniteEmbeddingError."""
        model = NonUnitVectorEmbeddingModel(
            vectors={"zero_query": [0.0, 0.0, 0.0, 0.0], "text": [1.0, 0.0, 0.0, 0.0]},
            dimension=4,
        )
        chunk = DocumentChunk(
            chunk_id="c1",
            document_id="doc1",
            document_title="Doc",
            page_number=1,
            source_url="https://example.gov.in/doc.pdf",
            is_official_document=True,
            is_verified=True,
            is_indexed=True,
            text="text",
            chunk_index=0,
        )
        retriever = SemanticRetriever(model, [chunk])
        with pytest.raises(NonFiniteEmbeddingError) as exc:
            retriever.search("zero_query")
        assert "zero or non-finite L2 norm" in str(exc.value)

    def test_zero_norm_passage_raises_non_finite_error(self) -> None:
        """Zero-norm passage vector is rejected with NonFiniteEmbeddingError."""
        model = NonUnitVectorEmbeddingModel(
            vectors={"zero_passage": [0.0, 0.0, 0.0, 0.0]},
            dimension=4,
        )
        chunk = DocumentChunk(
            chunk_id="c1",
            document_id="doc1",
            document_title="Doc",
            page_number=1,
            source_url="https://example.gov.in/doc.pdf",
            is_official_document=True,
            is_verified=True,
            is_indexed=True,
            text="zero_passage",
            chunk_index=0,
        )
        retriever = SemanticRetriever(model)
        with pytest.raises(NonFiniteEmbeddingError) as exc:
            retriever.index_chunks([chunk])
        assert "zero or non-finite L2 norm" in str(exc.value)


class TestUnusablePassageTextRejection:
    """Tests verifying empty or whitespace-only passage text is rejected explicitly before embedding."""

    def test_whitespace_only_chunk_text_raises_value_error(
        self,
        fake_embedding_model: FakeEmbeddingModel,
    ) -> None:
        """Chunks with whitespace-only text raise ValueError prior to embedding."""
        chunk = DocumentChunk(
            chunk_id="chunk_whitespace",
            document_id="doc1",
            document_title="Doc",
            page_number=1,
            source_url="https://example.gov.in/doc.pdf",
            is_official_document=True,
            is_verified=True,
            is_indexed=True,
            text="   \n\t  ",
            chunk_index=0,
        )
        retriever = SemanticRetriever(fake_embedding_model)
        with pytest.raises(ValueError) as exc:
            retriever.index_chunks([chunk])
        assert "empty or whitespace-only text" in str(exc.value)
        assert retriever.indexed_chunk_count == 0

    def test_mixed_valid_and_invalid_batch_prevents_partial_mutation(
        self,
        fake_embedding_model: FakeEmbeddingModel,
        synthetic_verified_chunks: list[DocumentChunk],
    ) -> None:
        """A mixed batch of valid and whitespace-only chunks fails entirely without partial indexing."""
        retriever = SemanticRetriever(fake_embedding_model, [synthetic_verified_chunks[0]])
        assert retriever.indexed_chunk_count == 1

        invalid_chunk = DocumentChunk(
            chunk_id="chunk_invalid_ws",
            document_id="synthetic_iphs_shc_2022",
            document_title="SYNTHETIC Indian Public Health Standards 2022 - SHC",
            page_number=3,
            source_url="https://example.gov.in/synthetic_shc_guidelines.pdf",
            is_official_document=True,
            is_verified=True,
            is_indexed=True,
            text="   ",
            chunk_index=0,
        )
        valid_chunk = synthetic_verified_chunks[1]

        # Valid chunk is first, invalid chunk is second
        mixed_batch = [valid_chunk, invalid_chunk]
        with pytest.raises(ValueError) as exc:
            retriever.index_chunks(mixed_batch)
        assert "empty or whitespace-only text" in str(exc.value)

        # Confirm retriever still contains ONLY the initial chunk
        assert retriever.indexed_chunk_count == 1
        assert [c.chunk_id for c in retriever._indexed_chunks] == [
            synthetic_verified_chunks[0].chunk_id
        ]
        # Search for valid_chunk text does NOT find valid_chunk
        search_res = retriever.search(valid_chunk.text)
        assert not any(r.chunk_id == valid_chunk.chunk_id for r in search_res)
