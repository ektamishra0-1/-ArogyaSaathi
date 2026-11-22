"""Unit and regression tests for Phase 3D BM25 keyword retrieval.

Verifies:
1. Deterministic Unicode, Devanagari, and English tokenization.
2. Ranking: relevant chunks rank ahead of irrelevant chunks.
3. Determinism: repeated searches return identical ordering.
4. Ties: stable, documented resolution across runs.
5. Edge cases: empty corpus, blank query, no-token queries, vocabulary miss.
6. Input validation: invalid top_k, query types, score thresholds, parameters.
7. top_k larger than corpus or fewer results.
8. Multilingual retrieval: English, Hindi, and Marathi text.
9. Provenance preservation: original text and metadata intact.
10. Trust filtering: unverified/unindexed/synthetic chunks excluded by default.
11. Dev opt-in: allow_unverified_dev_chunks=True with warning, no verification mutation.
12. Duplicate handling: duplicate chunk IDs deduplicated safely.
13. Offline safety: no network calls, no source mutation.
14. Governance: no false claims of clinical grounding or medical validity.

NOTE: All test fixtures are synthetic test data, clearly marked as synthetic.
"""

import socket

import pytest
from pydantic import ValidationError

from app.retrieval.bm25_retriever import BM25Retriever, RobustBM25Okapi, tokenize
from app.schemas.documents import (
    DocumentChunk,
    DocumentMetadata,
    DocumentRegistry,
    ExtractedPDFPage,
    FacilityTier,
)
from app.schemas.retrieval import BM25SearchResult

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


# ==============================================================================
# 1. Tokenization Tests
# ==============================================================================


class TestBM25Tokenization:
    """Tests covering deterministic Unicode NFC tokenization across English, Hindi, and Marathi."""

    def test_english_tokenization(self) -> None:
        """English text is lowercased, punctuation stripped, and numbers retained."""
        text = "Sub-Health Centre (SHC) provides 24x7 maternal care, 100% free!"
        tokens = tokenize(text)
        expected = [
            "sub",
            "health",
            "centre",
            "shc",
            "provides",
            "24x7",
            "maternal",
            "care",
            "100",
            "free",
        ]
        assert tokens == expected

    def test_hindi_devanagari_tokenization(self) -> None:
        """Hindi text preserves matras, halants, and conjuncts while dandas delimit tokens."""
        text = "उप-स्वास्थ्य केंद्र २४ घंटे प्राथमिक स्वास्थ्य सेवाएं प्रदान करता है।"
        tokens = tokenize(text)
        assert "उप" in tokens
        assert "स्वास्थ्य" in tokens
        assert "केंद्र" in tokens
        assert "२४" in tokens
        assert "प्राथमिक" in tokens
        assert "सेवाएं" in tokens
        # Danda '।' must not be in tokens
        assert "।" not in tokens

    def test_marathi_devanagari_tokenization(self) -> None:
        """Marathi text preserves conjuncts and handles full stop delimiter."""
        text = "प्राथमिक आरोग्य केंद्र २४ तास मोफत सेवा पुरवते."
        tokens = tokenize(text)
        assert tokens == ["प्राथमिक", "आरोग्य", "केंद्र", "२४", "तास", "मोफत", "सेवा", "पुरवते"]

    def test_whitespace_and_punctuation_only(self) -> None:
        """Strings with only punctuation or whitespace return empty token lists."""
        assert tokenize("") == []
        assert tokenize("   \t\n  \r\n") == []
        assert tokenize("!@#$%^&*()_+-=[]{}|;':\",./<>?`~।॥") == []

    def test_nfc_normalization_consistency(self) -> None:
        """Composed and decomposed Unicode Devanagari representations tokenize identically."""
        # Decomposed vs Composed form for Hindi word
        composed = "स्वास्थ्य"
        import unicodedata

        decomposed = unicodedata.normalize("NFD", composed)
        assert tokenize(composed) == tokenize(decomposed)

    def test_invalid_tokenizer_input_type(self) -> None:
        """Non-string inputs to tokenize raise TypeError."""
        with pytest.raises(TypeError) as exc:
            tokenize(123)  # type: ignore[arg-type]
        assert "Input text must be a string" in str(exc.value)


# ==============================================================================
# 2. Ranking and Determinism Tests
# ==============================================================================


class TestBM25RankingAndDeterminism:
    """Tests proving ranking accuracy, score ordering, and tie-breaking stability."""

    def test_relevant_chunks_rank_ahead_of_irrelevant(
        self, synthetic_verified_chunks: list[DocumentChunk]
    ) -> None:
        """A query for 'maternal child' ranks the maternal chunk highest."""
        retriever = BM25Retriever(synthetic_verified_chunks)
        results = retriever.search("maternal child health", top_k=3)

        assert len(results) >= 1
        top_match = results[0]
        assert top_match.chunk.chunk_id == "synthetic_iphs_p1_c0"
        assert top_match.rank == 1
        assert top_match.score > 0.0

    def test_term_frequency_saturation_ranking(self) -> None:
        """Chunks with higher frequency of the query term rank ahead of single-occurrence chunks."""
        chunks = [
            DocumentChunk(
                chunk_id="chunk_single",
                document_id="doc_a",
                document_title="Doc A",
                page_number=1,
                source_url="https://example.gov.in/a.pdf",
                is_official_document=True,
                is_verified=True,
                is_indexed=True,
                text="The clinic provides vaccination services.",
                chunk_index=0,
            ),
            DocumentChunk(
                chunk_id="chunk_multiple",
                document_id="doc_b",
                document_title="Doc B",
                page_number=1,
                source_url="https://example.gov.in/b.pdf",
                is_official_document=True,
                is_verified=True,
                is_indexed=True,
                text="Vaccination schedule includes childhood vaccination and adult vaccination drives.",
                chunk_index=0,
            ),
        ]
        retriever = BM25Retriever(chunks)
        results = retriever.search("vaccination", top_k=2)

        assert len(results) == 2
        assert results[0].chunk_id == "chunk_multiple"
        assert results[1].chunk_id == "chunk_single"
        assert results[0].score > results[1].score

    def test_repeated_searches_return_identical_ordering(
        self, synthetic_verified_chunks: list[DocumentChunk]
    ) -> None:
        """Repeated executions of the same query produce strictly identical results."""
        retriever = BM25Retriever(synthetic_verified_chunks)
        run_1 = retriever.search("screening diabetes hypertension", top_k=5)
        run_2 = retriever.search("screening diabetes hypertension", top_k=5)

        assert len(run_1) == len(run_2)
        for r1, r2 in zip(run_1, run_2, strict=True):
            assert r1.chunk_id == r2.chunk_id
            assert r1.score == r2.score
            assert r1.rank == r2.rank

    def test_stable_deterministic_tie_resolution(self) -> None:
        """When two chunks have identical scores, ties break by document_id, page_number, chunk_index, chunk_id."""
        identical_text = "Standard primary healthcare centre diagnostic facility."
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
                text=identical_text,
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
                text=identical_text,
                chunk_index=0,
            ),
        ]
        retriever = BM25Retriever(chunks)
        results = retriever.search("diagnostic facility", top_k=2)

        assert len(results) == 2
        # Identical BM25 score
        assert results[0].score == results[1].score
        # Tied result resolved deterministically: doc_a before doc_b
        assert results[0].document_id == "doc_a"
        assert results[1].document_id == "doc_b"
        assert results[0].rank == 1
        assert results[1].rank == 2


# ==============================================================================
# 3. Edge Cases and Input Validation
# ==============================================================================


class TestBM25EdgeCasesAndValidation:
    """Tests covering empty inputs, boundary conditions, and parameter validation."""

    def test_empty_corpus_returns_empty_results(self) -> None:
        """An empty corpus returns empty list without crashing."""
        retriever = BM25Retriever([])
        assert retriever.indexed_chunk_count == 0
        assert retriever.search("maternal") == []

    def test_uninitialized_retriever_without_chunks(self) -> None:
        """Retriever initialized without chunks behaves safely."""
        retriever = BM25Retriever()
        assert retriever.indexed_chunk_count == 0
        assert retriever.search("health") == []

    def test_blank_query_returns_empty_results(
        self, synthetic_verified_chunks: list[DocumentChunk]
    ) -> None:
        """Blank or whitespace-only queries return empty list."""
        retriever = BM25Retriever(synthetic_verified_chunks)
        assert retriever.search("") == []
        assert retriever.search("   ") == []
        assert retriever.search("\t\n\r") == []

    def test_no_usable_tokens_in_query(
        self, synthetic_verified_chunks: list[DocumentChunk]
    ) -> None:
        """Queries containing only punctuation or symbols return empty list."""
        retriever = BM25Retriever(synthetic_verified_chunks)
        assert retriever.search("!@#$%^&*() ।॥") == []

    def test_vocabulary_miss_returns_empty_results(
        self, synthetic_verified_chunks: list[DocumentChunk]
    ) -> None:
        """Queries with tokens completely absent from the corpus return empty list."""
        retriever = BM25Retriever(synthetic_verified_chunks)
        assert retriever.search("nonexistentwordxyz12345") == []

    def test_corpus_with_no_usable_tokens(self) -> None:
        """Chunks containing only punctuation build empty index and return empty results."""
        chunk = DocumentChunk(
            chunk_id="punct_chunk",
            document_id="doc_p",
            document_title="Punctuation Doc",
            page_number=1,
            source_url="https://example.gov.in/p.pdf",
            is_official_document=True,
            is_verified=True,
            is_indexed=True,
            text="... ??? --- !!!",
            chunk_index=0,
        )
        retriever = BM25Retriever([chunk])
        assert retriever.vocabulary_size == 0
        assert retriever.search("health") == []

    def test_top_k_larger_than_corpus(self, synthetic_verified_chunks: list[DocumentChunk]) -> None:
        """Requesting top_k greater than corpus size returns all matching candidates."""
        retriever = BM25Retriever(synthetic_verified_chunks)
        results = retriever.search("health", top_k=100)
        assert 1 <= len(results) <= len(synthetic_verified_chunks)

    def test_top_k_validation(self, synthetic_verified_chunks: list[DocumentChunk]) -> None:
        """Invalid top_k values (non-integer, <= 0, bool) raise appropriate exceptions."""
        retriever = BM25Retriever(synthetic_verified_chunks)

        with pytest.raises(ValueError) as exc:
            retriever.search("health", top_k=0)
        assert "top_k must be a positive integer" in str(exc.value)

        with pytest.raises(ValueError):
            retriever.search("health", top_k=-5)

        with pytest.raises(TypeError):
            retriever.search("health", top_k="five")  # type: ignore[arg-type]

        with pytest.raises(TypeError):
            retriever.search("health", top_k=True)

    def test_score_threshold_filtering(
        self, synthetic_verified_chunks: list[DocumentChunk]
    ) -> None:
        """Score threshold strictly filters out candidates scoring below threshold."""
        retriever = BM25Retriever(synthetic_verified_chunks)
        all_results = retriever.search("maternal", score_threshold=0.0)
        assert len(all_results) > 0
        top_score = all_results[0].score

        # If threshold is higher than top score, returns empty
        filtered = retriever.search("maternal", score_threshold=top_score + 10.0)
        assert filtered == []

    def test_invalid_score_threshold_validation(
        self, synthetic_verified_chunks: list[DocumentChunk]
    ) -> None:
        """Negative or non-numeric score_threshold raises ValueError or TypeError."""
        retriever = BM25Retriever(synthetic_verified_chunks)

        with pytest.raises(ValueError) as exc:
            retriever.search("health", score_threshold=-0.1)
        assert "score_threshold must be non-negative" in str(exc.value)

        with pytest.raises(TypeError):
            retriever.search("health", score_threshold="high")  # type: ignore[arg-type]

        with pytest.raises(TypeError):
            retriever.search("health", score_threshold=True)

    def test_invalid_query_type(self, synthetic_verified_chunks: list[DocumentChunk]) -> None:
        """Non-string search queries raise TypeError."""
        retriever = BM25Retriever(synthetic_verified_chunks)
        with pytest.raises(TypeError) as exc:
            retriever.search(None)  # type: ignore[arg-type]
        assert "Search query must be a string" in str(exc.value)

    def test_invalid_retriever_initialization_parameters(self) -> None:
        """Invalid retriever parameters (k1, b, allow_unverified_dev_chunks, registry) raise errors."""
        with pytest.raises(TypeError):
            BM25Retriever(allow_unverified_dev_chunks="not_a_bool")  # type: ignore[arg-type]

        with pytest.raises(TypeError):
            BM25Retriever(document_registry="invalid_registry")  # type: ignore[arg-type]

        with pytest.raises(ValueError):
            BM25Retriever(k1=-1.0)

        with pytest.raises(ValueError):
            BM25Retriever(k1=True)

        with pytest.raises(ValueError):
            BM25Retriever(b=-0.1)

        with pytest.raises(ValueError):
            BM25Retriever(b=1.5)

        with pytest.raises(ValueError):
            BM25Retriever(b=False)

    def test_invalid_chunks_sequence_type(self) -> None:
        """Passing non-sequence or sequence with invalid items raises TypeError."""
        retriever = BM25Retriever()
        with pytest.raises(TypeError) as exc:
            retriever.index_chunks("not a sequence of chunks")  # type: ignore[arg-type]
        assert "chunks must be a sequence" in str(exc.value)

        with pytest.raises(TypeError) as exc:
            retriever.index_chunks(12345)  # type: ignore[arg-type]
        assert "chunks must be a sequence" in str(exc.value)

        with pytest.raises(TypeError) as exc:
            retriever.index_chunks([{"not": "a DocumentChunk"}])  # type: ignore[list-item]
        assert "is not a DocumentChunk" in str(exc.value)


# ==============================================================================
# 4. Multilingual Keyword Retrieval Tests
# ==============================================================================


class TestMultilingualRetrieval:
    """Tests lexical matching across English, Hindi, and Marathi."""

    def test_hindi_keyword_retrieval(
        self, synthetic_multilingual_chunks: list[DocumentChunk]
    ) -> None:
        """Hindi query 'टीकाकरण' (immunization) retrieves the Hindi chunk."""
        retriever = BM25Retriever(synthetic_multilingual_chunks)
        results = retriever.search("टीकाकरण", top_k=3)

        assert len(results) == 1
        assert results[0].chunk_id == "synth_multi_hi"
        assert "टीकाकरण" in results[0].text

    def test_marathi_keyword_retrieval(
        self, synthetic_multilingual_chunks: list[DocumentChunk]
    ) -> None:
        """Marathi query 'प्रसूती' retrieves the Marathi chunk."""
        retriever = BM25Retriever(synthetic_multilingual_chunks)
        results = retriever.search("प्रसूती सेवा", top_k=3)

        assert len(results) == 1
        assert results[0].chunk_id == "synth_multi_mr"
        assert "प्रसूती" in results[0].text

    def test_english_keyword_retrieval(
        self, synthetic_multilingual_chunks: list[DocumentChunk]
    ) -> None:
        """English query 'immunization' retrieves the English chunk."""
        retriever = BM25Retriever(synthetic_multilingual_chunks)
        results = retriever.search("immunization", top_k=3)

        assert len(results) == 1
        assert results[0].chunk_id == "synth_multi_en"
        assert "immunization" in results[0].text


# ==============================================================================
# 5. Provenance and Safety Tests
# ==============================================================================


class TestProvenanceAndSafety:
    """Tests ensuring provenance preservation, offline execution, and immutability."""

    def test_search_results_preserve_all_provenance_fields(
        self, synthetic_verified_chunks: list[DocumentChunk]
    ) -> None:
        """BM25SearchResult and its proxy properties accurately preserve all original chunk provenance."""
        retriever = BM25Retriever(synthetic_verified_chunks)
        results = retriever.search("maternal", top_k=1)

        assert len(results) == 1
        res = results[0]
        original_chunk = synthetic_verified_chunks[0]

        # Verify underlying chunk is preserved
        assert res.chunk == original_chunk

        # Verify all proxy properties
        assert res.chunk_id == original_chunk.chunk_id
        assert res.document_id == original_chunk.document_id
        assert res.document_title == original_chunk.document_title
        assert res.page_number == original_chunk.page_number
        assert res.source_url == original_chunk.source_url
        assert res.is_official_document == original_chunk.is_official_document
        assert res.is_verified == original_chunk.is_verified
        assert res.is_indexed == original_chunk.is_indexed
        assert res.text == original_chunk.text
        assert res.character_count == original_chunk.character_count
        assert res.chunk_index == original_chunk.chunk_index

        # Verify rank and score
        assert res.rank == 1
        assert res.score >= 0.0

    def test_retrieval_does_not_mutate_input_chunks_or_metadata(
        self, synthetic_verified_chunks: list[DocumentChunk]
    ) -> None:
        """Corpus chunks and DocumentMetadata objects remain completely unmutated."""
        original_texts = [c.text for c in synthetic_verified_chunks]
        original_verifications = [c.is_verified for c in synthetic_verified_chunks]

        retriever = BM25Retriever(synthetic_verified_chunks)
        _ = retriever.search("maternal child health", top_k=5)

        # Assert no in-place mutation
        for idx, chunk in enumerate(synthetic_verified_chunks):
            assert chunk.text == original_texts[idx]
            assert chunk.is_verified == original_verifications[idx]

    def test_retrieval_does_not_make_network_calls(
        self, synthetic_verified_chunks: list[DocumentChunk], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Retrieval is 100% offline; socket connections are blocked and never invoked."""

        def forbidden_connect(*args: object, **kwargs: object) -> None:
            raise RuntimeError("NETWORK CALL ATTEMPTED DURING OFFLINE BM25 RETRIEVAL!")

        monkeypatch.setattr(socket.socket, "connect", forbidden_connect)

        retriever = BM25Retriever(synthetic_verified_chunks)
        results = retriever.search("maternal care", top_k=3)
        assert len(results) >= 1

    def test_governance_disclaimer_no_clinical_validity(self) -> None:
        """BM25SearchResult docstring contains explicit medical and clinical safety warnings."""
        docstring = BM25SearchResult.__doc__
        assert docstring is not None
        assert "medical accuracy" in docstring.lower()
        assert "lexical" in docstring.lower()


# ==============================================================================
# 6. Trust and Verification Filtering Tests
# ==============================================================================


class TestTrustAndVerificationFiltering:
    """Tests proving strict default exclusion of unverified/synthetic documents."""

    def test_unverified_chunk_excluded_by_default(self) -> None:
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
            text="Unverified treatment advice for fever and headache.",
            chunk_index=0,
        )
        retriever = BM25Retriever([unverified_chunk], allow_unverified_dev_chunks=False)
        assert retriever.indexed_chunk_count == 0
        assert retriever.search("fever") == []

    def test_unindexed_chunk_excluded_by_default(self) -> None:
        """A verified chunk marked unindexed (is_indexed=False) is excluded in production mode."""
        unindexed_chunk = DocumentChunk(
            chunk_id="unindexed_c1",
            document_id="unindexed_doc",
            document_title="Verified but Unindexed Guidance",
            page_number=1,
            source_url="https://example.gov.in/doc.pdf",
            is_official_document=True,
            is_verified=True,
            is_indexed=False,  # Not marked as indexed in retrieval store
            text="Verified primary healthcare guidance waiting for indexation.",
            chunk_index=0,
        )
        retriever = BM25Retriever([unindexed_chunk], allow_unverified_dev_chunks=False)
        assert retriever.indexed_chunk_count == 0
        assert retriever.search("healthcare") == []

    def test_synthetic_chunk_excluded_by_default(self) -> None:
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
        retriever = BM25Retriever([synthetic_chunk], allow_unverified_dev_chunks=False)
        assert retriever.indexed_chunk_count == 0
        assert retriever.search("demonstration") == []

    def test_registry_cross_verification_excludes_unverified_registry_docs(
        self, synthetic_verified_chunks: list[DocumentChunk]
    ) -> None:
        """When DocumentRegistry is provided, chunks from unverified registry docs are excluded."""
        registry = DocumentRegistry(
            manifest_version="1.0.0",
            last_updated="2026-10-18T00:00:00Z",
            documents=[
                DocumentMetadata(
                    document_id="synthetic_iphs_shc_2022",
                    title="SYNTHETIC IPHS",
                    authoritative_source_url="https://example.gov.in/doc.pdf",
                    facility_tier_scope=[FacilityTier.SHC_HWC],
                    is_downloaded=True,
                    is_verified=False,  # Unverified in registry!
                    is_indexed=False,
                    is_synthetic_demo=False,
                )
            ],
        )
        retriever = BM25Retriever(
            synthetic_verified_chunks,
            document_registry=registry,
            allow_unverified_dev_chunks=False,
        )
        assert retriever.document_registry is registry
        assert retriever.allow_unverified_dev_chunks is False
        # All chunks from synthetic_iphs_shc_2022 should be excluded because registry doc is unverified
        # And synthetic_uhwc_2022 is not even in the registry, so also excluded
        assert retriever.indexed_chunk_count == 0
        assert retriever.search("maternal") == []

    def test_registry_cross_verification_with_synthetic_or_unindexed_docs(self) -> None:
        """Chunks whose registry document is synthetic or unindexed are excluded."""
        chunk_synth_doc = DocumentChunk(
            chunk_id="chunk_synth_doc_c1",
            document_id="registry_synth_doc",
            document_title="Registry Synthetic Doc",
            page_number=1,
            source_url="https://example.com/synth.pdf",
            is_official_document=True,
            is_verified=True,
            is_indexed=True,
            text="Guidance text from a document declared synthetic in registry.",
            chunk_index=0,
        )
        chunk_unindexed_doc = DocumentChunk(
            chunk_id="chunk_unindexed_doc_c1",
            document_id="registry_unindexed_doc",
            document_title="Registry Unindexed Doc",
            page_number=1,
            source_url="https://example.com/unindexed.pdf",
            is_official_document=True,
            is_verified=True,
            is_indexed=True,
            text="Guidance text from a document declared unindexed in registry.",
            chunk_index=0,
        )
        registry = DocumentRegistry(
            manifest_version="1.0.0",
            last_updated="2026-10-18T00:00:00Z",
            documents=[
                DocumentMetadata(
                    document_id="registry_synth_doc",
                    title="Registry Synthetic Doc",
                    authoritative_source_url="https://example.com/synth.pdf",
                    facility_tier_scope=[FacilityTier.SHC_HWC],
                    is_downloaded=False,
                    is_verified=False,
                    is_synthetic_demo=True,
                    synthetic_demo_label="SYNTHETIC DEMO DATA, NOT REAL POLICY",
                ),
                DocumentMetadata(
                    document_id="registry_unindexed_doc",
                    title="Registry Unindexed Doc",
                    authoritative_source_url="https://example.com/unindexed.pdf",
                    facility_tier_scope=[FacilityTier.SHC_HWC],
                    is_downloaded=True,
                    is_verified=True,
                    verification_basis="Govt Audit Record",
                    is_indexed=False,  # Unindexed in registry
                ),
            ],
        )
        retriever = BM25Retriever(
            [chunk_synth_doc, chunk_unindexed_doc],
            document_registry=registry,
            allow_unverified_dev_chunks=False,
        )
        assert retriever.indexed_chunk_count == 0

    def test_explicit_development_opt_in_allows_unverified_with_warning(
        self, caplog: pytest.LogCaptureFixture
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
            retriever = BM25Retriever([unverified_chunk], allow_unverified_dev_chunks=True)

        assert "DEVELOPMENT OPT-IN ACTIVE" in caplog.text
        assert retriever.indexed_chunk_count == 1
        results = retriever.search("developmental")
        assert len(results) == 1

        # CRITICAL: Verification status must NEVER be mutated to True!
        assert results[0].is_verified is False
        assert results[0].is_official_document is False
        assert unverified_chunk.is_verified is False


# ==============================================================================
# 7. Duplicate Chunk Handling Tests
# ==============================================================================


class TestDuplicateHandling:
    """Tests ensuring duplicate chunk IDs are safely deduplicated."""

    def test_duplicate_chunk_ids_deduplicated_during_indexing(
        self, synthetic_verified_chunks: list[DocumentChunk], caplog: pytest.LogCaptureFixture
    ) -> None:
        """Duplicate chunks in the input sequence are indexed only once."""
        duplicate_chunk = synthetic_verified_chunks[0]
        corpus_with_duplicates = [duplicate_chunk, duplicate_chunk, synthetic_verified_chunks[1]]

        with caplog.at_level("INFO"):
            retriever = BM25Retriever(corpus_with_duplicates)

        assert retriever.indexed_chunk_count == 2
        assert "Skipping duplicate chunk" in caplog.text

        # Results must never contain duplicate chunks
        results = retriever.search("maternal", top_k=5)
        chunk_ids = [r.chunk_id for r in results]
        assert len(chunk_ids) == len(set(chunk_ids))


# ==============================================================================
# 8. Schema Provenance Invariant Tests
# ==============================================================================


class TestSchemaProvenanceInvariants:
    """Tests verifying ExtractedPDFPage and DocumentChunk indexing invariants."""

    def test_unverified_page_cannot_be_indexed(self) -> None:
        """ExtractedPDFPage rejects is_indexed=True when is_verified=False."""
        with pytest.raises(ValidationError) as exc:
            ExtractedPDFPage(
                document_id="doc_x",
                document_title="Doc X",
                page_number=1,
                source_url="https://example.gov.in/x.pdf",
                is_official_document=True,
                is_verified=False,
                is_indexed=True,  # Forbidden
                text="Page text content.",
            )
        assert "unverified document page cannot be marked as indexed" in str(exc.value)

    def test_unverified_chunk_cannot_be_indexed(self) -> None:
        """DocumentChunk rejects is_indexed=True when is_verified=False."""
        with pytest.raises(ValidationError) as exc:
            DocumentChunk(
                chunk_id="chunk_x",
                document_id="doc_x",
                document_title="Doc X",
                page_number=1,
                source_url="https://example.gov.in/x.pdf",
                is_official_document=True,
                is_verified=False,
                is_indexed=True,  # Forbidden
                text="Chunk text content.",
            )
        assert "unverified document chunk cannot be marked as indexed" in str(exc.value)

    def test_from_document_page_preserves_indexed_status(self) -> None:
        """ExtractedPDFPage.from_document_page preserves doc.is_indexed."""
        doc = DocumentMetadata(
            document_id="doc_v",
            title="Verified Doc",
            authoritative_source_url="https://example.gov.in/doc.pdf",
            facility_tier_scope=[FacilityTier.SHC_HWC],
            is_downloaded=True,
            is_verified=True,
            verification_basis="Govt Audit",
            is_indexed=True,
        )
        page = ExtractedPDFPage.from_document_page(doc=doc, page_number=1, text="Page text.")
        assert page.is_indexed is True
        assert page.is_verified is True

        chunk = DocumentChunk.from_page(page=page, chunk_id="chunk_v_1", text="Chunk text.")
        assert chunk.is_indexed is True
        assert chunk.is_verified is True


# ==============================================================================
# 9. Result Immutability and Corpus Tamper-Resistance Tests (Task 1)
# ==============================================================================


class TestRetrievalResultImmutability:
    """Regression tests verifying callers cannot mutate the retriever's internal corpus or results."""

    def test_direct_mutation_on_returned_chunk_raises_validation_error(
        self, synthetic_verified_chunks: list[DocumentChunk]
    ) -> None:
        """Attempting to mutate attributes on a returned chunk raises Pydantic ValidationError."""
        retriever = BM25Retriever(synthetic_verified_chunks)
        results = retriever.search("maternal", top_k=1)
        assert len(results) == 1
        res = results[0]

        with pytest.raises(ValidationError):
            res.chunk.text = "Tampered text"  # type: ignore[misc]

        with pytest.raises(ValidationError):
            res.chunk.is_verified = False  # type: ignore[misc]

        with pytest.raises(ValidationError):
            res.chunk.source_url = "https://tampered.example.com"  # type: ignore[misc]

        with pytest.raises(ValidationError):
            res.chunk.document_title = "Forged Title"  # type: ignore[misc]

    def test_direct_mutation_on_search_result_raises_validation_error(
        self, synthetic_verified_chunks: list[DocumentChunk]
    ) -> None:
        """Attempting to mutate attributes on BM25SearchResult raises Pydantic ValidationError."""
        retriever = BM25Retriever(synthetic_verified_chunks)
        results = retriever.search("maternal", top_k=1)
        res = results[0]

        with pytest.raises(ValidationError):
            res.score = 999.0  # type: ignore[misc]

        with pytest.raises(ValidationError):
            res.rank = 42  # type: ignore[misc]

        with pytest.raises(ValidationError):
            res.chunk = synthetic_verified_chunks[1]  # type: ignore[misc]

    def test_low_level_tampering_on_returned_result_does_not_mutate_retriever_corpus(
        self, synthetic_verified_chunks: list[DocumentChunk]
    ) -> None:
        """Even if object.__setattr__ bypasses Pydantic on results, internal retriever state is unaffected."""
        original_chunk_text = synthetic_verified_chunks[0].text
        retriever = BM25Retriever(synthetic_verified_chunks)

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
        assert (
            subsequent_results[0].chunk.source_url
            == "https://example.gov.in/synthetic_shc_guidelines.pdf"
        )

    def test_result_tampering_does_not_mutate_registry_or_source_fixtures(
        self,
        synthetic_verified_chunks: list[DocumentChunk],
        synthetic_registry: DocumentRegistry,
    ) -> None:
        """Mutating a returned result chunk cannot touch the original fixture or DocumentRegistry."""
        original_fixture_text = synthetic_verified_chunks[0].text
        reg_doc = synthetic_registry.get_document("synthetic_iphs_shc_2022")
        assert reg_doc is not None
        original_reg_url = reg_doc.authoritative_source_url

        retriever = BM25Retriever(
            synthetic_verified_chunks,
            document_registry=synthetic_registry,
        )
        results = retriever.search("maternal", top_k=1)
        object.__setattr__(results[0].chunk, "text", "TAMPERED_PAYLOAD")

        # Original source fixture is untouched
        assert synthetic_verified_chunks[0].text == original_fixture_text

        # Document registry is untouched
        assert reg_doc.authoritative_source_url == original_reg_url
        assert reg_doc.is_verified is True

    def test_search_results_return_independent_deep_copies(
        self, synthetic_verified_chunks: list[DocumentChunk]
    ) -> None:
        """Each search call returns a newly allocated, independent deep copy of the chunk."""
        retriever = BM25Retriever(synthetic_verified_chunks)
        run_1 = retriever.search("maternal", top_k=1)
        run_2 = retriever.search("maternal", top_k=1)

        assert len(run_1) == 1 and len(run_2) == 1
        # Values are equal
        assert run_1[0].chunk == run_2[0].chunk
        # Object references are strictly distinct
        assert run_1[0].chunk is not run_2[0].chunk
        assert run_1[0].chunk is not synthetic_verified_chunks[0]
        assert run_1[0].chunk is not retriever._indexed_chunks[0]


# ==============================================================================
# 10. Cross-Validation of Registry Provenance (Task 2)
# ==============================================================================


class TestRegistryProvenanceCrossValidation:
    """Tests ensuring chunk provenance fields are cross-checked against DocumentRegistry."""

    def test_forged_source_url_rejected_by_registry_cross_check(
        self,
        synthetic_verified_chunks: list[DocumentChunk],
        synthetic_registry: DocumentRegistry,
    ) -> None:
        """A chunk with an altered/forged source_url is excluded despite having is_verified=True."""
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
        retriever = BM25Retriever([forged_url_chunk], document_registry=synthetic_registry)
        assert retriever.indexed_chunk_count == 0
        assert retriever.search("maternal") == []

    def test_mismatched_document_title_rejected_by_registry_cross_check(
        self,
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
        retriever = BM25Retriever([mismatched_title_chunk], document_registry=synthetic_registry)
        assert retriever.indexed_chunk_count == 0

    def test_unregistered_document_id_rejected_by_registry_cross_check(
        self,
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
        retriever = BM25Retriever([chunk], document_registry=synthetic_registry)
        assert retriever.indexed_chunk_count == 0

    def test_official_status_mismatch_rejected_by_registry_cross_check(
        self,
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
        retriever = BM25Retriever([chunk], document_registry=synthetic_registry)
        assert retriever.indexed_chunk_count == 0

    def test_registry_doc_verified_status_mismatch_rejected(
        self,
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
        chunk = synthetic_verified_chunks[0]  # has is_verified=True
        retriever = BM25Retriever([chunk], document_registry=registry)
        assert retriever.indexed_chunk_count == 0

    def test_registry_doc_indexed_status_mismatch_rejected(
        self,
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
        chunk = synthetic_verified_chunks[0]  # has is_indexed=True
        retriever = BM25Retriever([chunk], document_registry=registry)
        assert retriever.indexed_chunk_count == 0

    def test_no_registry_documented_limitation(
        self, synthetic_verified_chunks: list[DocumentChunk]
    ) -> None:
        """Without a registry, retriever trusts chunk flags directly with documented limitations."""
        retriever = BM25Retriever(synthetic_verified_chunks, document_registry=None)
        assert retriever.document_registry is None
        # Valid verified chunks are accepted
        assert retriever.indexed_chunk_count == 3
        # Class docstring documents this exact limitation
        docstring = BM25Retriever.__doc__
        assert docstring is not None
        assert "cannot independently authenticate" in docstring.lower()


# ==============================================================================
# 11. Conflicting and Identical Duplicate Chunk Safeguards (Task 3)
# ==============================================================================


class TestDuplicateChunkHandlingSafeguards:
    """Tests proving identical duplicates are safely deduplicated while conflicting duplicates raise ValueError."""

    def test_identical_duplicates_in_single_batch_deduplicated_safely(
        self, synthetic_verified_chunks: list[DocumentChunk]
    ) -> None:
        """Multiple identical instances of the same chunk are indexed exactly once without error."""
        chunk = synthetic_verified_chunks[0]
        retriever = BM25Retriever([chunk, chunk, chunk])
        assert retriever.indexed_chunk_count == 1
        results = retriever.search("maternal")
        assert len(results) == 1
        assert results[0].chunk_id == chunk.chunk_id

    def test_identical_duplicates_across_sequential_batches_deduplicated(
        self, synthetic_verified_chunks: list[DocumentChunk]
    ) -> None:
        """Re-indexing an identical chunk in a subsequent batch is safely ignored."""
        chunk = synthetic_verified_chunks[0]
        retriever = BM25Retriever([chunk])
        assert retriever.indexed_chunk_count == 1

        retriever.index_chunks([chunk])
        assert retriever.indexed_chunk_count == 1

    def test_conflicting_duplicate_text_raises_value_error(
        self, synthetic_verified_chunks: list[DocumentChunk]
    ) -> None:
        """Two chunks with the same chunk_id but different text raise ValueError."""
        c1 = synthetic_verified_chunks[0]
        c2_conflicting = DocumentChunk(
            chunk_id=c1.chunk_id,  # Same chunk_id
            document_id=c1.document_id,
            document_title=c1.document_title,
            page_number=c1.page_number,
            source_url=c1.source_url,
            is_official_document=c1.is_official_document,
            is_verified=c1.is_verified,
            is_indexed=c1.is_indexed,
            text="DIFFERENT CONFLICTING TEXT CONTENT FOR THE SAME CHUNK ID",
            chunk_index=c1.chunk_index,
        )

        with pytest.raises(ValueError) as exc:
            BM25Retriever([c1, c2_conflicting])
        assert f"Conflicting duplicate chunk detected for chunk_id '{c1.chunk_id}'" in str(
            exc.value
        )

    def test_conflicting_duplicate_provenance_raises_value_error(
        self, synthetic_verified_chunks: list[DocumentChunk]
    ) -> None:
        """Two chunks with same chunk_id but different page_number raise ValueError."""
        c1 = synthetic_verified_chunks[0]
        c2_conflicting = DocumentChunk(
            chunk_id=c1.chunk_id,
            document_id=c1.document_id,
            document_title=c1.document_title,
            page_number=99,  # Different page number!
            source_url=c1.source_url,
            is_official_document=c1.is_official_document,
            is_verified=c1.is_verified,
            is_indexed=c1.is_indexed,
            text=c1.text,
            chunk_index=c1.chunk_index,
        )

        with pytest.raises(ValueError) as exc:
            BM25Retriever([c1, c2_conflicting])
        assert f"Conflicting duplicate chunk detected for chunk_id '{c1.chunk_id}'" in str(
            exc.value
        )

    def test_conflicting_duplicates_order_invariance(
        self, synthetic_verified_chunks: list[DocumentChunk]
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
            text="Conflicting variant text content.",
            chunk_index=c1.chunk_index,
        )

        # Order [c1, c2] must raise
        with pytest.raises(ValueError) as exc1:
            BM25Retriever([c1, c2_conflict])
        assert c1.chunk_id in str(exc1.value)

        # Order [c2, c1] must also raise (no silent arbitration by input order)
        with pytest.raises(ValueError) as exc2:
            BM25Retriever([c2_conflict, c1])
        assert c1.chunk_id in str(exc2.value)

    def test_sequential_indexing_conflicting_duplicate_raises_value_error(
        self, synthetic_verified_chunks: list[DocumentChunk]
    ) -> None:
        """Indexing a conflicting chunk in a later batch against an existing index raises ValueError."""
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
            text="Conflicting second-batch text.",
            chunk_index=c1.chunk_index,
        )

        retriever = BM25Retriever([c1])
        with pytest.raises(ValueError) as exc:
            retriever.index_chunks([c2_conflict])
        assert f"Conflicting duplicate chunk detected for chunk_id '{c1.chunk_id}'" in str(
            exc.value
        )


# ==============================================================================
# 12. RobustBM25Okapi IDF Calculation and Score Tests (Task 4)
# ==============================================================================


class TestRobustBM25Okapi:
    """Tests verifying RobustBM25Okapi produces strictly non-negative IDF and score values."""

    def test_single_document_corpus_has_positive_idf(self) -> None:
        """In a 1-document corpus, term IDF is strictly positive under the Lucene formula.

        Under rank-bm25's standard BM25Okapi Robertson formula:
            IDF = ln((1 - 1 + 0.5) / (1 + 0.5)) = ln(0.5 / 1.5) = -1.0986 (negative!)
        Under RobustBM25Okapi's Lucene-smoothed formula:
            IDF = ln(1 + (1 - 1 + 0.5) / (1 + 0.5)) = ln(1 + 1/3) = ln(4/3) ≈ +0.2877 (positive!)
        """
        corpus = [["maternal", "health", "care"]]
        model = RobustBM25Okapi(corpus)

        assert "maternal" in model.idf
        idf_val = model.idf["maternal"]
        assert idf_val > 0.0
        # Check exact value: ln(1 + 0.5/1.5) = ln(4/3)
        import math

        expected = math.log(1.0 + (1 - 1 + 0.5) / (1 + 0.5))
        assert math.isclose(idf_val, expected, rel_tol=1e-6)

    def test_ubiquitous_term_in_multi_document_corpus_has_positive_idf(self) -> None:
        """When every document in a corpus contains a term, IDF remains non-negative."""
        corpus = [
            ["primary", "health", "centre"],
            ["urban", "health", "wellness"],
            ["community", "health", "post"],
        ]
        # 'health' is in 3 out of 3 documents (n=3, N=3)
        model = RobustBM25Okapi(corpus)
        health_idf = model.idf["health"]
        assert health_idf > 0.0

        import math

        expected = math.log(1.0 + (3 - 3 + 0.5) / (3 + 0.5))
        assert math.isclose(health_idf, expected, rel_tol=1e-6)

    def test_bm25_scores_strictly_non_negative(self) -> None:
        """Querying RobustBM25Okapi yields scores that are strictly non-negative for all documents."""
        corpus = [
            ["maternal", "and", "child", "health"],
            ["urban", "health", "centre"],
            ["diagnostic", "laboratory", "services"],
        ]
        model = RobustBM25Okapi(corpus)
        scores = model.get_scores(["health", "maternal"])

        assert len(scores) == 3
        for score in scores:
            assert score >= 0.0
        # The first doc has both 'health' and 'maternal', should score highest
        assert scores[0] > scores[1]
        assert scores[0] > scores[2]

    def test_term_frequency_increases_score_monotonically(self) -> None:
        """A document with more occurrences of a query term scores higher than one with fewer."""
        corpus = [
            ["vaccine"],
            ["vaccine", "vaccine", "vaccine"],
        ]
        model = RobustBM25Okapi(corpus)
        scores = model.get_scores(["vaccine"])

        assert scores[1] > scores[0]
        assert scores[0] > 0.0


class TestBM25QueryNormalization:
    """Test suite for deterministic BM25 query normalization."""

    def test_query_normalization_filters_question_stopwords(
        self, synthetic_verified_chunks: list[DocumentChunk]
    ) -> None:
        """Query normalization filters conversational question words while keeping content terms."""
        retriever = BM25Retriever(
            chunks=synthetic_verified_chunks,
            normalize_query=True,
        )
        assert retriever.normalize_query is True
        assert "what" in retriever.query_stopwords
        assert "iphs" in retriever.query_stopwords

        # "What are the maternal health services under IPHS 2022?" should rank maternal chunk first
        results = retriever.search("What are the maternal health services under IPHS 2022?")
        assert len(results) > 0
        assert "maternal" in results[0].chunk.text.lower()

    def test_query_normalization_disabled_flag(
        self, synthetic_verified_chunks: list[DocumentChunk]
    ) -> None:
        """When normalize_query=False, raw tokens including stopwords are used."""
        retriever = BM25Retriever(
            chunks=synthetic_verified_chunks,
            normalize_query=False,
        )
        assert retriever.normalize_query is False
        results = retriever.search("maternal")
        assert len(results) > 0

    def test_all_stopwords_fallback_to_raw_tokens(
        self, synthetic_verified_chunks: list[DocumentChunk]
    ) -> None:
        """If all query tokens are stopwords, fallback to raw tokens rather than returning empty."""
        retriever = BM25Retriever(
            chunks=synthetic_verified_chunks,
            normalize_query=True,
        )
        # "what is the" contains only stopwords; should not raise or crash
        results = retriever.search("what is the")
        # May or may not match corpus depending on whether "the" or "is" exists in corpus, but must not crash
        assert isinstance(results, list)

    def test_custom_stopwords_configuration(
        self, synthetic_verified_chunks: list[DocumentChunk]
    ) -> None:
        """Custom stopwords set can be supplied to override defaults."""
        custom_stops = frozenset({"customword", "filterme"})
        retriever = BM25Retriever(
            chunks=synthetic_verified_chunks,
            normalize_query=True,
            query_stopwords=custom_stops,
        )
        assert retriever.query_stopwords == custom_stops

    def test_query_stopwords_type_validation(self) -> None:
        """Invalid types for normalize_query or query_stopwords raise TypeError."""
        with pytest.raises(TypeError):
            BM25Retriever(normalize_query="true")  # type: ignore[arg-type]

        with pytest.raises(TypeError):
            BM25Retriever(query_stopwords=["not", "a", "set"])  # type: ignore[arg-type]
