"""ArogyaSaathi Modular Semantic Vector Retrieval Component.

Provides dense semantic vector retrieval over DocumentChunk objects using
multilingual embedding models (e.g. intfloat/multilingual-e5-small) with cosine
similarity scoring, deterministic tie-breaking, strict provenance preservation,
and independent result immutability.

IMPORTANT GOVERNANCE AND TRUST PRINCIPLES:
1. Semantic retrieval uses vector embeddings to calculate geometric proximity in a
   shared latent representation space; it does NOT provide clinical reasoning,
   diagnostic verification, or medical policy approval.
2. Unverified, unindexed, or synthetic documents are strictly excluded from retrieval
   by default to prevent unauthorized guidance from reaching users.
3. When a DocumentRegistry is provided, all 6 provenance dimensions (document ID,
   title, authoritative source URL, official status, verification status, and
   indexing status) are cross-checked prior to indexing.
4. When initialized without a DocumentRegistry (document_registry=None), the retriever
   cannot independently authenticate manually supplied provenance flags (e.g. detect
   a forged source URL or mismatched title). In that mode, it verifies internal chunk
   consistency only. For production verification, always supply a validated DocumentRegistry.
5. Development/testing opt-in (allow_unverified_dev_chunks=True) permits experimental
   testing with explicit warnings, but NEVER marks unverified content as verified or
   alters source provenance.
6. Similarity ranking and tie-breaking are deterministic across runs.
7. Returned search results contain independent deep copies of DocumentChunk objects,
   ensuring callers cannot mutate internal retriever state.
"""

import logging
import math
from collections.abc import Sequence

import numpy as np

from app.retrieval.embedding_model import (
    EmbeddingDimensionMismatchError,
    EmbeddingModel,
    NonFiniteEmbeddingError,
)
from app.schemas.documents import DocumentChunk, DocumentRegistry
from app.schemas.retrieval import SemanticSearchResult

logger = logging.getLogger(__name__)


class SemanticRetriever:
    """Modular, deterministic semantic vector retriever for DocumentChunk objects.

    Computes dense cosine similarity between search queries and indexed document
    passages using an injected EmbeddingModel implementation.

    Provides safe dense vector search over verified public-health guidance chunks with:
    - Multilingual dense vector representations (English, Hindi, Marathi).
    - Cosine similarity matching over L2-normalized embeddings.
    - Strict verification filtering (unverified/synthetic chunks excluded by default).
    - Complete cross-validation against DocumentRegistry when provided.
    - Stable, deterministic tie-breaking.
    - Safe duplicate chunk ID handling with validation on conflicting data.
    - Complete provenance preservation and independent result immutability.

    SAFETY AND GOVERNANCE NOTICE:
    Semantic retrieval uses vector embeddings to calculate geometric proximity in a
    shared latent space. A high similarity score indicates latent semantic affinity
    only; it does NOT guarantee clinical validity, medical accuracy, or official policy
    compliance. Retrieved evidence must undergo downstream validation before informing
    user guidance.

    PROVENANCE AUTHENTICATION NOTICE:
    When initialized without a DocumentRegistry (document_registry=None), the
    retriever cannot independently authenticate manually supplied provenance
    flags (e.g. detect a forged source URL or mismatched title). In that mode,
    it verifies internal chunk consistency only. For production verification,
    always supply a validated DocumentRegistry.
    """

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        chunks: Sequence[DocumentChunk] | None = None,
        document_registry: DocumentRegistry | None = None,
        allow_unverified_dev_chunks: bool = False,
        offline_evaluation_mode: bool = False,
    ) -> None:
        """Initialize the SemanticRetriever with an embedding model and optional chunks.

        Args:
            embedding_model: The EmbeddingModel instance used for dense vector inference.
            chunks: Optional initial sequence of DocumentChunk objects to index.
            document_registry: Optional DocumentRegistry for cross-verifying chunk provenance.
            allow_unverified_dev_chunks: Development opt-in allowing unverified/synthetic
                chunks to be indexed for local testing. In production, this MUST remain False.
            offline_evaluation_mode: Explicit flag for offline candidate evaluation of
                verified chunks before production index-store promotion. Requires
                allow_unverified_dev_chunks=False and enforces all verification checks.

        Raises:
            TypeError: If embedding_model is not an instance of EmbeddingModel or flags have invalid types.
            ValueError: If conflicting mode flags are enabled.
        """
        if not isinstance(embedding_model, EmbeddingModel):
            raise TypeError(
                f"embedding_model must be an instance of EmbeddingModel, got {type(embedding_model).__name__}."
            )

        if not isinstance(allow_unverified_dev_chunks, bool):
            raise TypeError(
                f"allow_unverified_dev_chunks must be a boolean, got {type(allow_unverified_dev_chunks).__name__}."
            )

        if not isinstance(offline_evaluation_mode, bool):
            raise TypeError(
                f"offline_evaluation_mode must be a boolean, got {type(offline_evaluation_mode).__name__}."
            )

        if allow_unverified_dev_chunks and offline_evaluation_mode:
            raise ValueError(
                "Cannot enable both allow_unverified_dev_chunks and offline_evaluation_mode. "
                "allow_unverified_dev_chunks is for development testing with arbitrary/synthetic chunks, "
                "while offline_evaluation_mode is for evaluating verified candidate chunks prior to index promotion."
            )

        if document_registry is not None and not isinstance(document_registry, DocumentRegistry):
            raise TypeError(
                f"document_registry must be a DocumentRegistry or None, got {type(document_registry).__name__}."
            )

        self._embedding_model = embedding_model
        self._document_registry = document_registry
        self._allow_unverified_dev_chunks = allow_unverified_dev_chunks
        self._offline_evaluation_mode = offline_evaluation_mode

        self._indexed_chunks: list[DocumentChunk] = []
        self._indexed_chunks_by_id: dict[str, DocumentChunk] = {}
        self._passage_embeddings: np.ndarray | None = None

        if self._allow_unverified_dev_chunks:
            logger.warning(
                "DEVELOPMENT OPT-IN ACTIVE: SemanticRetriever is accepting unverified/synthetic chunks. "
                "THIS MUST NEVER BE ENABLED IN PRODUCTION."
            )
        elif self._offline_evaluation_mode:
            logger.info(
                "OFFLINE EVALUATION MODE ACTIVE: Evaluating verified candidate chunks prior to "
                "production index promotion. Production trust status remains unindexed."
            )

        if chunks is not None:
            self.index_chunks(chunks)

    @property
    def embedding_model(self) -> EmbeddingModel:
        """The underlying embedding model used by this retriever."""
        return self._embedding_model

    @property
    def indexed_chunk_count(self) -> int:
        """Total number of unique, trusted DocumentChunks currently indexed."""
        return len(self._indexed_chunks)

    @property
    def embedding_dimension(self) -> int:
        """Dimensionality of the vector space."""
        return self._embedding_model.dimension

    @property
    def allow_unverified_dev_chunks(self) -> bool:
        """Whether development/test mode for unverified chunks is active."""
        return self._allow_unverified_dev_chunks

    @property
    def offline_evaluation_mode(self) -> bool:
        """Whether explicitly labelled offline candidate evaluation mode is active."""
        return self._offline_evaluation_mode

    @property
    def document_registry(self) -> DocumentRegistry | None:
        """Associated DocumentRegistry, if configured."""
        return self._document_registry

    def _is_chunk_trusted(self, chunk: DocumentChunk) -> bool:
        """Check whether a chunk satisfies production trust and verification requirements.

        In production (allow_unverified_dev_chunks=False, offline_evaluation_mode=False):
        - The chunk must be marked as official (not synthetic).
        - The chunk must be marked as verified.
        - The chunk must be marked as indexed.
        - If a document_registry is configured, the parent document must exist,
          be verified, be indexed, not be synthetic, and all chunk provenance fields
          (document_id, document_title, source_url, official, verified, indexed)
          must strictly match the registered document.

        In development opt-in mode (allow_unverified_dev_chunks=True):
        - Any valid DocumentChunk is accepted for testing without mutating metadata.

        In offline evaluation mode (offline_evaluation_mode=True):
        - The chunk must still be official (never synthetic).
        - The chunk must still be verified against an authoritative source.
        - If document_registry is configured, parent document must exist, be official,
          be verified, and match chunk provenance (title, URL).
        - The chunk is NOT required to have is_indexed=True, enabling evaluation of
          candidate chunks prior to production index-store promotion, without mutating
          or falsely claiming production indexing status.
        """
        if self._allow_unverified_dev_chunks:
            return True

        if not chunk.is_official_document:
            return False
        if not chunk.is_verified:
            return False

        if not self._offline_evaluation_mode and not chunk.is_indexed:
            return False

        if self._document_registry is not None:
            doc = self._document_registry.get_document(chunk.document_id)
            if doc is None:
                logger.warning(
                    "Excluding chunk '%s': document_id '%s' not registered.",
                    chunk.chunk_id,
                    chunk.document_id,
                )
                return False

            if doc.is_synthetic_demo or chunk.is_official_document != doc.is_official_document:
                logger.warning(
                    "Excluding chunk '%s': official/synthetic status mismatch with registry document '%s'.",
                    chunk.chunk_id,
                    chunk.document_id,
                )
                return False

            if not doc.is_verified or chunk.is_verified != doc.is_verified:
                logger.warning(
                    "Excluding chunk '%s': verification status mismatch with registry document '%s'.",
                    chunk.chunk_id,
                    chunk.document_id,
                )
                return False

            if not self._offline_evaluation_mode:
                if not doc.is_indexed or chunk.is_indexed != doc.is_indexed:
                    logger.warning(
                        "Excluding chunk '%s': indexing status mismatch with registry document '%s'.",
                        chunk.chunk_id,
                        chunk.document_id,
                    )
                    return False
            else:
                if chunk.is_indexed != doc.is_indexed:
                    logger.warning(
                        "Excluding chunk '%s': chunk indexing flag (%s) does not match registry document '%s' (%s).",
                        chunk.chunk_id,
                        chunk.is_indexed,
                        chunk.document_id,
                        doc.is_indexed,
                    )
                    return False

            if chunk.document_title != doc.title:
                logger.warning(
                    "Excluding chunk '%s': document title mismatch (chunk: '%s', doc: '%s').",
                    chunk.chunk_id,
                    chunk.document_title,
                    doc.title,
                )
                return False

            if chunk.source_url != doc.authoritative_source_url:
                logger.warning(
                    "Excluding chunk '%s': source URL mismatch (chunk: '%s', doc: '%s').",
                    chunk.chunk_id,
                    chunk.source_url,
                    doc.authoritative_source_url,
                )
                return False

        return True

    def index_chunks(self, chunks: Sequence[DocumentChunk]) -> int:
        """Index a collection of DocumentChunk objects into the semantic retrieval store.

        Deduplicates identical chunks by chunk_id, raises ValueError on conflicting
        duplicate chunk_ids with differing text or provenance, applies trust filtering,
        generates dense vector embeddings, and updates the in-memory vector store.
        Does not mutate source chunks.

        Args:
            chunks: A sequence of DocumentChunk objects.

        Returns:
            The number of newly indexed unique, trusted chunks.

        Raises:
            TypeError: If chunks is not a sequence or contains non-DocumentChunk items.
            ValueError: If a duplicate chunk_id is encountered with conflicting text or provenance.
            EmbeddingModelError: If model inference or embedding validation fails.
        """
        if not isinstance(chunks, Sequence) or isinstance(chunks, (str, bytes)):
            raise TypeError(
                f"chunks must be a sequence of DocumentChunk objects, got {type(chunks).__name__}."
            )

        seen_in_batch: dict[str, DocumentChunk] = {}
        trusted_chunks_to_index: list[DocumentChunk] = []

        for idx, chunk in enumerate(chunks):
            if not isinstance(chunk, DocumentChunk):
                raise TypeError(
                    f"Item at index {idx} in chunks is not a DocumentChunk, got {type(chunk).__name__}."
                )

            # Reject empty or whitespace-only passage text
            if not chunk.text or not chunk.text.strip():
                raise ValueError(
                    f"Chunk '{chunk.chunk_id}' at index {idx} contains empty or whitespace-only text."
                )

            # Check if this chunk_id was already seen in the retriever's index or in this batch
            existing_chunk = self._indexed_chunks_by_id.get(chunk.chunk_id) or seen_in_batch.get(
                chunk.chunk_id
            )

            if existing_chunk is not None:
                if existing_chunk == chunk:
                    logger.info(
                        "Deduplicating identical chunk '%s'. Skipping duplicate chunk.",
                        chunk.chunk_id,
                    )
                    continue
                raise ValueError(
                    f"Conflicting duplicate chunk detected for chunk_id '{chunk.chunk_id}'. "
                    f"Existing chunk from document '{existing_chunk.document_id}' (page {existing_chunk.page_number}) "
                    f"differs in text or provenance from incoming chunk from document '{chunk.document_id}' (page {chunk.page_number})."
                )

            if not self._is_chunk_trusted(chunk):
                logger.debug(
                    "Excluding untrusted chunk '%s' (official=%s, verified=%s, indexed=%s).",
                    chunk.chunk_id,
                    chunk.is_official_document,
                    chunk.is_verified,
                    chunk.is_indexed,
                )
                continue

            seen_in_batch[chunk.chunk_id] = chunk
            trusted_chunks_to_index.append(chunk)

        if not trusted_chunks_to_index:
            return 0

        # Generate embeddings for the new trusted passages
        passage_texts = [c.text for c in trusted_chunks_to_index]
        new_embeddings = self._embedding_model.embed_passages(passage_texts)

        # Validate shape and finite numbers
        expected_shape = (len(trusted_chunks_to_index), self._embedding_model.dimension)
        if new_embeddings.shape != expected_shape:
            raise EmbeddingDimensionMismatchError(
                f"Generated passage embeddings shape {new_embeddings.shape} != expected {expected_shape}."
            )
        if not np.all(np.isfinite(new_embeddings)):
            raise NonFiniteEmbeddingError(
                "Generated passage embeddings contain non-finite numbers."
            )

        # Explicitly validate and normalize passage vectors to unit L2 norm
        row_norms = np.linalg.norm(new_embeddings, axis=1, keepdims=True)
        if np.any(row_norms <= 1e-12) or not np.all(np.isfinite(row_norms)):
            raise NonFiniteEmbeddingError(
                "One or more generated passage embeddings have zero or non-finite L2 norm."
            )
        normalized_new_embeddings = (new_embeddings / row_norms).astype(np.float32)

        # Prepare combined embeddings matrix in local variable FIRST
        if self._passage_embeddings is None:
            combined_embeddings = normalized_new_embeddings
        else:
            combined_embeddings = np.vstack([self._passage_embeddings, normalized_new_embeddings])

        # Prepare updated chunk list and ID mapping in local variables
        updated_chunks = list(self._indexed_chunks)
        updated_chunks_by_id = dict(self._indexed_chunks_by_id)

        for chunk in trusted_chunks_to_index:
            updated_chunks.append(chunk)
            updated_chunks_by_id[chunk.chunk_id] = chunk

        # Commit state updates together atomically only after all preparation succeeded
        self._indexed_chunks = updated_chunks
        self._indexed_chunks_by_id = updated_chunks_by_id
        self._passage_embeddings = combined_embeddings

        logger.info(
            "Successfully indexed %d new trusted chunks into semantic retriever (total: %d).",
            len(trusted_chunks_to_index),
            len(self._indexed_chunks),
        )
        return len(trusted_chunks_to_index)

    def search(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float = -1.0,
    ) -> list[SemanticSearchResult]:
        """Perform dense semantic similarity search over indexed chunks.

        Computes cosine similarity between the query embedding and all indexed passage
        embeddings. Applies score thresholding, deterministic tie-breaking, and returns
        deep-copied results.

        Args:
            query: The search query string.
            top_k: Maximum number of ranked results to return (positive integer).
            score_threshold: Minimum cosine similarity score required for inclusion
                (default -1.0, allowing all candidates). Valid range [-1.0, 1.0].

        Returns:
            A list of ranked SemanticSearchResult objects ordered from highest to lowest score.
            Ties are broken deterministically by (document_id, page_number, chunk_index, chunk_id).
            Returns an empty list if the query is blank, the corpus is empty, or no matches
            reach score_threshold. Each result contains an independent deep copy of the chunk.

        Raises:
            TypeError: If query is not a string, top_k is not an int, or score_threshold is invalid.
            ValueError: If top_k <= 0 or score_threshold is not in [-1.0, 1.0].
            EmbeddingModelError: If query embedding inference or validation fails.
        """
        if not isinstance(query, str):
            raise TypeError(f"Search query must be a string, got {type(query).__name__}.")

        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise TypeError(f"top_k must be an integer, got {type(top_k).__name__}.")

        if top_k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {top_k}.")

        if isinstance(score_threshold, bool) or not isinstance(score_threshold, (int, float)):
            raise TypeError(
                f"score_threshold must be a float or int, got {type(score_threshold).__name__}."
            )

        if not math.isfinite(score_threshold) or score_threshold < -1.0 or score_threshold > 1.0:
            raise ValueError(
                f"score_threshold must be a finite number in the range [-1.0, 1.0], got {score_threshold}."
            )

        # Handle blank query or empty corpus
        if not query.strip() or self._passage_embeddings is None or not self._indexed_chunks:
            return []

        # Generate query embedding
        query_vec = self._embedding_model.embed_query(query.strip())

        # Validate query vector
        expected_shape = (self._embedding_model.dimension,)
        if query_vec.shape != expected_shape:
            raise EmbeddingDimensionMismatchError(
                f"Query embedding shape {query_vec.shape} != expected {expected_shape}."
            )
        if not np.all(np.isfinite(query_vec)):
            raise NonFiniteEmbeddingError("Query embedding contains non-finite values.")

        # Explicitly validate and normalize query vector to unit L2 norm
        query_norm = float(np.linalg.norm(query_vec))
        if query_norm <= 1e-12 or not math.isfinite(query_norm):
            raise NonFiniteEmbeddingError("Query embedding has zero or non-finite L2 norm.")
        normalized_query_vec = (query_vec / query_norm).astype(np.float32)

        # Compute mathematically genuine cosine similarities via dot product of unit vectors
        raw_scores = np.dot(self._passage_embeddings, normalized_query_vec)

        # Collect candidate matches reaching score_threshold
        candidates: list[tuple[float, DocumentChunk]] = []
        for idx, chunk in enumerate(self._indexed_chunks):
            raw_score = float(raw_scores[idx])
            # Bound negligible float32 machine epsilon while preserving genuine cosine values
            if raw_score > 1.0:
                score = 1.0
            elif raw_score < -1.0:
                score = -1.0
            else:
                score = raw_score

            if score >= score_threshold:
                candidates.append((score, chunk))

        if not candidates:
            return []

        # Deterministic sorting:
        # 1. Higher similarity score first (-score)
        # 2. Document ID alphabetically
        # 3. Page number ascending
        # 4. Chunk index ascending
        # 5. Chunk ID alphabetically
        candidates.sort(
            key=lambda item: (
                -item[0],
                item[1].document_id,
                item[1].page_number,
                item[1].chunk_index,
                item[1].chunk_id,
            )
        )

        top_candidates = candidates[:top_k]

        # Build results with independent deep copies of chunks to enforce immutability
        results: list[SemanticSearchResult] = []
        for rank, (score, chunk) in enumerate(top_candidates, start=1):
            results.append(
                SemanticSearchResult(
                    chunk=chunk.model_copy(deep=True),
                    score=score,
                    rank=rank,
                )
            )

        return results
