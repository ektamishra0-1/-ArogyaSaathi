"""ArogyaSaathi Hybrid Retrieval Component using Reciprocal Rank Fusion (RRF).

Combines lexical keyword matching (BM25Retriever) and dense semantic vector
retrieval (SemanticRetriever) using Reciprocal Rank Fusion (RRF):
    RRF_score(d) = sum(w_i / (k + rank_i))
where rank_i is the 1-based rank returned by component i, k is a configurable
positive smoothing constant (default 60), and w_i is a non-negative component weight.

IMPORTANT GOVERNANCE AND TRUST PRINCIPLES:
1. Hybrid retrieval combines lexical keyword frequencies and dense semantic latent
   proximity. A high RRF score indicates statistical convergence between keyword
   matching and semantic representations; it does NOT provide clinical diagnosis,
   medical reasoning, or official policy certification.
2. Unverified, unindexed, or synthetic documents are strictly excluded from
   retrieval results by default to prevent unverified advice from reaching users.
3. Provenance metadata (document ID, title, source URL, page number, official status,
   verification status, and indexing status) is strictly preserved. A document is
   NEVER elevated to verified status simply because both retrievers returned it.
4. Conflicting chunks sharing a chunk_id with divergent text or provenance are
   never silently merged; they are rejected with an explicit ConflictingChunkError.
5. All ranking and tie-breaking is deterministic across runs.
6. Returned search results contain independent deep copies of DocumentChunk objects,
   ensuring callers cannot mutate internal retriever or index state.
7. Component failures are not silently swallowed by default; exceptions propagate
   directly to preserve error context unless explicit partial-result mode is enabled.
"""

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass

from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.semantic_retriever import SemanticRetriever
from app.schemas.documents import DocumentChunk
from app.schemas.retrieval import (
    BM25SearchResult,
    HybridSearchResponse,
    HybridSearchResult,
    SemanticSearchResult,
)

logger = logging.getLogger(__name__)


# ==============================================================================
# 1. Typed Exception Hierarchy
# ==============================================================================


class HybridRetrievalError(Exception):
    """Base exception for hybrid retrieval operations."""


class ConflictingChunkError(HybridRetrievalError, ValueError):
    """Raised when results share a chunk_id but differ in text or provenance."""


class PartialRetrievalFailureError(HybridRetrievalError):
    """Raised when underlying retrievers fail and allow_partial_results cannot satisfy the query."""


# ==============================================================================
# 2. Internal Candidate State Tracking
# ==============================================================================


@dataclass
class _CandidateState:
    """Internal accumulator for Reciprocal Rank Fusion candidate scoring."""

    chunk: DocumentChunk
    rrf_score: float
    bm25_rank: int | None = None
    semantic_rank: int | None = None
    bm25_score: float | None = None
    semantic_score: float | None = None


# ==============================================================================
# 3. HybridRetriever Implementation
# ==============================================================================


class HybridRetriever:
    """Combines BM25 and Semantic retrievers using Reciprocal Rank Fusion (RRF).

    Provides safe, deterministic hybrid retrieval over verified public-health guidance with:
    - Reciprocal Rank Fusion combining BM25 and semantic rank positions.
    - Configurable RRF constant k (default 60) and independent component weights.
    - Strict defense-in-depth trust verification (unverified/synthetic chunks excluded).
    - Complete provenance preservation (source ranks and scores tracked).
    - Strict conflict detection: divergent chunks sharing an ID raise ConflictingChunkError.
    - Component-level deduplication: prevents duplicate entries within a single retriever
      from double-counting toward the RRF score.
    - Stable, deterministic tie-breaking across runs.
    - Immutability: returned results encapsulate independent deep copies of chunks.
    - Transparent failure handling: component failures propagate by default unless
      allow_partial_results is explicitly opted into.
    """

    DEFAULT_K: int = 60
    DEFAULT_BM25_WEIGHT: float = 1.0
    DEFAULT_SEMANTIC_WEIGHT: float = 1.0

    def __init__(
        self,
        bm25_retriever: BM25Retriever,
        semantic_retriever: SemanticRetriever,
        *,
        k: int = DEFAULT_K,
        bm25_weight: float = DEFAULT_BM25_WEIGHT,
        semantic_weight: float = DEFAULT_SEMANTIC_WEIGHT,
        allow_unverified_dev_chunks: bool | None = None,
        offline_evaluation_mode: bool | None = None,
    ) -> None:
        """Initialize the HybridRetriever with BM25 and Semantic retriever instances.

        Args:
            bm25_retriever: An initialized BM25Retriever instance.
            semantic_retriever: An initialized SemanticRetriever instance.
            k: Reciprocal Rank Fusion smoothing constant (positive integer, default 60).
            bm25_weight: Non-negative weight multiplier for BM25 ranks (default 1.0).
            semantic_weight: Non-negative weight multiplier for semantic ranks (default 1.0).
            allow_unverified_dev_chunks: Optional development opt-in allowing unverified
                chunks in local testing. If None, inherits True if either underlying retriever
                permits unverified dev chunks; otherwise False.
            offline_evaluation_mode: Optional flag for offline candidate evaluation of
                verified chunks before production index-store promotion. If None, inherits
                True if either underlying retriever has offline_evaluation_mode=True; otherwise False.

        Raises:
            TypeError: If retrievers, k, weights, or opt-in flags are of invalid types.
            ValueError: If k <= 0, weights are negative/non-finite, or flags conflict.
        """
        if not isinstance(bm25_retriever, BM25Retriever):
            raise TypeError(
                f"bm25_retriever must be an instance of BM25Retriever, got {type(bm25_retriever).__name__}."
            )

        if not isinstance(semantic_retriever, SemanticRetriever):
            raise TypeError(
                f"semantic_retriever must be an instance of SemanticRetriever, got {type(semantic_retriever).__name__}."
            )

        self._validate_k(k)
        self._validate_weights(bm25_weight, semantic_weight)

        if allow_unverified_dev_chunks is not None and not isinstance(
            allow_unverified_dev_chunks, bool
        ):
            raise TypeError(
                f"allow_unverified_dev_chunks must be a boolean or None, got {type(allow_unverified_dev_chunks).__name__}."
            )

        if offline_evaluation_mode is not None and not isinstance(offline_evaluation_mode, bool):
            raise TypeError(
                f"offline_evaluation_mode must be a boolean or None, got {type(offline_evaluation_mode).__name__}."
            )

        self._bm25_retriever = bm25_retriever
        self._semantic_retriever = semantic_retriever
        self._k = k
        self._bm25_weight = float(bm25_weight)
        self._semantic_weight = float(semantic_weight)

        if allow_unverified_dev_chunks is not None:
            self._allow_unverified_dev_chunks = allow_unverified_dev_chunks
        else:
            self._allow_unverified_dev_chunks = (
                self._bm25_retriever.allow_unverified_dev_chunks
                or self._semantic_retriever.allow_unverified_dev_chunks
            )

        if offline_evaluation_mode is not None:
            self._offline_evaluation_mode = offline_evaluation_mode
        else:
            self._offline_evaluation_mode = (
                self._bm25_retriever.offline_evaluation_mode
                or self._semantic_retriever.offline_evaluation_mode
            )

        if self._allow_unverified_dev_chunks and self._offline_evaluation_mode:
            raise ValueError(
                "Cannot enable both allow_unverified_dev_chunks and offline_evaluation_mode."
            )

        if self._allow_unverified_dev_chunks:
            logger.warning(
                "DEVELOPMENT OPT-IN ACTIVE: HybridRetriever is accepting unverified/synthetic chunks. "
                "THIS MUST NEVER BE ENABLED IN PRODUCTION."
            )
        elif self._offline_evaluation_mode:
            logger.info(
                "OFFLINE EVALUATION MODE ACTIVE: HybridRetriever is evaluating verified candidate chunks "
                "prior to production index promotion. Production trust status remains unindexed."
            )

    @property
    def bm25_retriever(self) -> BM25Retriever:
        """The underlying BM25 retriever instance."""
        return self._bm25_retriever

    @property
    def semantic_retriever(self) -> SemanticRetriever:
        """The underlying semantic retriever instance."""
        return self._semantic_retriever

    @property
    def k(self) -> int:
        """Configured Reciprocal Rank Fusion constant k."""
        return self._k

    @property
    def bm25_weight(self) -> float:
        """Configured BM25 component weight."""
        return self._bm25_weight

    @property
    def semantic_weight(self) -> float:
        """Configured semantic component weight."""
        return self._semantic_weight

    @property
    def allow_unverified_dev_chunks(self) -> bool:
        """Whether development/test mode for unverified chunks is active."""
        return self._allow_unverified_dev_chunks

    @property
    def offline_evaluation_mode(self) -> bool:
        """Whether explicitly labelled offline candidate evaluation mode is active."""
        return self._offline_evaluation_mode

    @staticmethod
    def _validate_k(k: int) -> None:
        """Validate RRF constant k."""
        if isinstance(k, bool) or not isinstance(k, int):
            raise TypeError(f"k must be an integer, got {type(k).__name__}.")
        if k <= 0:
            raise ValueError(f"k must be a positive integer, got {k}.")

    @staticmethod
    def _validate_weights(bm25_weight: float, semantic_weight: float) -> None:
        """Validate BM25 and semantic weights."""
        if isinstance(bm25_weight, bool) or not isinstance(bm25_weight, (int, float)):
            raise TypeError(
                f"bm25_weight must be a float or int, got {type(bm25_weight).__name__}."
            )
        if isinstance(semantic_weight, bool) or not isinstance(semantic_weight, (int, float)):
            raise TypeError(
                f"semantic_weight must be a float or int, got {type(semantic_weight).__name__}."
            )

        if not math.isfinite(bm25_weight) or bm25_weight < 0.0:
            raise ValueError(
                f"bm25_weight must be a finite, non-negative number, got {bm25_weight}."
            )
        if not math.isfinite(semantic_weight) or semantic_weight < 0.0:
            raise ValueError(
                f"semantic_weight must be a finite, non-negative number, got {semantic_weight}."
            )

        if bm25_weight == 0.0 and semantic_weight == 0.0:
            raise ValueError("At least one component weight must be positive.")

    def _is_chunk_trusted(self, chunk: DocumentChunk) -> bool:
        """Check whether a chunk satisfies production trust and verification requirements."""
        if self._allow_unverified_dev_chunks:
            return True
        if self._offline_evaluation_mode:
            return chunk.is_official_document and chunk.is_verified
        return chunk.is_official_document and chunk.is_verified and chunk.is_indexed

    def combine_results(
        self,
        bm25_results: Sequence[BM25SearchResult] | None,
        semantic_results: Sequence[SemanticSearchResult] | None,
        *,
        k: int | None = None,
        bm25_weight: float | None = None,
        semantic_weight: float | None = None,
        top_k: int = 5,
    ) -> list[HybridSearchResult]:
        """Fuse BM25 and Semantic search results using Reciprocal Rank Fusion (RRF).

        Deterministic fusion policy:
        1. RRF Scoring: Each chunk receives score = sum(w_i / (k + rank_i)) using 1-based ranks.
        2. Identical Deduplication: Chunks present in both result lists are fused into a single
           result combining their RRF contributions, recording both bm25_rank and semantic_rank.
        3. Conflict Detection: Chunks sharing a chunk_id with differing text or provenance
           raise ConflictingChunkError. They are never silently merged.
        4. Component Deduplication: If a component list returns duplicate identical chunk_ids,
           only the best (lowest 1-based) rank is counted to prevent artificial score inflation.
        5. Trust Filtering: In production mode, chunks marked as unverified, unofficial, or
           unindexed are excluded.
        6. Deterministic Ordering: Tied scores are broken deterministically by:
           (document_id ASC, page_number ASC, chunk_index ASC, chunk_id ASC).
        7. Truncation: Top top_k candidates are returned with independent deep copies of chunks.

        Args:
            bm25_results: Optional sequence of BM25SearchResult objects (or None).
            semantic_results: Optional sequence of SemanticSearchResult objects (or None).
            k: Optional query-level override for RRF constant k.
            bm25_weight: Optional query-level override for BM25 weight.
            semantic_weight: Optional query-level override for semantic weight.
            top_k: Maximum number of ranked results to return (positive integer, default 5).

        Returns:
            A list of ranked HybridSearchResult objects ordered from highest to lowest RRF score.

        Raises:
            TypeError: If input sequences, k, weights, or top_k are of invalid types.
            ValueError: If ranks, k, weights, or top_k violate boundary constraints.
            ConflictingChunkError: If results share a chunk_id with conflicting content/provenance.
        """
        eff_k = self._k if k is None else k
        self._validate_k(eff_k)

        eff_bm25_weight = self._bm25_weight if bm25_weight is None else float(bm25_weight)
        eff_semantic_weight = (
            self._semantic_weight if semantic_weight is None else float(semantic_weight)
        )
        self._validate_weights(eff_bm25_weight, eff_semantic_weight)

        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise TypeError(f"top_k must be an integer, got {type(top_k).__name__}.")
        if top_k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {top_k}.")

        candidates: dict[str, _CandidateState] = {}

        # ----------------------------------------------------------------------
        # 1. Process BM25 Results
        # ----------------------------------------------------------------------
        if bm25_results is not None and eff_bm25_weight > 0.0:
            if not isinstance(bm25_results, Sequence) or isinstance(bm25_results, (str, bytes)):
                raise TypeError(
                    f"bm25_results must be a sequence of BM25SearchResult objects, got {type(bm25_results).__name__}."
                )

            seen_in_bm25: dict[str, BM25SearchResult] = {}
            for idx, bm25_res in enumerate(bm25_results):
                if not isinstance(bm25_res, BM25SearchResult):
                    raise TypeError(
                        f"Item at index {idx} in bm25_results is not a BM25SearchResult, got {type(bm25_res).__name__}."
                    )

                if (
                    isinstance(bm25_res.rank, bool)
                    or not isinstance(bm25_res.rank, int)
                    or bm25_res.rank < 1
                ):
                    raise ValueError(
                        f"BM25 result for chunk '{bm25_res.chunk_id}' has invalid rank {bm25_res.rank}. "
                        "Rank must be an integer >= 1."
                    )

                # Component-level duplicate check
                if bm25_res.chunk_id in seen_in_bm25:
                    existing_bm25 = seen_in_bm25[bm25_res.chunk_id]
                    if existing_bm25.chunk != bm25_res.chunk:
                        raise ConflictingChunkError(
                            f"Conflicting duplicate chunk detected in BM25 results for chunk_id '{bm25_res.chunk_id}'. "
                            f"Existing chunk from document '{existing_bm25.document_id}' differs from incoming chunk."
                        )
                    # Ignore identical duplicate in BM25 to prevent double-counting
                    continue

                seen_in_bm25[bm25_res.chunk_id] = bm25_res

                # Trust verification filter
                if not self._is_chunk_trusted(bm25_res.chunk):
                    logger.debug(
                        "Excluding untrusted chunk '%s' from BM25 results in hybrid retrieval.",
                        bm25_res.chunk_id,
                    )
                    continue

                score_contrib = eff_bm25_weight / (eff_k + bm25_res.rank)
                candidates[bm25_res.chunk_id] = _CandidateState(
                    chunk=bm25_res.chunk,
                    rrf_score=score_contrib,
                    bm25_rank=bm25_res.rank,
                    semantic_rank=None,
                    bm25_score=bm25_res.score,
                    semantic_score=None,
                )

        # ----------------------------------------------------------------------
        # 2. Process Semantic Results
        # ----------------------------------------------------------------------
        if semantic_results is not None and eff_semantic_weight > 0.0:
            if not isinstance(semantic_results, Sequence) or isinstance(
                semantic_results, (str, bytes)
            ):
                raise TypeError(
                    f"semantic_results must be a sequence of SemanticSearchResult objects, got {type(semantic_results).__name__}."
                )

            seen_in_semantic: dict[str, SemanticSearchResult] = {}
            for idx, sem_res in enumerate(semantic_results):
                if not isinstance(sem_res, SemanticSearchResult):
                    raise TypeError(
                        f"Item at index {idx} in semantic_results is not a SemanticSearchResult, got {type(sem_res).__name__}."
                    )

                if (
                    isinstance(sem_res.rank, bool)
                    or not isinstance(sem_res.rank, int)
                    or sem_res.rank < 1
                ):
                    raise ValueError(
                        f"Semantic result for chunk '{sem_res.chunk_id}' has invalid rank {sem_res.rank}. "
                        "Rank must be an integer >= 1."
                    )

                # Component-level duplicate check
                if sem_res.chunk_id in seen_in_semantic:
                    existing_semantic = seen_in_semantic[sem_res.chunk_id]
                    if existing_semantic.chunk != sem_res.chunk:
                        raise ConflictingChunkError(
                            f"Conflicting duplicate chunk detected in semantic results for chunk_id '{sem_res.chunk_id}'. "
                            f"Existing chunk from document '{existing_semantic.document_id}' differs from incoming chunk."
                        )
                    # Ignore identical duplicate in semantic to prevent double-counting
                    continue

                seen_in_semantic[sem_res.chunk_id] = sem_res

                # Trust verification filter
                if not self._is_chunk_trusted(sem_res.chunk):
                    logger.debug(
                        "Excluding untrusted chunk '%s' from semantic results in hybrid retrieval.",
                        sem_res.chunk_id,
                    )
                    continue

                score_contrib = eff_semantic_weight / (eff_k + sem_res.rank)

                if sem_res.chunk_id in candidates:
                    existing_cand = candidates[sem_res.chunk_id]
                    # Verify chunks from BM25 and Semantic are identical
                    if existing_cand.chunk != sem_res.chunk:
                        raise ConflictingChunkError(
                            f"Conflicting chunk detected between BM25 and semantic results for chunk_id '{sem_res.chunk_id}'. "
                            f"BM25 chunk from document '{existing_cand.chunk.document_id}' differs from semantic chunk."
                        )
                    # Fuse RRF score for identical chunk
                    existing_cand.rrf_score += score_contrib
                    existing_cand.semantic_rank = sem_res.rank
                    existing_cand.semantic_score = sem_res.score
                else:
                    candidates[sem_res.chunk_id] = _CandidateState(
                        chunk=sem_res.chunk,
                        rrf_score=score_contrib,
                        bm25_rank=None,
                        semantic_rank=sem_res.rank,
                        bm25_score=None,
                        semantic_score=sem_res.score,
                    )

        if not candidates:
            return []

        # ----------------------------------------------------------------------
        # 3. Deterministic Sorting & Tie-Breaking
        # ----------------------------------------------------------------------
        candidate_list = list(candidates.values())
        candidate_list.sort(
            key=lambda c: (
                -c.rrf_score,
                c.chunk.document_id,
                c.chunk.page_number,
                c.chunk.chunk_index,
                c.chunk.chunk_id,
            )
        )

        # ----------------------------------------------------------------------
        # 4. Truncation and Immutability Enforcement
        # ----------------------------------------------------------------------
        top_candidates = candidate_list[:top_k]
        results: list[HybridSearchResult] = []

        for rank, cand in enumerate(top_candidates, start=1):
            results.append(
                HybridSearchResult(
                    chunk=cand.chunk.model_copy(deep=True),
                    score=cand.rrf_score,
                    rank=rank,
                    bm25_rank=cand.bm25_rank,
                    semantic_rank=cand.semantic_rank,
                    bm25_score=cand.bm25_score,
                    semantic_score=cand.semantic_score,
                )
            )

        return results

    def search_with_status(
        self,
        query: str,
        *,
        top_k: int = 5,
        k: int | None = None,
        bm25_weight: float | None = None,
        semantic_weight: float | None = None,
        candidate_top_k: int | None = None,
        allow_partial_results: bool = False,
    ) -> HybridSearchResponse:
        """Perform hybrid retrieval with explicit execution status tracking.

        Distinguishes complete searches from partial searches caused by component
        failures when allow_partial_results=True.

        Args:
            query: The search query string.
            top_k: Maximum number of ranked hybrid results to return (positive integer, default 5).
            k: Optional query-level override for RRF constant k.
            bm25_weight: Optional query-level override for BM25 component weight.
            semantic_weight: Optional query-level override for semantic component weight.
            candidate_top_k: Optional number of candidate results to request from each underlying
                component retriever before fusion (defaults to top_k).
            allow_partial_results: Whether to permit retrieval to succeed if one of the
                component retrievers fails. Defaults to False (strict failure propagation).

        Returns:
            A HybridSearchResponse containing:
            - results: List of ranked HybridSearchResult objects ordered by RRF score.
            - is_partial: True if one active component failed and was omitted; False if complete.
            - failed_components: List of failed component names (e.g., ["bm25"]).

        Raises:
            TypeError: If parameters are of invalid types.
            ValueError: If parameters violate boundary constraints.
            ConflictingChunkError: If conflicting chunks are returned for the same chunk_id.
            PartialRetrievalFailureError: If allow_partial_results is True but all active components fail.
            Exception: Any exception raised by an underlying retriever if allow_partial_results is False.
        """
        if not isinstance(query, str):
            raise TypeError(f"Search query must be a string, got {type(query).__name__}.")

        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise TypeError(f"top_k must be an integer, got {type(top_k).__name__}.")
        if top_k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {top_k}.")

        if not isinstance(allow_partial_results, bool):
            raise TypeError(
                f"allow_partial_results must be a boolean, got {type(allow_partial_results).__name__}."
            )

        # Blank query yields empty results with complete status
        if not query.strip():
            return HybridSearchResponse(
                results=[],
                is_partial=False,
                failed_components=[],
            )

        # Validate candidate depth
        fetch_k = top_k if candidate_top_k is None else candidate_top_k
        if isinstance(fetch_k, bool) or not isinstance(fetch_k, int):
            raise TypeError(
                f"candidate_top_k must be an integer or None, got {type(fetch_k).__name__}."
            )
        if fetch_k <= 0:
            raise ValueError(f"candidate_top_k must be a positive integer, got {fetch_k}.")

        eff_bm25_weight = self._bm25_weight if bm25_weight is None else float(bm25_weight)
        eff_semantic_weight = (
            self._semantic_weight if semantic_weight is None else float(semantic_weight)
        )
        self._validate_weights(eff_bm25_weight, eff_semantic_weight)

        bm25_results: list[BM25SearchResult] | None = None
        semantic_results: list[SemanticSearchResult] | None = None
        bm25_error: Exception | None = None
        semantic_error: Exception | None = None

        # Execute BM25 search if BM25 weight > 0
        if eff_bm25_weight > 0.0:
            try:
                bm25_results = self._bm25_retriever.search(query, top_k=fetch_k)
            except Exception as exc:
                if not allow_partial_results:
                    raise
                logger.warning(
                    "BM25 retrieval failed with allow_partial_results=True: %s. "
                    "Proceeding with semantic-only retrieval.",
                    exc,
                )
                bm25_error = exc

        # Execute Semantic search if semantic weight > 0
        if eff_semantic_weight > 0.0:
            try:
                semantic_results = self._semantic_retriever.search(query, top_k=fetch_k)
            except Exception as exc:
                if not allow_partial_results:
                    raise
                logger.warning(
                    "Semantic retrieval failed with allow_partial_results=True: %s. "
                    "Proceeding with BM25-only retrieval.",
                    exc,
                )
                semantic_error = exc

        failed_components: list[str] = []
        if bm25_error is not None:
            failed_components.append("bm25")
        if semantic_error is not None:
            failed_components.append("semantic")

        active_components: list[str] = []
        if eff_bm25_weight > 0.0:
            active_components.append("bm25")
        if eff_semantic_weight > 0.0:
            active_components.append("semantic")

        # If partial results were enabled, but all active components failed, raise
        if (
            allow_partial_results
            and failed_components
            and set(failed_components) >= set(active_components)
        ):
            raise PartialRetrievalFailureError(
                f"All active retrieval components failed: "
                f"BM25 ({bm25_error}), semantic ({semantic_error})."
            )

        results = self.combine_results(
            bm25_results=bm25_results,
            semantic_results=semantic_results,
            k=k,
            bm25_weight=bm25_weight,
            semantic_weight=semantic_weight,
            top_k=top_k,
        )

        return HybridSearchResponse(
            results=results,
            is_partial=bool(failed_components),
            failed_components=failed_components,
        )

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        k: int | None = None,
        bm25_weight: float | None = None,
        semantic_weight: float | None = None,
        candidate_top_k: int | None = None,
        allow_partial_results: bool = False,
    ) -> list[HybridSearchResult]:
        """Perform hybrid retrieval over BM25 and Semantic vector indices.

        Args:
            query: The search query string.
            top_k: Maximum number of ranked hybrid results to return (positive integer, default 5).
            k: Optional query-level override for RRF constant k.
            bm25_weight: Optional query-level override for BM25 component weight.
            semantic_weight: Optional query-level override for semantic component weight.
            candidate_top_k: Optional number of candidate results to request from each underlying
                component retriever before fusion (defaults to top_k).
            allow_partial_results: Whether to permit retrieval to succeed if one of the
                component retrievers fails. Defaults to False (strict failure propagation).

        Returns:
            A list of ranked HybridSearchResult objects ordered from highest to lowest RRF score.
            Returns an empty list if the query is blank or no candidates are found.

        Raises:
            TypeError: If parameters are of invalid types.
            ValueError: If parameters violate boundary constraints.
            ConflictingChunkError: If conflicting chunks are returned for the same chunk_id.
            PartialRetrievalFailureError: If allow_partial_results is True but all active components fail.
            Exception: Any exception raised by an underlying retriever if allow_partial_results is False.
        """
        response = self.search_with_status(
            query,
            top_k=top_k,
            k=k,
            bm25_weight=bm25_weight,
            semantic_weight=semantic_weight,
            candidate_top_k=candidate_top_k,
            allow_partial_results=allow_partial_results,
        )
        return response.results
