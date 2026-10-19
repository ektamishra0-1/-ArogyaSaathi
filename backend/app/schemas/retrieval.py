"""ArogyaSaathi Retrieval Schemas.

Defines typed models for retrieval outputs, rankings, and preserved
document provenance.
"""

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.schemas.documents import DocumentChunk


class BM25SearchResult(BaseModel):
    """Ranked search result produced by BM25 keyword retrieval.

    Encapsulates the matched DocumentChunk, the calculated non-negative BM25
    relevance score, and the 1-based rank ordering.

    SAFETY AND GOVERNANCE NOTICE:
    BM25 is a purely syntactic, lexical matching algorithm. A high BM25 score
    indicates token frequency and document length statistics only; it does NOT
    guarantee medical accuracy, clinical validity, or official policy compliance.
    """

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=False,
        frozen=True,
    )

    chunk: DocumentChunk = Field(
        ...,
        description="The matching source DocumentChunk with fully preserved provenance.",
    )
    score: float = Field(
        ...,
        ge=0.0,
        description="Non-negative BM25 lexical relevance score.",
    )
    rank: int = Field(
        ...,
        ge=1,
        description="One-based rank in the search result ordering (1 = top match).",
    )

    @property
    def chunk_id(self) -> str:
        """Deterministic identifier of the matching chunk."""
        return self.chunk.chunk_id

    @property
    def document_id(self) -> str:
        """Stable identifier of the originating source document."""
        return self.chunk.document_id

    @property
    def document_title(self) -> str:
        """Official title of the originating source document."""
        return self.chunk.document_title

    @property
    def page_number(self) -> int:
        """One-based page number within the source PDF document."""
        return self.chunk.page_number

    @property
    def source_url(self) -> str:
        """Authoritative source URL of the parent document."""
        return self.chunk.source_url

    @property
    def is_official_document(self) -> bool:
        """Whether the chunk originates from an official government publication."""
        return self.chunk.is_official_document

    @property
    def is_verified(self) -> bool:
        """Whether the chunk's parent document has been verified against official records."""
        return self.chunk.is_verified

    @property
    def is_indexed(self) -> bool:
        """Whether the chunk belongs to an indexed document in the retrieval store."""
        return self.chunk.is_indexed

    @property
    def text(self) -> str:
        """Exact text content of the retrieved chunk."""
        return self.chunk.text

    @property
    def character_count(self) -> int:
        """Total character count of the retrieved chunk text."""
        return self.chunk.character_count

    @property
    def chunk_index(self) -> int:
        """Zero-based sequence index of this chunk within the originating page."""
        return self.chunk.chunk_index


class SemanticSearchResult(BaseModel):
    """Ranked search result produced by semantic vector embedding retrieval.

    Encapsulates the matched DocumentChunk, the calculated cosine similarity score
    in the range [-1.0, 1.0], and the 1-based rank ordering.

    SAFETY AND GOVERNANCE NOTICE:
    Semantic retrieval uses dense vector embeddings to calculate geometric proximity
    in a shared latent space. A high similarity score indicates latent semantic
    affinity only; it does NOT guarantee medical accuracy, clinical validity,
    or official policy compliance. Evidence retrieved via semantic matching must
    undergo rigorous downstream verification before informing user guidance.
    """

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=False,
        frozen=True,
    )

    chunk: DocumentChunk = Field(
        ...,
        description="The matching source DocumentChunk with fully preserved provenance.",
    )
    score: float = Field(
        ...,
        ge=-1.0,
        le=1.0,
        description="Cosine similarity score in the range [-1.0, 1.0].",
    )
    rank: int = Field(
        ...,
        ge=1,
        description="One-based rank in the search result ordering (1 = top match).",
    )

    @property
    def chunk_id(self) -> str:
        """Deterministic identifier of the matching chunk."""
        return self.chunk.chunk_id

    @property
    def document_id(self) -> str:
        """Stable identifier of the originating source document."""
        return self.chunk.document_id

    @property
    def document_title(self) -> str:
        """Official title of the originating source document."""
        return self.chunk.document_title

    @property
    def page_number(self) -> int:
        """One-based page number within the source PDF document."""
        return self.chunk.page_number

    @property
    def source_url(self) -> str:
        """Authoritative source URL of the parent document."""
        return self.chunk.source_url

    @property
    def is_official_document(self) -> bool:
        """Whether the chunk originates from an official government publication."""
        return self.chunk.is_official_document

    @property
    def is_verified(self) -> bool:
        """Whether the chunk's parent document has been verified against official records."""
        return self.chunk.is_verified

    @property
    def is_indexed(self) -> bool:
        """Whether the chunk belongs to an indexed document in the retrieval store."""
        return self.chunk.is_indexed

    @property
    def text(self) -> str:
        """Exact text content of the retrieved chunk."""
        return self.chunk.text

    @property
    def character_count(self) -> int:
        """Total character count of the retrieved chunk text."""
        return self.chunk.character_count

    @property
    def chunk_index(self) -> int:
        """Zero-based sequence index of this chunk within the originating page."""
        return self.chunk.chunk_index


class HybridSearchResult(BaseModel):
    """Ranked search result produced by hybrid Reciprocal Rank Fusion (RRF) retrieval.

    Combines lexical BM25 keyword matching and dense semantic vector retrieval
    using the RRF scoring formula:
        RRF_score(chunk) = sum(w_i / (k + rank_i))
    where rank_i is the 1-based rank from retrieval component i, k is the RRF constant,
    and w_i is the non-negative component weight.

    SAFETY AND GOVERNANCE NOTICE:
    Hybrid retrieval fuses statistical lexical frequencies and latent geometric
    proximity scores. A high RRF score indicates statistical convergence between
    keyword matching and semantic representations; it does NOT guarantee clinical
    validity, medical accuracy, or official policy compliance. Evidence retrieved
    via hybrid matching must undergo rigorous downstream clinical validation before
    informing user guidance.
    """

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=False,
        frozen=True,
    )

    chunk: DocumentChunk = Field(
        ...,
        description="The matching source DocumentChunk with fully preserved provenance.",
    )
    score: float = Field(
        ...,
        ge=0.0,
        description="Reciprocal Rank Fusion (RRF) combined relevance score.",
    )
    rank: int = Field(
        ...,
        ge=1,
        description="One-based rank in the hybrid fused search result ordering (1 = top match).",
    )
    bm25_rank: int | None = Field(
        default=None,
        ge=1,
        description="One-based rank in BM25 lexical retrieval results, or None if not returned by BM25.",
    )
    semantic_rank: int | None = Field(
        default=None,
        ge=1,
        description="One-based rank in semantic vector retrieval results, or None if not returned by semantic search.",
    )
    bm25_score: float | None = Field(
        default=None,
        ge=0.0,
        description="Raw BM25 lexical relevance score from component retriever, if present.",
    )
    semantic_score: float | None = Field(
        default=None,
        ge=-1.0,
        le=1.0,
        description="Raw cosine similarity score from component retriever, if present.",
    )

    @property
    def chunk_id(self) -> str:
        """Deterministic identifier of the matching chunk."""
        return self.chunk.chunk_id

    @property
    def document_id(self) -> str:
        """Stable identifier of the originating source document."""
        return self.chunk.document_id

    @property
    def document_title(self) -> str:
        """Official title of the originating source document."""
        return self.chunk.document_title

    @property
    def page_number(self) -> int:
        """One-based page number within the source PDF document."""
        return self.chunk.page_number

    @property
    def source_url(self) -> str:
        """Authoritative source URL of the parent document."""
        return self.chunk.source_url

    @property
    def is_official_document(self) -> bool:
        """Whether the chunk originates from an official government publication."""
        return self.chunk.is_official_document

    @property
    def is_verified(self) -> bool:
        """Whether the chunk's parent document has been verified against official records."""
        return self.chunk.is_verified

    @property
    def is_indexed(self) -> bool:
        """Whether the chunk belongs to an indexed document in the retrieval store."""
        return self.chunk.is_indexed

    @property
    def text(self) -> str:
        """Exact text content of the retrieved chunk."""
        return self.chunk.text

    @property
    def character_count(self) -> int:
        """Total character count of the retrieved chunk text."""
        return self.chunk.character_count

    @property
    def chunk_index(self) -> int:
        """Zero-based sequence index of this chunk within the originating page."""
        return self.chunk.chunk_index


class HybridSearchResponse(BaseModel):
    """Execution response container for hybrid retrieval with component status tracking.

    Ensures callers can reliably distinguish complete hybrid retrieval from partial
    results when allow_partial_results=True and a component retriever fails.

    Attributes:
        results: Ranked list of fused HybridSearchResult objects ordered by RRF score.
        is_partial: Whether this result set was produced from a subset of active
            retrieval components due to one or more component failures.
        failed_components: List of names of retrieval components that failed during
            execution (e.g., ['bm25'] or ['semantic']). Empty list if all active
            components completed successfully.
    """

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=False,
        frozen=True,
    )

    results: list[HybridSearchResult] = Field(
        default_factory=list,
        description="Ranked list of fused HybridSearchResult objects ordered by RRF score.",
    )
    is_partial: bool = Field(
        default=False,
        description="Whether this result set was produced from a subset of components due to failure.",
    )
    failed_components: list[str] = Field(
        default_factory=list,
        description="Names of retrieval components that encountered runtime failures during search execution.",
    )

    @model_validator(mode="after")
    def validate_partial_consistency(self) -> "HybridSearchResponse":
        """Ensure consistency between is_partial flag and failed_components list."""
        if self.is_partial and not self.failed_components:
            raise ValueError("failed_components must not be empty when is_partial is True.")
        if not self.is_partial and self.failed_components:
            raise ValueError("failed_components must be empty when is_partial is False.")
        return self


__all__ = [
    "BM25SearchResult",
    "HybridSearchResponse",
    "HybridSearchResult",
    "SemanticSearchResult",
]
