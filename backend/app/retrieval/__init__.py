"""ArogyaSaathi Document Retrieval Package.

Provides deterministic, offline lexical (BM25) and dense semantic vector retrieval
components for source-grounded public health navigation.
"""

from app.retrieval.bm25_retriever import BM25Retriever, RobustBM25Okapi, tokenize
from app.retrieval.embedding_model import (
    EmbeddingDimensionMismatchError,
    EmbeddingInferenceError,
    EmbeddingModel,
    EmbeddingModelError,
    EmbeddingModelLoadError,
    EmbeddingModelNotAvailableError,
    FakeEmbeddingModel,
    GeminiEmbeddingModel,
    NonFiniteEmbeddingError,
    SentenceTransformerEmbeddingModel,
)
from app.retrieval.hybrid_retriever import (
    ConflictingChunkError,
    HybridRetrievalError,
    HybridRetriever,
    PartialRetrievalFailureError,
)
from app.retrieval.production_index import (
    EXCLUDED_UNRELIABLE_CHC_PAGES,
    EXCLUDED_UNRELIABLE_PHC_PAGES,
    EXCLUDED_UNRELIABLE_PMJAY_PAGES,
    EXCLUDED_UNRELIABLE_SDH_DH_PAGES,
    OFFICIAL_IPHS_DOCUMENT_IDS,
    OFFICIAL_PRODUCTION_DOCUMENT_IDS,
    OFFICIAL_SCHEME_DOCUMENT_IDS,
    ProductionIndexingError,
    build_production_bm25_retriever,
    create_production_navigation_service,
    load_production_chunks,
    load_production_registry,
)
from app.retrieval.retrieval_evaluator import RetrievalEvaluator, run_evaluation
from app.retrieval.semantic_retriever import SemanticRetriever
from app.schemas.retrieval import (
    BM25SearchResult,
    HybridSearchResponse,
    HybridSearchResult,
    SemanticSearchResult,
)

__all__ = [
    "EXCLUDED_UNRELIABLE_CHC_PAGES",
    "EXCLUDED_UNRELIABLE_PHC_PAGES",
    "EXCLUDED_UNRELIABLE_PMJAY_PAGES",
    "EXCLUDED_UNRELIABLE_SDH_DH_PAGES",
    "OFFICIAL_IPHS_DOCUMENT_IDS",
    "OFFICIAL_PRODUCTION_DOCUMENT_IDS",
    "OFFICIAL_SCHEME_DOCUMENT_IDS",
    "BM25Retriever",
    "BM25SearchResult",
    "ConflictingChunkError",
    "EmbeddingDimensionMismatchError",
    "EmbeddingInferenceError",
    "EmbeddingModel",
    "EmbeddingModelError",
    "EmbeddingModelLoadError",
    "EmbeddingModelNotAvailableError",
    "FakeEmbeddingModel",
    "GeminiEmbeddingModel",
    "HybridRetrievalError",
    "HybridRetriever",
    "HybridSearchResponse",
    "HybridSearchResult",
    "NonFiniteEmbeddingError",
    "PartialRetrievalFailureError",
    "ProductionIndexingError",
    "RetrievalEvaluator",
    "RobustBM25Okapi",
    "SemanticRetriever",
    "SemanticSearchResult",
    "SentenceTransformerEmbeddingModel",
    "build_production_bm25_retriever",
    "create_production_navigation_service",
    "load_production_chunks",
    "load_production_registry",
    "run_evaluation",
    "tokenize",
]
