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
    NonFiniteEmbeddingError,
    SentenceTransformerEmbeddingModel,
)
from app.retrieval.hybrid_retriever import (
    ConflictingChunkError,
    HybridRetrievalError,
    HybridRetriever,
    PartialRetrievalFailureError,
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
    "HybridRetrievalError",
    "HybridRetriever",
    "HybridSearchResponse",
    "HybridSearchResult",
    "NonFiniteEmbeddingError",
    "PartialRetrievalFailureError",
    "RetrievalEvaluator",
    "RobustBM25Okapi",
    "SemanticRetriever",
    "SemanticSearchResult",
    "SentenceTransformerEmbeddingModel",
    "run_evaluation",
    "tokenize",
]
