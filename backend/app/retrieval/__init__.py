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
from app.retrieval.semantic_retriever import SemanticRetriever
from app.schemas.retrieval import BM25SearchResult, SemanticSearchResult

__all__ = [
    "BM25Retriever",
    "BM25SearchResult",
    "EmbeddingDimensionMismatchError",
    "EmbeddingInferenceError",
    "EmbeddingModel",
    "EmbeddingModelError",
    "EmbeddingModelLoadError",
    "EmbeddingModelNotAvailableError",
    "FakeEmbeddingModel",
    "NonFiniteEmbeddingError",
    "RobustBM25Okapi",
    "SemanticRetriever",
    "SemanticSearchResult",
    "SentenceTransformerEmbeddingModel",
    "tokenize",
]
