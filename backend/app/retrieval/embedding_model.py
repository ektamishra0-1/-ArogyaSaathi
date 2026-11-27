"""ArogyaSaathi Embedding Model Interfaces and Implementations.

Defines the abstract interface for dense multilingual embedding models,
the production adapter for intfloat/multilingual-e5-small using sentence-transformers,
and a deterministic fake embedding model for offline testing without network access.

E5 EMBEDDING SPECIFICATION & PREFIX CONVENTIONS:
The E5 family of models (such as intfloat/multilingual-e5-small) was trained with
explicit task-specific prefixes:
- Search Queries: Must be prefixed with "query: " (e.g. "query: maternal health")
- Document Passages: Must be prefixed with "passage: " (e.g. "passage: Sub-Health Centre...")
Failing to include these prefixes significantly degrades retrieval accuracy because
the model expects the prefix token sequence to condition the dense vector representation.

GOVERNANCE & TRUST PRINCIPLES:
1. Dense vector embeddings represent statistical latent semantic proximity only;
   they do NOT verify clinical validity, official authority, or healthcare accuracy.
2. Models must NEVER be loaded at module import time. Loading must be deferred until
   explicitly requested.
3. No network calls or weights downloads may occur during regular unit tests.
4. Failures during model loading or inference must be surfaced via explicit typed
   exceptions. Random vectors or fabricated embeddings must NEVER be returned.
"""

import hashlib
import importlib
import logging
import math
import os
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


# ==============================================================================
# 1. Typed Exception Hierarchy
# ==============================================================================


class EmbeddingModelError(Exception):
    """Base exception for all embedding model operations."""


class EmbeddingModelNotAvailableError(EmbeddingModelError):
    """Raised when the embedding library (e.g. sentence-transformers) is not installed."""


class EmbeddingModelLoadError(EmbeddingModelError):
    """Raised when model weights or artifacts fail to load."""


class EmbeddingInferenceError(EmbeddingModelError):
    """Raised when forward-pass inference or encoding fails."""


class EmbeddingDimensionMismatchError(EmbeddingModelError):
    """Raised when generated embeddings do not match the expected model dimension."""


class NonFiniteEmbeddingError(EmbeddingModelError):
    """Raised when embeddings contain non-finite values (NaN, +inf, -inf) or zero norm."""


# ==============================================================================
# 2. Embedding Model Abstract Interface
# ==============================================================================


class EmbeddingModel(ABC):
    """Abstract interface for dense text embedding models.

    Encapsulates model identity, dimension, prefix conventions, and vector
    generation so underlying embedding libraries (sentence-transformers, ONNX, etc.)
    can be swapped without changing retriever logic.
    """

    @property
    @abstractmethod
    def model_id(self) -> str:
        """Stable identifier or HuggingFace repository ID of the model."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Fixed dimensionality of output embedding vectors (e.g. 384 for e5-small)."""

    @property
    @abstractmethod
    def query_prefix(self) -> str:
        """Prefix required for search queries (e.g. 'query: ')."""

    @property
    @abstractmethod
    def passage_prefix(self) -> str:
        """Prefix required for corpus document passages (e.g. 'passage: ')."""

    @abstractmethod
    def embed_query(self, query: str) -> np.ndarray:
        """Generate an L2-normalized 1D dense embedding for a search query.

        Args:
            query: The raw search query string.

        Returns:
            A 1D numpy array of shape (dimension,) with dtype float32, L2-normalized.

        Raises:
            TypeError: If query is not a string.
            ValueError: If query is empty or whitespace-only.
            EmbeddingModelError: If model loading, inference, or validation fails.
        """

    @abstractmethod
    def embed_passages(self, passages: Sequence[str]) -> np.ndarray:
        """Generate L2-normalized dense embeddings for a sequence of document passages.

        Args:
            passages: A sequence of passage text strings.

        Returns:
            A 2D numpy array of shape (len(passages), dimension) with dtype float32,
            where each row is L2-normalized. Returns empty (0, dimension) array if passages is empty.

        Raises:
            TypeError: If passages is not a sequence or contains non-string items.
            ValueError: If any passage is empty or whitespace-only.
            EmbeddingModelError: If model loading, inference, or validation fails.
        """


# ==============================================================================
# 3. Production Adapter: SentenceTransformerEmbeddingModel
# ==============================================================================


class SentenceTransformerEmbeddingModel(EmbeddingModel):
    """Production embedding model adapter wrapping sentence-transformers.

    Candidate model: intfloat/multilingual-e5-small (384 dimensions, supports English,
    Hindi, Marathi, and 90+ languages).

    CRITICAL SAFETY RULES:
    1. Deferred Loading: The underlying model is NOT loaded at import time.
       It is loaded lazily on the first embed call or upon an explicit load() invocation.
    2. Strict Validation: Vector dimensions, finite numbers, and non-zero norms are validated.
    3. Prefix Enforcement: E5 task prefixes ('query: ' and 'passage: ') are applied automatically.
    4. Explicit Failures: If sentence-transformers is missing or weights cannot be loaded,
       explicit typed exceptions are raised. Random vectors are never generated.
    """

    DEFAULT_MODEL_ID = "intfloat/multilingual-e5-small"
    DEFAULT_DIMENSION = 384
    DEFAULT_QUERY_PREFIX = "query: "
    DEFAULT_PASSAGE_PREFIX = "passage: "

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        dimension: int = DEFAULT_DIMENSION,
        query_prefix: str = DEFAULT_QUERY_PREFIX,
        passage_prefix: str = DEFAULT_PASSAGE_PREFIX,
        device: str | None = None,
        normalize_embeddings: bool = True,
    ) -> None:
        """Initialize the sentence-transformers model adapter configuration.

        Args:
            model_id: HuggingFace model repository ID or local path.
            dimension: Expected output vector dimension.
            query_prefix: Task prefix for queries.
            passage_prefix: Task prefix for passages.
            device: Target device ('cpu', 'cuda', 'mps', or None for auto).
            normalize_embeddings: Whether to return L2-normalized vectors (default True).
        """
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty string.")
        if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension <= 0:
            raise ValueError("dimension must be a positive integer.")

        self._model_id = model_id
        self._dimension = dimension
        self._query_prefix = query_prefix
        self._passage_prefix = passage_prefix
        self._device = device
        self._normalize_embeddings = normalize_embeddings
        self._model: Any = None

    @property
    def model_id(self) -> str:
        """Stable identifier or HuggingFace repository ID of the model."""
        return self._model_id

    @property
    def dimension(self) -> int:
        """Fixed dimensionality of output embedding vectors."""
        return self._dimension

    @property
    def query_prefix(self) -> str:
        """Prefix required for search queries."""
        return self._query_prefix

    @property
    def passage_prefix(self) -> str:
        """Prefix required for corpus document passages."""
        return self._passage_prefix

    @property
    def is_loaded(self) -> bool:
        """Whether the underlying sentence-transformers model is currently loaded in memory."""
        return self._model is not None

    def load(self) -> None:
        """Load the sentence-transformers model into memory.

        Raises:
            EmbeddingModelNotAvailableError: If sentence-transformers is not installed.
            EmbeddingModelLoadError: If loading model weights fails.
            EmbeddingDimensionMismatchError: If the loaded model's dimension differs from expected.
        """
        if self._model is not None:
            return

        try:
            st_module = importlib.import_module("sentence_transformers")
        except ImportError as exc:
            raise EmbeddingModelNotAvailableError(
                f"sentence-transformers is required to load '{self._model_id}'. "
                "Install with: pip install 'arogyasaathi-backend[embeddings]' or pip install sentence-transformers."
            ) from exc

        SentenceTransformer = st_module.SentenceTransformer

        try:
            logger.info("Loading sentence-transformers embedding model '%s'...", self._model_id)
            kwargs: dict[str, Any] = {}
            if self._device is not None:
                kwargs["device"] = self._device
            self._model = SentenceTransformer(self._model_id, **kwargs)
        except Exception as exc:
            raise EmbeddingModelLoadError(
                f"Failed to load sentence-transformers model '{self._model_id}': {exc}"
            ) from exc

        # Verify dimension
        try:
            actual_dim = self._model.get_sentence_embedding_dimension()
            if actual_dim is not None and actual_dim != self._dimension:
                raise EmbeddingDimensionMismatchError(
                    f"Model '{self._model_id}' dimension mismatch: expected {self._dimension}, "
                    f"got {actual_dim}."
                )
        except Exception as exc:
            if isinstance(exc, EmbeddingDimensionMismatchError):
                raise
            logger.warning(
                "Could not dynamically query dimension for model '%s': %s", self._model_id, exc
            )

    def _ensure_loaded(self) -> None:
        """Ensure the model is loaded prior to inference."""
        if self._model is None:
            self.load()

    def _validate_and_normalize(self, vector: np.ndarray) -> np.ndarray:
        """Validate finite values, check dimension, and ensure L2 normalization."""
        if not np.all(np.isfinite(vector)):
            raise NonFiniteEmbeddingError(
                "Generated embedding contains non-finite values (NaN or Inf)."
            )

        norm = float(np.linalg.norm(vector))
        if norm <= 0.0 or math.isclose(norm, 0.0, abs_tol=1e-12):
            raise NonFiniteEmbeddingError("Generated embedding has zero norm.")

        if self._normalize_embeddings:
            return (vector / norm).astype(np.float32)
        return vector.astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Generate an L2-normalized 1D dense embedding for a search query.

        Applies query_prefix automatically.
        """
        if not isinstance(query, str):
            raise TypeError(f"Query must be a string, got {type(query).__name__}.")
        if not query.strip():
            raise ValueError("Query cannot be empty or whitespace-only.")

        self._ensure_loaded()
        prefixed_query = f"{self._query_prefix}{query.strip()}"

        try:
            raw_output = self._model.encode(
                prefixed_query,
                normalize_embeddings=self._normalize_embeddings,
                convert_to_numpy=True,
            )
        except Exception as exc:
            raise EmbeddingInferenceError(
                f"Inference failed while embedding query with model '{self._model_id}': {exc}"
            ) from exc

        vec = np.asarray(raw_output, dtype=np.float32).squeeze()
        if vec.shape != (self._dimension,):
            raise EmbeddingDimensionMismatchError(
                f"Query embedding shape mismatch: expected ({self._dimension},), got {vec.shape}."
            )

        return self._validate_and_normalize(vec)

    def embed_passages(self, passages: Sequence[str]) -> np.ndarray:
        """Generate L2-normalized dense embeddings for a sequence of document passages.

        Applies passage_prefix automatically to each passage.
        """
        if not isinstance(passages, Sequence) or isinstance(passages, (str, bytes)):
            raise TypeError(
                f"passages must be a sequence of strings, got {type(passages).__name__}."
            )

        if len(passages) == 0:
            return np.empty((0, self._dimension), dtype=np.float32)

        for idx, passage in enumerate(passages):
            if not isinstance(passage, str):
                raise TypeError(
                    f"Passage at index {idx} must be a string, got {type(passage).__name__}."
                )
            if not passage.strip():
                raise ValueError(f"Passage at index {idx} cannot be empty or whitespace-only.")

        self._ensure_loaded()
        prefixed_passages = [f"{self._passage_prefix}{p.strip()}" for p in passages]

        try:
            raw_output = self._model.encode(
                prefixed_passages,
                normalize_embeddings=self._normalize_embeddings,
                convert_to_numpy=True,
            )
        except Exception as exc:
            raise EmbeddingInferenceError(
                f"Inference failed while embedding passages with model '{self._model_id}': {exc}"
            ) from exc

        matrix = np.asarray(raw_output, dtype=np.float32)
        if matrix.shape != (len(passages), self._dimension):
            raise EmbeddingDimensionMismatchError(
                f"Passage embeddings shape mismatch: expected ({len(passages)}, {self._dimension}), "
                f"got {matrix.shape}."
            )

        if not np.all(np.isfinite(matrix)):
            raise NonFiniteEmbeddingError(
                "Generated passage embeddings contain non-finite values (NaN or Inf)."
            )

        # Normalize each row
        normalized_rows: list[np.ndarray] = []
        for idx in range(len(passages)):
            row = matrix[idx]
            norm = float(np.linalg.norm(row))
            if norm <= 0.0 or math.isclose(norm, 0.0, abs_tol=1e-12):
                raise NonFiniteEmbeddingError(f"Passage embedding at index {idx} has zero norm.")
            normalized_rows.append(row / norm if self._normalize_embeddings else row)

        return np.stack(normalized_rows, axis=0).astype(np.float32)


# ==============================================================================
# 4. Fake / Test Double: FakeEmbeddingModel
# ==============================================================================


class FakeEmbeddingModel(EmbeddingModel):
    """Deterministic, 100% offline fake embedding model for tests.

    Provides reproducible dense embeddings without requiring sentence-transformers,
    PyTorch, or network downloads. Embeddings are generated deterministically from
    SHA-256 hashes of input text or from an explicit dictionary of preset vectors.

    Features for testing:
    - Verifies that query_prefix and passage_prefix are applied.
    - Records call history (last_queries, last_passages, call_count).
    - Can simulate load failures, inference failures, dimension mismatches,
      non-finite values (NaN/Inf), or zero norms.
    """

    def __init__(
        self,
        dimension: int = 384,
        model_id: str = "fake-multilingual-e5-small",
        query_prefix: str = "query: ",
        passage_prefix: str = "passage: ",
        fixed_embeddings: Mapping[str, Sequence[float]] | None = None,
        simulate_load_failure: bool = False,
        simulate_inference_failure: bool = False,
        simulate_dimension_mismatch: bool = False,
        simulate_non_finite_values: bool = False,
        simulate_zero_norm: bool = False,
    ) -> None:
        """Initialize the fake embedding model."""
        if dimension <= 0:
            raise ValueError(f"dimension must be positive, got {dimension}.")

        self._dimension = dimension
        self._model_id = model_id
        self._query_prefix = query_prefix
        self._passage_prefix = passage_prefix
        self._fixed_embeddings = (
            {k: np.asarray(v, dtype=np.float32) for k, v in fixed_embeddings.items()}
            if fixed_embeddings is not None
            else None
        )

        # Simulation flags
        self.simulate_load_failure = simulate_load_failure
        self.simulate_inference_failure = simulate_inference_failure
        self.simulate_dimension_mismatch = simulate_dimension_mismatch
        self.simulate_non_finite_values = simulate_non_finite_values
        self.simulate_zero_norm = simulate_zero_norm

        # Call telemetry for test assertions
        self.recorded_queries: list[str] = []
        self.recorded_passages: list[str] = []
        self.query_call_count = 0
        self.passage_call_count = 0

    @property
    def model_id(self) -> str:
        """Stable identifier of the model."""
        return self._model_id

    @property
    def dimension(self) -> int:
        """Fixed dimensionality of output embedding vectors."""
        return self._dimension

    @property
    def query_prefix(self) -> str:
        """Prefix required for search queries."""
        return self._query_prefix

    @property
    def passage_prefix(self) -> str:
        """Prefix required for corpus document passages."""
        return self._passage_prefix

    def _generate_vector(self, text: str) -> np.ndarray:
        """Generate a deterministic unit vector for arbitrary text."""
        if self.simulate_inference_failure:
            raise EmbeddingInferenceError("Simulated inference failure in FakeEmbeddingModel.")

        if self.simulate_dimension_mismatch:
            return np.ones(self._dimension + 10, dtype=np.float32)

        if self.simulate_non_finite_values:
            vec = np.ones(self._dimension, dtype=np.float32)
            vec[0] = float("nan")
            return vec

        if self.simulate_zero_norm:
            return np.zeros(self._dimension, dtype=np.float32)

        if self._fixed_embeddings is not None and text in self._fixed_embeddings:
            vec = self._fixed_embeddings[text].copy()
            norm = float(np.linalg.norm(vec))
            if norm > 0.0:
                vec = vec / norm
            return vec.astype(np.float32)

        # Deterministic pseudo-random generation using SHA-256
        values: list[float] = []
        counter = 0
        while len(values) < self._dimension:
            seed = f"{text}_{counter}".encode()
            digest = hashlib.sha256(seed).digest()
            for i in range(0, 32, 4):
                int_val = int.from_bytes(digest[i : i + 4], byteorder="big", signed=True)
                values.append(int_val / 2147483648.0)
            counter += 1

        vec = np.array(values[: self._dimension], dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec = vec / norm
        return vec.astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Generate an L2-normalized 1D dense embedding for a search query."""
        if not isinstance(query, str):
            raise TypeError(f"Query must be a string, got {type(query).__name__}.")
        if not query.strip():
            raise ValueError("Query cannot be empty or whitespace-only.")

        if self.simulate_load_failure:
            raise EmbeddingModelLoadError("Simulated model load failure in FakeEmbeddingModel.")

        self.query_call_count += 1
        prefixed_query = f"{self._query_prefix}{query.strip()}"
        self.recorded_queries.append(prefixed_query)

        vec = self._generate_vector(prefixed_query)
        if vec.shape != (self._dimension,):
            raise EmbeddingDimensionMismatchError(
                f"Generated query embedding shape {vec.shape} != expected ({self._dimension},)."
            )
        if not np.all(np.isfinite(vec)):
            raise NonFiniteEmbeddingError("Generated query embedding contains non-finite values.")
        norm = float(np.linalg.norm(vec))
        if norm <= 0.0:
            raise NonFiniteEmbeddingError("Generated query embedding has zero norm.")

        return vec

    def embed_passages(self, passages: Sequence[str]) -> np.ndarray:
        """Generate L2-normalized dense embeddings for a sequence of document passages."""
        if not isinstance(passages, Sequence) or isinstance(passages, (str, bytes)):
            raise TypeError(
                f"passages must be a sequence of strings, got {type(passages).__name__}."
            )

        if len(passages) == 0:
            return np.empty((0, self._dimension), dtype=np.float32)

        if self.simulate_load_failure:
            raise EmbeddingModelLoadError("Simulated model load failure in FakeEmbeddingModel.")

        for idx, passage in enumerate(passages):
            if not isinstance(passage, str):
                raise TypeError(
                    f"Passage at index {idx} must be a string, got {type(passage).__name__}."
                )
            if not passage.strip():
                raise ValueError(f"Passage at index {idx} cannot be empty or whitespace-only.")

        self.passage_call_count += 1
        rows: list[np.ndarray] = []
        for passage in passages:
            prefixed = f"{self._passage_prefix}{passage.strip()}"
            self.recorded_passages.append(prefixed)
            vec = self._generate_vector(prefixed)
            if vec.shape != (self._dimension,):
                raise EmbeddingDimensionMismatchError(
                    f"Generated passage embedding shape {vec.shape} != expected ({self._dimension},)."
                )
            if not np.all(np.isfinite(vec)):
                raise NonFiniteEmbeddingError(
                    "Generated passage embedding contains non-finite values."
                )
            norm = float(np.linalg.norm(vec))
            if norm <= 0.0:
                raise NonFiniteEmbeddingError("Generated passage embedding has zero norm.")
            rows.append(vec)

        return np.stack(rows, axis=0).astype(np.float32)


# ==============================================================================
# 5. Production Adapter: GeminiEmbeddingModel
# ==============================================================================


class GeminiEmbeddingModel(EmbeddingModel):
    """Production embedding model adapter wrapping Google Gemini GenAI text-embedding-004.

    Generates dense embeddings via the official google-genai SDK.
    Credentials are read strictly from the GEMINI_API_KEY environment variable.
    Supports dependency-injected client for reproducible unit testing.
    """

    DEFAULT_MODEL_ID = "text-embedding-004"
    DEFAULT_DIMENSION = 768
    DEFAULT_QUERY_PREFIX = ""
    DEFAULT_PASSAGE_PREFIX = ""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        dimension: int = DEFAULT_DIMENSION,
        query_prefix: str = DEFAULT_QUERY_PREFIX,
        passage_prefix: str = DEFAULT_PASSAGE_PREFIX,
        client: Any = None,
        normalize_embeddings: bool = True,
    ) -> None:
        """Initialize the GeminiEmbeddingModel adapter.

        Args:
            model_id: Gemini embedding model name (default: text-embedding-004).
            dimension: Expected embedding vector dimension (default: 768).
            query_prefix: Optional query prefix string.
            passage_prefix: Optional passage prefix string.
            client: Optional injected GenAI client for offline/unit tests.
            normalize_embeddings: Whether to return L2-normalized vectors (default True).
        """
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty string.")
        if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension <= 0:
            raise ValueError("dimension must be a positive integer.")

        self._model_id = model_id.strip()
        self._dimension = dimension
        self._query_prefix = query_prefix
        self._passage_prefix = passage_prefix
        self._client = client
        self._normalize_embeddings = normalize_embeddings

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def query_prefix(self) -> str:
        return self._query_prefix

    @property
    def passage_prefix(self) -> str:
        return self._passage_prefix

    def _get_or_create_client(self) -> Any:
        if self._client is not None:
            return self._client

        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise EmbeddingModelNotAvailableError(
                "GEMINI_API_KEY environment variable is not set or empty. "
                "A valid Gemini API key is required to use GeminiEmbeddingModel."
            )

        try:
            from google import genai

            return genai.Client(api_key=api_key)
        except ImportError as exc:
            raise EmbeddingModelNotAvailableError(
                "The 'google-genai' package is required for GeminiEmbeddingModel. "
                "Install with: pip install google-genai"
            ) from exc
        except Exception as exc:
            from app.synthesis.providers.gemini import sanitize_error_message

            sanitized = sanitize_error_message(str(exc), extra_key=api_key)
            raise EmbeddingModelLoadError(
                f"Failed to initialize GenAI client: {sanitized}"
            ) from None

    def _validate_and_normalize(self, vector: np.ndarray) -> np.ndarray:
        if not np.all(np.isfinite(vector)):
            raise NonFiniteEmbeddingError(
                "Generated embedding contains non-finite values (NaN or Inf)."
            )
        norm = float(np.linalg.norm(vector))
        if norm <= 0.0 or math.isclose(norm, 0.0, abs_tol=1e-12):
            raise NonFiniteEmbeddingError("Generated embedding has zero norm.")

        if self._normalize_embeddings:
            return (vector / norm).astype(np.float32)
        return vector.astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Generate an L2-normalized 1D dense embedding for a search query."""
        if not isinstance(query, str):
            raise TypeError(f"Query must be a string, got {type(query).__name__}.")
        if not query.strip():
            raise ValueError("Query cannot be empty or whitespace-only.")

        client = self._get_or_create_client()
        prefixed_query = f"{self._query_prefix}{query.strip()}"

        try:
            response = client.models.embed_content(
                model=self._model_id,
                contents=prefixed_query,
            )
            embeddings = getattr(response, "embeddings", None)
            if not embeddings:
                raise EmbeddingInferenceError("Gemini API returned no embeddings.")
            values = getattr(embeddings[0], "values", None)
            if values is None:
                raise EmbeddingInferenceError("Gemini embedding values are None.")
            vec = np.asarray(values, dtype=np.float32)
        except Exception as exc:
            if isinstance(exc, (EmbeddingModelError, TypeError, ValueError)):
                raise
            from app.synthesis.providers.gemini import sanitize_error_message

            raise EmbeddingInferenceError(
                f"Gemini embedding inference failed: {sanitize_error_message(str(exc))}"
            ) from None

        if vec.shape != (self._dimension,):
            raise EmbeddingDimensionMismatchError(
                f"Query embedding shape mismatch: expected ({self._dimension},), got {vec.shape}."
            )

        return self._validate_and_normalize(vec)

    def embed_passages(self, passages: Sequence[str]) -> np.ndarray:
        """Generate L2-normalized dense embeddings for a sequence of document passages."""
        if not isinstance(passages, Sequence) or isinstance(passages, (str, bytes)):
            raise TypeError(
                f"passages must be a sequence of strings, got {type(passages).__name__}."
            )

        if len(passages) == 0:
            return np.empty((0, self._dimension), dtype=np.float32)

        for idx, passage in enumerate(passages):
            if not isinstance(passage, str):
                raise TypeError(
                    f"Passage at index {idx} must be a string, got {type(passage).__name__}."
                )
            if not passage.strip():
                raise ValueError(f"Passage at index {idx} cannot be empty or whitespace-only.")

        client = self._get_or_create_client()
        prefixed = [f"{self._passage_prefix}{p.strip()}" for p in passages]

        try:
            response = client.models.embed_content(
                model=self._model_id,
                contents=prefixed,
            )
            embeddings = getattr(response, "embeddings", None)
            if not embeddings or len(embeddings) != len(passages):
                raise EmbeddingInferenceError(
                    f"Gemini API returned {len(embeddings) if embeddings else 0} embeddings, "
                    f"expected {len(passages)}."
                )
            matrix = np.asarray([e.values for e in embeddings], dtype=np.float32)
        except Exception as exc:
            if isinstance(exc, (EmbeddingModelError, TypeError, ValueError)):
                raise
            from app.synthesis.providers.gemini import sanitize_error_message

            raise EmbeddingInferenceError(
                f"Gemini embedding batch inference failed: {sanitize_error_message(str(exc))}"
            ) from None

        if matrix.shape != (len(passages), self._dimension):
            raise EmbeddingDimensionMismatchError(
                f"Passage embeddings shape mismatch: expected ({len(passages)}, {self._dimension}), "
                f"got {matrix.shape}."
            )

        if not np.all(np.isfinite(matrix)):
            raise NonFiniteEmbeddingError(
                "Generated passage embeddings contain non-finite values."
            )

        normalized_rows: list[np.ndarray] = []
        for idx in range(len(passages)):
            row = matrix[idx]
            norm = float(np.linalg.norm(row))
            if norm <= 0.0 or math.isclose(norm, 0.0, abs_tol=1e-12):
                raise NonFiniteEmbeddingError(f"Passage embedding at index {idx} has zero norm.")
            normalized_rows.append(row / norm if self._normalize_embeddings else row)

        return np.stack(normalized_rows, axis=0).astype(np.float32)
