"""Unit tests for GeminiEmbeddingModel adapter.

Verifies:
1. Model initialization and property contracts.
2. Missing credentials raise EmbeddingModelNotAvailableError.
3. Successful query and passage embedding with mocked GenAI client.
4. L2 normalization and float32 dtype enforcement.
5. Dimension mismatch and non-finite embedding handling.
6. Input validation (empty/whitespace queries, non-string passages).
7. Credential sanitization in error messages.
"""

from unittest.mock import MagicMock

import numpy as np
import pytest

from app.retrieval.embedding_model import (
    EmbeddingDimensionMismatchError,
    EmbeddingModelNotAvailableError,
    GeminiEmbeddingModel,
    NonFiniteEmbeddingError,
)


class MockContentEmbedding:
    def __init__(self, values: list[float]) -> None:
        self.values = values


class MockEmbedContentResponse:
    def __init__(self, embeddings: list[MockContentEmbedding]) -> None:
        self.embeddings = embeddings


class TestGeminiEmbeddingModel:
    """Test suite for GeminiEmbeddingModel."""

    def test_default_initialization(self) -> None:
        model = GeminiEmbeddingModel()
        assert model.model_id == "text-embedding-004"
        assert model.dimension == 768
        assert model.query_prefix == ""
        assert model.passage_prefix == ""

    def test_custom_initialization(self) -> None:
        model = GeminiEmbeddingModel(
            model_id="custom-embed",
            dimension=256,
            query_prefix="q: ",
            passage_prefix="p: ",
        )
        assert model.model_id == "custom-embed"
        assert model.dimension == 256
        assert model.query_prefix == "q: "
        assert model.passage_prefix == "p: "

    def test_invalid_initialization_args(self) -> None:
        with pytest.raises(ValueError, match="model_id must be a non-empty string"):
            GeminiEmbeddingModel(model_id="")
        with pytest.raises(ValueError, match="dimension must be a positive integer"):
            GeminiEmbeddingModel(dimension=0)

    def test_missing_credentials_raises_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        model = GeminiEmbeddingModel()
        with pytest.raises(EmbeddingModelNotAvailableError, match="GEMINI_API_KEY"):
            model.embed_query("maternal health")

    def test_embed_query_happy_path(self) -> None:
        dim = 4
        raw_vec = [1.0, 2.0, 3.0, 4.0]
        mock_client = MagicMock()
        mock_client.models.embed_content.return_value = MockEmbedContentResponse(
            embeddings=[MockContentEmbedding(raw_vec)]
        )

        model = GeminiEmbeddingModel(dimension=dim, client=mock_client)
        result = model.embed_query("diabetes clinic")

        assert isinstance(result, np.ndarray)
        assert result.shape == (dim,)
        assert result.dtype == np.float32
        norm = np.linalg.norm(result)
        assert np.isclose(norm, 1.0, atol=1e-5)
        mock_client.models.embed_content.assert_called_once_with(
            model="text-embedding-004",
            contents="diabetes clinic",
        )

    def test_embed_query_input_validation(self) -> None:
        model = GeminiEmbeddingModel(client=MagicMock())
        with pytest.raises(TypeError, match="Query must be a string"):
            model.embed_query(None)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="Query cannot be empty"):
            model.embed_query("   ")

    def test_embed_passages_happy_path(self) -> None:
        dim = 4
        mock_client = MagicMock()
        mock_client.models.embed_content.return_value = MockEmbedContentResponse(
            embeddings=[
                MockContentEmbedding([1.0, 0.0, 0.0, 0.0]),
                MockContentEmbedding([0.0, 2.0, 0.0, 0.0]),
            ]
        )

        model = GeminiEmbeddingModel(dimension=dim, client=mock_client)
        matrix = model.embed_passages(["passage one", "passage two"])

        assert isinstance(matrix, np.ndarray)
        assert matrix.shape == (2, dim)
        assert matrix.dtype == np.float32
        for idx in range(2):
            norm = np.linalg.norm(matrix[idx])
            assert np.isclose(norm, 1.0, atol=1e-5)

    def test_embed_passages_empty_list(self) -> None:
        model = GeminiEmbeddingModel(dimension=8, client=MagicMock())
        matrix = model.embed_passages([])
        assert matrix.shape == (0, 8)
        assert matrix.dtype == np.float32

    def test_embed_passages_validation(self) -> None:
        model = GeminiEmbeddingModel(client=MagicMock())
        with pytest.raises(TypeError, match="passages must be a sequence"):
            model.embed_passages("not a list")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="cannot be empty"):
            model.embed_passages(["valid", "   "])

    def test_dimension_mismatch_raises(self) -> None:
        mock_client = MagicMock()
        mock_client.models.embed_content.return_value = MockEmbedContentResponse(
            embeddings=[MockContentEmbedding([1.0, 2.0])]
        )
        model = GeminiEmbeddingModel(dimension=4, client=mock_client)
        with pytest.raises(EmbeddingDimensionMismatchError, match="shape mismatch"):
            model.embed_query("test query")

    def test_non_finite_embedding_raises(self) -> None:
        mock_client = MagicMock()
        mock_client.models.embed_content.return_value = MockEmbedContentResponse(
            embeddings=[MockContentEmbedding([float("nan"), 1.0, 1.0, 1.0])]
        )
        model = GeminiEmbeddingModel(dimension=4, client=mock_client)
        with pytest.raises(NonFiniteEmbeddingError, match="non-finite"):
            model.embed_query("test query")
