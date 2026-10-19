"""Unit and integration tests for ArogyaSaathi LLM Provider Interface and MockLLMProvider.

Verifies:
1. GenerationConfig validation, boundaries, and immutability.
2. LLMResponse validation, token tracking, and immutability.
3. MockLLMProvider determinism, offline operation, and zero API key requirement.
4. Input validation (FormattedPrompt, raw string, rejection of empty/invalid inputs).
5. Synthetic tagging (is_synthetic=True, is_mock=True, synthetic marker prefix).
6. Fixture resolution (exact match, substring match, longest key precedence).
7. Strict mode behavior (explicit MockProviderError instead of plausible hallucinations).
8. Simulated downstream errors and error handling.
9. Call history recording and introspection.
"""

import pytest
from pydantic import ValidationError

from app.schemas.requests import SupportedLanguage
from app.synthesis.llm_provider import (
    SYNTHETIC_MARKER_PREFIX,
    GenerationConfig,
    InvalidPromptError,
    LLMProvider,
    LLMProviderError,
    LLMResponse,
    MockLLMProvider,
    MockProviderError,
)
from app.synthesis.prompts import FormattedPrompt

# ==============================================================================
# GenerationConfig Tests
# ==============================================================================


class TestGenerationConfig:
    """Verifies schema validation and parameter boundaries of GenerationConfig."""

    def test_default_generation_config(self) -> None:
        cfg = GenerationConfig()
        assert cfg.model == "offline-mock-v1"
        assert cfg.temperature == 0.0
        assert cfg.max_tokens == 1024
        assert cfg.top_p == 1.0
        assert cfg.stop_sequences == []
        assert cfg.seed is None

    def test_custom_valid_config(self) -> None:
        cfg = GenerationConfig(
            model="eval-model-2026",
            temperature=0.7,
            max_tokens=2048,
            top_p=0.9,
            stop_sequences=["###", "\n\nUser:"],
            seed=42,
        )
        assert cfg.model == "eval-model-2026"
        assert cfg.temperature == 0.7
        assert cfg.max_tokens == 2048
        assert cfg.top_p == 0.9
        assert cfg.stop_sequences == ["###", "\n\nUser:"]
        assert cfg.seed == 42

    def test_temperature_boundary_validation(self) -> None:
        with pytest.raises(ValidationError):
            GenerationConfig(temperature=-0.1)
        with pytest.raises(ValidationError):
            GenerationConfig(temperature=2.1)

    def test_max_tokens_boundary_validation(self) -> None:
        with pytest.raises(ValidationError):
            GenerationConfig(max_tokens=0)
        with pytest.raises(ValidationError):
            GenerationConfig(max_tokens=8193)

    def test_top_p_boundary_validation(self) -> None:
        with pytest.raises(ValidationError):
            GenerationConfig(top_p=0.0)
        with pytest.raises(ValidationError):
            GenerationConfig(top_p=1.1)

    def test_empty_model_name_rejected(self) -> None:
        with pytest.raises(ValidationError):
            GenerationConfig(model="")

    def test_extra_fields_forbidden(self) -> None:
        with pytest.raises(ValidationError):
            GenerationConfig(unknown_param="test")  # type: ignore[call-arg]

    def test_frozen_immutability(self) -> None:
        cfg = GenerationConfig()
        with pytest.raises(ValidationError):
            cfg.temperature = 0.5  # type: ignore[misc]


# ==============================================================================
# LLMResponse Tests
# ==============================================================================


class TestLLMResponse:
    """Verifies schema contract and immutability of LLMResponse."""

    def test_valid_llm_response(self) -> None:
        resp = LLMResponse(
            content="Synthetic test answer",
            model_name="offline-mock-v1",
            provider_name="deterministic-mock",
            prompt_tokens=25,
            completion_tokens=10,
            total_tokens=35,
            is_synthetic=True,
            is_mock=True,
            metadata={"test_mode": True},
        )
        assert resp.content == "Synthetic test answer"
        assert resp.model_name == "offline-mock-v1"
        assert resp.provider_name == "deterministic-mock"
        assert resp.prompt_tokens == 25
        assert resp.completion_tokens == 10
        assert resp.total_tokens == 35
        assert resp.finish_reason == "stop"
        assert resp.is_synthetic is True
        assert resp.is_mock is True
        assert resp.metadata["test_mode"] is True

    def test_extra_fields_forbidden(self) -> None:
        with pytest.raises(ValidationError):
            LLMResponse(
                content="test",
                model_name="test",
                provider_name="test",
                unrecognized_field=123,  # type: ignore[call-arg]
            )

    def test_frozen_immutability(self) -> None:
        resp = LLMResponse(
            content="test",
            model_name="test",
            provider_name="test",
        )
        with pytest.raises(ValidationError):
            resp.content = "modified"  # type: ignore[misc]

    def test_exception_hierarchy(self) -> None:
        assert issubclass(MockProviderError, LLMProviderError)
        assert issubclass(InvalidPromptError, LLMProviderError)
        assert issubclass(LLMProviderError, Exception)


# ==============================================================================
# MockLLMProvider Tests
# ==============================================================================


class TestMockLLMProvider:
    """Verifies deterministic offline mock provider behavior."""

    @pytest.fixture
    def mock_provider(self) -> MockLLMProvider:
        return MockLLMProvider()

    @pytest.fixture
    def formatted_prompt(self) -> FormattedPrompt:
        return FormattedPrompt(
            strategy_name="improved_safety_grounded",
            is_production_safe=True,
            system_prompt="System instructions for testing.",
            user_prompt="User query text for testing.",
            full_prompt="System:\nSystem instructions\n\nUser:\nUser query text",
            declared_language=SupportedLanguage.EN,
            total_passages=1,
            metadata={"status": "sufficient_evidence"},
        )

    def test_provider_properties(self, mock_provider: MockLLMProvider) -> None:
        assert isinstance(mock_provider, LLMProvider)
        assert mock_provider.provider_name == "deterministic-mock"
        assert mock_provider.is_live_provider is False
        assert mock_provider.strict_mode is False
        assert mock_provider.call_count == 0
        assert mock_provider.call_history == []

    def test_offline_operation_without_network_or_api_keys(
        self, mock_provider: MockLLMProvider
    ) -> None:
        """Confirms that provider runs purely in-process without external network dependencies."""
        response = mock_provider.generate("Test prompt offline")
        assert isinstance(response, LLMResponse)
        assert response.is_synthetic is True
        assert response.is_mock is True
        assert response.provider_name == "deterministic-mock"
        assert SYNTHETIC_MARKER_PREFIX in response.content

    def test_generate_with_formatted_prompt(
        self, mock_provider: MockLLMProvider, formatted_prompt: FormattedPrompt
    ) -> None:
        response = mock_provider.generate(formatted_prompt)
        assert isinstance(response, LLMResponse)
        assert response.is_synthetic is True
        assert response.is_mock is True
        assert response.metadata["prompt_metadata"]["status"] == "sufficient_evidence"
        assert mock_provider.call_count == 1

    def test_reproducible_determinism(self, mock_provider: MockLLMProvider) -> None:
        prompt = "Explain antenatal care visits in IPHS guidelines."
        config = GenerationConfig(temperature=0.0, seed=123)

        resp1 = mock_provider.generate(prompt, config)
        resp2 = mock_provider.generate(prompt, config)

        assert resp1.content == resp2.content
        assert resp1.prompt_tokens == resp2.prompt_tokens
        assert resp1.completion_tokens == resp2.completion_tokens
        assert resp1.total_tokens == resp2.total_tokens

    def test_fixture_exact_matching(self) -> None:
        fixtures = {
            "query_1": "[SYNTHETIC FIXTURE] Response for query 1",
            "query_2": "[SYNTHETIC FIXTURE] Response for query 2",
        }
        provider = MockLLMProvider(fixtures=fixtures)

        resp1 = provider.generate("query_1")
        assert resp1.content == fixtures["query_1"]
        assert resp1.metadata["fixture_matched"] is True

        resp2 = provider.generate("query_2")
        assert resp2.content == fixtures["query_2"]
        assert resp2.metadata["fixture_matched"] is True

    def test_fixture_substring_matching_longest_precedence(self) -> None:
        fixtures = {
            "antenatal": "[SYNTHETIC FIXTURE] General antenatal care response",
            "antenatal care visits": "[SYNTHETIC FIXTURE] Specific antenatal care visits response",
        }
        provider = MockLLMProvider(fixtures=fixtures)

        prompt = "Please explain the required antenatal care visits at a Sub-Health Centre."
        resp = provider.generate(prompt)

        # Longest matching key "antenatal care visits" should take precedence
        assert resp.content == fixtures["antenatal care visits"]
        assert resp.metadata["fixture_matched"] is True

    def test_fixture_stripped_matching(self) -> None:
        fixtures = {"clean_key": "Clean answer"}
        provider = MockLLMProvider(fixtures=fixtures)
        resp = provider.generate("   clean_key   \n")
        assert resp.content == "Clean answer"
        assert resp.metadata["fixture_matched"] is True

    def test_strict_mode_rejection_of_unconfigured_prompts(self) -> None:
        provider = MockLLMProvider(
            fixtures={"known_key": "Known synthetic response"},
            strict_mode=True,
        )

        # Known fixture succeeds
        known_resp = provider.generate("known_key")
        assert known_resp.content == "Known synthetic response"

        # Unknown prompt raises MockProviderError instead of fabricating medical answers
        with pytest.raises(
            MockProviderError, match="Strict mode enabled: No matching mock fixture"
        ):
            provider.generate("Unknown medical question about cancer treatment")

    def test_default_response_fallback(self) -> None:
        custom_default = "[SYNTHETIC CUSTOM DEFAULT] Offline fallback message."
        provider = MockLLMProvider(default_response=custom_default, strict_mode=False)

        resp = provider.generate("Any random unconfigured question")
        assert resp.content == custom_default
        assert resp.metadata["fixture_matched"] is False

    def test_dynamic_fixture_configuration(self, mock_provider: MockLLMProvider) -> None:
        mock_provider.set_fixture("dynamic_key", "Dynamic synthetic answer")
        resp = mock_provider.generate("dynamic_key")
        assert resp.content == "Dynamic synthetic answer"
        assert resp.metadata["fixture_matched"] is True

    def test_simulated_error_handling(self, mock_provider: MockLLMProvider) -> None:
        simulated_err = ConnectionError("Simulated upstream network timeout")
        mock_provider.set_error(simulated_err)

        with pytest.raises(ConnectionError, match="Simulated upstream network timeout"):
            mock_provider.generate("Any prompt")

        # Clear error and confirm recovery
        mock_provider.set_error(None)
        resp = mock_provider.generate("Any prompt")
        assert resp is not None

    def test_call_history_and_clearing(self, mock_provider: MockLLMProvider) -> None:
        assert mock_provider.call_count == 0

        mock_provider.generate("Prompt 1")
        mock_provider.generate("Prompt 2")
        assert mock_provider.call_count == 2

        history = mock_provider.call_history
        assert len(history) == 2
        assert history[0]["prompt"] == "Prompt 1"
        assert history[1]["prompt"] == "Prompt 2"

        mock_provider.clear_history()
        assert mock_provider.call_count == 0
        assert mock_provider.call_history == []

    def test_invalid_prompt_inputs(self, mock_provider: MockLLMProvider) -> None:
        with pytest.raises(InvalidPromptError, match="Prompt cannot be None"):
            mock_provider.generate(None)  # type: ignore[arg-type]

        with pytest.raises(InvalidPromptError, match="cannot be empty or blank"):
            mock_provider.generate("")

        with pytest.raises(InvalidPromptError, match="cannot be empty or blank"):
            mock_provider.generate("   \n\t  ")

        with pytest.raises(InvalidPromptError, match="Unsupported prompt type"):
            mock_provider.generate(12345)  # type: ignore[arg-type]

    def test_token_accounting_deterministic(self, mock_provider: MockLLMProvider) -> None:
        prompt = "One two three four five"
        resp = mock_provider.generate(prompt)

        assert resp.prompt_tokens == 5
        assert resp.completion_tokens > 0
        assert resp.total_tokens == resp.prompt_tokens + resp.completion_tokens

    def test_synthetic_output_distinction(self, mock_provider: MockLLMProvider) -> None:
        """Verifies that synthetic output cannot be confused with live model inference."""
        resp = mock_provider.generate("What is the blood pressure protocol?")
        assert resp.is_synthetic is True
        assert resp.is_mock is True
        assert SYNTHETIC_MARKER_PREFIX in resp.content
        assert "NOT REAL MEDICAL ADVICE" in resp.content
