"""Unit and integration tests for ArogyaSaathi Google Gemini LLM Provider Adapter.

Verifies:
1. Provider initialization, defaults, and parameter boundary validations.
2. Property accessors (provider_name, is_live_provider, default_model, timeout, max_retries).
3. Credential safety: GEMINI_API_KEY requirement, missing/blank key rejection, secret sanitization.
4. Dependency management: lazy SDK loading and graceful error handling when SDK is uninstalled.
5. Prompt validation: rejection of None, empty/blank strings, unsupported types; FormattedPrompt vs string.
6. GenerationConfig mapping: temperature, max_output_tokens, top_p, stop_sequences, seed, system_instruction, http_options.
7. Successful response handling: content extraction, reported token usage, metadata preservation, live flags.
8. Fallback text extraction from candidate parts when response.text is None, and handling empty candidates.
9. Upstream safety policy blocking (SAFETY, BLOCKLIST, PROHIBITED_CONTENT, RECITATION, SPII) raising GeminiSafetyBlockedError.
10. Prompt-level safety blocks (prompt_feedback.block_reason) raising GeminiSafetyBlockedError.
11. Enum-safe finish reasons and block reasons handling real SDK enum-like representations.
12. Token usage metadata handling: distinguishing reported from unreported, and preserving reported total tokens without silent rewriting.
13. Bounded transient retries with exponential backoff and correct retry-exhaustion wording when max_retries=0.
14. Fast failure on permanent errors (HTTP 400, 401, 403, 404) without indiscriminate retries.
15. Comprehensive secret sanitization regressions: AIza keys, bearer tokens, query parameters, auth headers, and environment keys.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from app.schemas.requests import SupportedLanguage
from app.synthesis.llm_provider import GenerationConfig, InvalidPromptError, LLMResponse
from app.synthesis.prompts import FormattedPrompt
from app.synthesis.providers.gemini import (
    GeminiAPIError,
    GeminiDependencyError,
    GeminiMissingCredentialsError,
    GeminiProvider,
    GeminiRateLimitError,
    GeminiSafetyBlockedError,
    GeminiTimeoutError,
    _load_genai_sdk,
    sanitize_error_message,
)

# ==============================================================================
# Test Fixtures & Mocks
# ==============================================================================


class MockEnumItem:
    """Mock enum item with name and str representation matching Google GenAI SDK enums."""

    def __init__(self, name: str) -> None:
        self.name = name

    def __str__(self) -> str:
        return f"MockEnum.{self.name}"


class MockPromptFeedback:
    """Mock prompt feedback container with block_reason attribute."""

    def __init__(self, block_reason: Any = None) -> None:
        self.block_reason = block_reason


class MockUsageMetadata:
    """Mock GenAI usage metadata."""

    def __init__(
        self,
        prompt_token_count: int = 15,
        candidates_token_count: int = 25,
        total_token_count: int = 40,
    ) -> None:
        self.prompt_token_count = prompt_token_count
        self.candidates_token_count = candidates_token_count
        self.total_token_count = total_token_count


class MockPart:
    """Mock candidate part."""

    def __init__(self, text: str) -> None:
        self.text = text


class MockCandidateContent:
    """Mock candidate content container."""

    def __init__(self, parts: list[MockPart]) -> None:
        self.parts = parts


class MockCandidate:
    """Mock generation candidate."""

    def __init__(
        self,
        parts: list[MockPart] | None = None,
        finish_reason: Any = "STOP",
    ) -> None:
        self.content = MockCandidateContent(parts or [MockPart("Default mock candidate text.")])
        self.finish_reason = finish_reason


_SENTINEL = object()


class MockGenerateContentResponse:
    """Mock response returned by client.models.generate_content."""

    def __init__(
        self,
        text: str | None = "Grounded health advice based on IPHS 2022.",
        candidates: Any = _SENTINEL,
        usage_metadata: Any = _SENTINEL,
        model_version: str = "gemini-3.8-flash-001",
        prompt_feedback: Any = None,
    ) -> None:
        self.text = text
        self.candidates = [MockCandidate()] if candidates is _SENTINEL else candidates
        self.usage_metadata = MockUsageMetadata() if usage_metadata is _SENTINEL else usage_metadata
        self.model_version = model_version
        self.prompt_feedback = prompt_feedback


def create_mock_client(response: Any = None) -> MagicMock:
    """Helper to create a mocked GenAI client."""
    client = MagicMock()
    if response is None:
        response = MockGenerateContentResponse()
    client.models.generate_content.return_value = response
    return client


# ==============================================================================
# 1. Initialization and Parameter Boundaries
# ==============================================================================


class TestGeminiProviderInitialization:
    """Verifies constructor defaults and parameter boundaries."""

    def test_default_initialization(self) -> None:
        provider = GeminiProvider()
        assert provider.provider_name == "google-gemini"
        assert provider.is_live_provider is True
        assert provider.default_model == "gemini-3.8-flash"
        assert provider.timeout_seconds == 30.0
        assert provider.max_retries == 2

    def test_custom_valid_initialization(self) -> None:
        client = create_mock_client()
        provider = GeminiProvider(
            default_model="gemini-3.5-flash-lite",
            timeout_seconds=45.0,
            max_retries=5,
            initial_backoff_seconds=0.5,
            backoff_multiplier=1.5,
            max_backoff_seconds=8.0,
            client=client,
            provider_name="custom-gemini-adapter",
        )
        assert provider.provider_name == "custom-gemini-adapter"
        assert provider.is_live_provider is True
        assert provider.default_model == "gemini-3.5-flash-lite"
        assert provider.timeout_seconds == 45.0
        assert provider.max_retries == 5

    def test_invalid_default_model_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="default_model must not be empty"):
            GeminiProvider(default_model="")
        with pytest.raises(ValueError, match="default_model must not be empty"):
            GeminiProvider(default_model="   ")

    def test_invalid_timeout_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="timeout_seconds must be positive"):
            GeminiProvider(timeout_seconds=0.0)
        with pytest.raises(ValueError, match="timeout_seconds must be positive"):
            GeminiProvider(timeout_seconds=-5.0)

    def test_invalid_max_retries_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="max_retries must be non-negative"):
            GeminiProvider(max_retries=-1)

    def test_invalid_initial_backoff_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="initial_backoff_seconds must be positive"):
            GeminiProvider(initial_backoff_seconds=0.0)

    def test_invalid_backoff_multiplier_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match=r"backoff_multiplier must be >= 1.0"):
            GeminiProvider(backoff_multiplier=0.9)

    def test_invalid_max_backoff_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match=r"max_backoff_seconds .* must be >="):
            GeminiProvider(initial_backoff_seconds=5.0, max_backoff_seconds=2.0)

    def test_invalid_provider_name_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="provider_name must not be empty"):
            GeminiProvider(provider_name="")


# ==============================================================================
# 2. Credentials and Secret Sanitization
# ==============================================================================


class TestGeminiCredentialsAndSanitization:
    """Verifies that API credentials are required, never leaked, and properly sanitized."""

    def test_missing_api_key_raises_typed_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        provider = GeminiProvider()
        with pytest.raises(
            GeminiMissingCredentialsError, match="GEMINI_API_KEY environment variable is not set"
        ):
            provider.generate("Test prompt")

    def test_blank_api_key_raises_typed_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GEMINI_API_KEY", "   ")
        provider = GeminiProvider()
        with pytest.raises(
            GeminiMissingCredentialsError, match="GEMINI_API_KEY environment variable is not set"
        ):
            provider.generate("Test prompt")

    def test_sanitize_error_message_empty(self) -> None:
        assert sanitize_error_message("") == ""

    def test_sanitize_error_message_redacts_env_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        secret_key = "secret-super-private-key-12345"
        monkeypatch.setenv("GEMINI_API_KEY", secret_key)
        raw_msg = f"Failed to authenticate with key {secret_key} on endpoint"
        sanitized = sanitize_error_message(raw_msg)
        assert secret_key not in sanitized
        assert "[REDACTED_API_KEY]" in sanitized

    def test_sanitize_error_message_redacts_aiza_key(self) -> None:
        aiza_key = "AIzaSyD-fake-google-api-key-12345678"
        raw_msg = f"HTTP 400: API_KEY_INVALID with value {aiza_key}"
        sanitized = sanitize_error_message(raw_msg)
        assert aiza_key not in sanitized
        assert "[REDACTED_GEMINI_KEY]" in sanitized

    def test_sanitize_error_message_redacts_bearer_token(self) -> None:
        raw_msg = "Authorization: Bearer ya29.a0AfH6SMB_secret_access_token_value failed"
        sanitized = sanitize_error_message(raw_msg)
        assert "ya29.a0AfH6SMB" not in sanitized
        assert "Bearer [REDACTED_TOKEN]" in sanitized

    def test_sanitize_error_message_redacts_key_param(self) -> None:
        raw_msg = "https://generativelanguage.googleapis.com/v1beta?key=secret_param_value&alt=json"
        sanitized = sanitize_error_message(raw_msg)
        assert "secret_param_value" not in sanitized
        assert "key=[REDACTED]" in sanitized

    def test_sanitize_error_message_redacts_auth_header(self) -> None:
        raw_msg = "Headers: x-goog-api-key: my_raw_header_secret_key, Content-Type: json"
        sanitized = sanitize_error_message(raw_msg)
        assert "my_raw_header_secret_key" not in sanitized
        assert "x-goog-api-key: [REDACTED]" in sanitized

    def test_client_initialization_failure_raises_sanitized_api_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GEMINI_API_KEY", "valid-fake-env-key")
        fake_genai = MagicMock()
        fake_genai.Client.side_effect = RuntimeError(
            "Failed to bind socket with key AIzaSyD-unrelated-key-123456789012345678"
        )
        monkeypatch.setattr("app.synthesis.providers.gemini._load_genai_sdk", lambda: fake_genai)

        provider = GeminiProvider()
        with pytest.raises(GeminiAPIError) as exc_info:
            provider.generate("Test prompt")
        assert "AIzaSyD-unrelated-key" not in str(exc_info.value)
        assert "[REDACTED_GEMINI_KEY]" in str(exc_info.value)


# ==============================================================================
# 3. Dependency Management and Lazy Loading
# ==============================================================================


class TestGeminiDependencyLoading:
    """Verifies that missing SDK raises a clear GeminiDependencyError with valid version bounds."""

    def test_load_genai_sdk_uninstalled_raises_dependency_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import builtins

        real_import = builtins.__import__

        def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
            if name.startswith("google"):
                raise ImportError("No module named 'google'")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)

        with pytest.raises(GeminiDependencyError, match=r"google-genai>=1\.0\.0,<3\.0\.0"):
            _load_genai_sdk()

    def test_injected_client_bypasses_sdk_loading(self) -> None:
        client = create_mock_client()
        provider = GeminiProvider(client=client)
        resp = provider.generate("Test prompt")
        assert isinstance(resp, LLMResponse)
        assert resp.content == "Grounded health advice based on IPHS 2022."


# ==============================================================================
# 4. Prompt Validation and Separation of Instructions
# ==============================================================================


class TestGeminiPromptValidation:
    """Verifies prompt type checking and preservation of separate system/user instructions."""

    def test_none_prompt_rejected(self) -> None:
        client = create_mock_client()
        provider = GeminiProvider(client=client)
        with pytest.raises(InvalidPromptError, match="Prompt cannot be None"):
            provider.generate(None)  # type: ignore[arg-type]

    def test_empty_string_rejected(self) -> None:
        client = create_mock_client()
        provider = GeminiProvider(client=client)
        with pytest.raises(InvalidPromptError, match="cannot be empty or blank"):
            provider.generate("")

    def test_blank_whitespace_rejected(self) -> None:
        client = create_mock_client()
        provider = GeminiProvider(client=client)
        with pytest.raises(InvalidPromptError, match="cannot be empty or blank"):
            provider.generate("   \n\t  ")

    def test_unsupported_type_rejected(self) -> None:
        client = create_mock_client()
        provider = GeminiProvider(client=client)
        with pytest.raises(InvalidPromptError, match="Unsupported prompt type: int"):
            provider.generate(123)  # type: ignore[arg-type]

    def test_raw_string_prompt_invocation(self) -> None:
        client = create_mock_client()
        provider = GeminiProvider(client=client)
        resp = provider.generate("What is the immunization schedule?")

        assert resp.content == "Grounded health advice based on IPHS 2022."
        client.models.generate_content.assert_called_once()
        _, kwargs = client.models.generate_content.call_args
        assert kwargs["contents"] == "What is the immunization schedule?"
        cfg = kwargs["config"]
        if isinstance(cfg, dict):
            assert cfg.get("system_instruction") is None
        else:
            assert getattr(cfg, "system_instruction", None) is None

    def test_formatted_prompt_preserves_system_and_user_instructions(self) -> None:
        client = create_mock_client()
        provider = GeminiProvider(client=client)

        fp = FormattedPrompt(
            strategy_name="improved",
            is_production_safe=True,
            system_prompt="You are ArogyaSaathi. Strictly grounded in IPHS 2022.",
            user_prompt="<query>What are UHWC staff requirements?</query>",
            full_prompt="System: You are ArogyaSaathi.\nUser: <query>What are UHWC staff requirements?</query>",
            declared_language=SupportedLanguage.EN,
            total_passages=2,
            metadata={"case_id": "pe_ans_01"},
        )

        resp = provider.generate(fp)
        assert resp.content == "Grounded health advice based on IPHS 2022."
        client.models.generate_content.assert_called_once()
        _, kwargs = client.models.generate_content.call_args
        assert kwargs["contents"] == "<query>What are UHWC staff requirements?</query>"
        cfg = kwargs["config"]
        if isinstance(cfg, dict):
            assert (
                cfg.get("system_instruction")
                == "You are ArogyaSaathi. Strictly grounded in IPHS 2022."
            )
        else:
            assert (
                getattr(cfg, "system_instruction", None)
                == "You are ArogyaSaathi. Strictly grounded in IPHS 2022."
            )


# ==============================================================================
# 5. Configuration Mapping and Timeout Options
# ==============================================================================


class TestGeminiConfigMapping:
    """Verifies accurate mapping of GenerationConfig fields to the GenAI SDK."""

    def test_default_config_maps_to_provider_default_model(self) -> None:
        client = create_mock_client()
        provider = GeminiProvider(default_model="gemini-3.8-flash", client=client)

        # 1. When config is None
        provider.generate("Test prompt", config=None)
        _, kwargs = client.models.generate_content.call_args
        assert kwargs["model"] == "gemini-3.8-flash"

        # 2. When config uses the mock moniker "offline-mock-v1"
        provider.generate("Test prompt", config=GenerationConfig(model="offline-mock-v1"))
        _, kwargs = client.models.generate_content.call_args
        assert kwargs["model"] == "gemini-3.8-flash"

    def test_custom_config_parameters_mapped(self) -> None:
        client = create_mock_client()
        provider = GeminiProvider(timeout_seconds=25.0, client=client)

        config = GenerationConfig(
            model="gemini-3.5-flash-lite",
            temperature=0.2,
            max_tokens=512,
            top_p=0.85,
            stop_sequences=["###", "User:"],
            seed=42,
        )

        resp = provider.generate("Test prompt", config=config)
        assert resp.model_name == "gemini-3.5-flash-lite"
        assert resp.metadata["temperature"] == 0.2
        assert resp.metadata["max_tokens"] == 512
        assert resp.metadata["top_p"] == 0.85
        assert resp.metadata["seed"] == 42
        assert resp.metadata["seed_supported"] is True

        _, kwargs = client.models.generate_content.call_args
        assert kwargs["model"] == "gemini-3.5-flash-lite"
        cfg = kwargs["config"]
        if isinstance(cfg, dict):
            assert cfg["temperature"] == 0.2
            assert cfg["max_output_tokens"] == 512
            assert cfg["top_p"] == 0.85
            assert cfg["stop_sequences"] == ["###", "User:"]
            assert cfg["seed"] == 42
            assert cfg["http_options"] == {"timeout": 25000, "retry_options": {"attempts": 1}}
        else:
            assert cfg.temperature == 0.2
            assert cfg.max_output_tokens == 512
            assert cfg.top_p == 0.85
            assert cfg.stop_sequences == ["###", "User:"]
            assert cfg.seed == 42

    def test_dictionary_fallback_config_builder(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import google.genai.types
        monkeypatch.setattr(
            google.genai.types,
            "GenerateContentConfig",
            MagicMock(side_effect=RuntimeError("Simulated types unavailable")),
        )
        provider = GeminiProvider(timeout_seconds=30.0)
        config = GenerationConfig(
            model="gemini-3.8-flash",
            temperature=0.0,
            max_tokens=1024,
            top_p=1.0,
            stop_sequences=["END"],
            seed=101,
        )
        cfg_dict = provider._build_sdk_config(config, system_instruction="System prompt.")
        assert isinstance(cfg_dict, dict)
        assert cfg_dict["temperature"] == 0.0
        assert cfg_dict["max_output_tokens"] == 1024
        assert cfg_dict["top_p"] == 1.0
        assert cfg_dict["stop_sequences"] == ["END"]
        assert cfg_dict["seed"] == 101
        assert cfg_dict["system_instruction"] == "System prompt."
        assert cfg_dict["http_options"] == {"timeout": 30000, "retry_options": {"attempts": 1}}

    def test_build_sdk_config_with_types_module_includes_http_options(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_types = MagicMock()
        fake_types.GenerateContentConfig.return_value = "typed_config_object"
        fake_types.HttpOptions.return_value = "typed_http_options_object"
        fake_types.HttpRetryOptions.return_value = "typed_retry_options_object"

        import sys

        mock_genai = MagicMock()
        mock_genai.types = fake_types
        monkeypatch.setitem(sys.modules, "google.genai", mock_genai)
        monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)

        provider = GeminiProvider(timeout_seconds=20.0)
        config = GenerationConfig(model="gemini-3.8-flash", stop_sequences=["STOP"])
        res = provider._build_sdk_config(config, system_instruction="System instruction")

        assert res == "typed_config_object"
        fake_types.HttpRetryOptions.assert_called_once_with(attempts=1)
        fake_types.HttpOptions.assert_called_once_with(
            timeout=20000, retry_options="typed_retry_options_object"
        )
        fake_types.GenerateContentConfig.assert_called_once()
        _, kwargs = fake_types.GenerateContentConfig.call_args
        assert kwargs["http_options"] == "typed_http_options_object"

    def test_build_sdk_config_with_types_module_without_httpretryoptions(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class FakeTypesWithoutRetry:
            def GenerateContentConfig(self, **kwargs: Any) -> Any:
                return kwargs

            def HttpOptions(self, **kwargs: Any) -> Any:
                return kwargs

        fake_types = FakeTypesWithoutRetry()

        import sys

        mock_genai = MagicMock()
        mock_genai.types = fake_types
        monkeypatch.setitem(sys.modules, "google.genai", mock_genai)
        monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)

        provider = GeminiProvider(timeout_seconds=15.0)
        config = GenerationConfig(model="gemini-3.8-flash")
        res = provider._build_sdk_config(config, system_instruction=None)

        assert isinstance(res, dict)
        assert res["http_options"] == {"timeout": 15000, "retry_options": {"attempts": 1}}


# ==============================================================================
# 6. Response Extraction, Token Usage, and Accounting Metadata
# ==============================================================================


class TestGeminiResponseParsing:
    """Verifies response parsing, candidate extraction, and reported token metrics."""

    def test_successful_response_attributes(self) -> None:
        usage = MockUsageMetadata(
            prompt_token_count=100, candidates_token_count=50, total_token_count=150
        )
        mock_resp = MockGenerateContentResponse(
            text="Verified primary healthcare guidance.",
            usage_metadata=usage,
            model_version="gemini-3.8-flash-001",
        )
        client = create_mock_client(mock_resp)
        provider = GeminiProvider(client=client)

        resp = provider.generate("Query")
        assert resp.content == "Verified primary healthcare guidance."
        assert resp.model_name == "gemini-3.8-flash"
        assert resp.provider_name == "google-gemini"
        assert resp.prompt_tokens == 100
        assert resp.completion_tokens == 50
        assert resp.total_tokens == 150
        assert resp.finish_reason == "stop"
        assert resp.is_synthetic is False
        assert resp.is_mock is False
        assert resp.metadata["model_version"] == "gemini-3.8-flash-001"
        assert resp.metadata["usage_reported"] is True
        assert resp.metadata["token_accounting"] == "reported"
        assert resp.metadata["total_tokens_consistent"] is True
        assert resp.metadata["raw_finish_reason"] == "STOP"
        assert resp.metadata["raw_usage"] == {
            "prompt_tokens": 100,
            "candidates_tokens": 50,
            "total_tokens": 150,
        }

    def test_text_extracted_from_candidate_parts_when_response_text_none(self) -> None:
        mock_cand = MockCandidate(parts=[MockPart("Part 1 text. "), MockPart("Part 2 text.")])
        mock_resp = MockGenerateContentResponse(text=None, candidates=[mock_cand])
        client = create_mock_client(mock_resp)
        provider = GeminiProvider(client=client)

        resp = provider.generate("Query")
        assert resp.content == "Part 1 text. Part 2 text."

    def test_empty_candidates_returns_empty_string(self) -> None:
        mock_resp = MockGenerateContentResponse(text=None, candidates=[])
        client = create_mock_client(mock_resp)
        provider = GeminiProvider(client=client)

        resp = provider.generate("Query")
        assert resp.content == ""
        assert resp.finish_reason == "stop"

    def test_missing_usage_metadata_reports_zeros_and_unreported_flag(self) -> None:
        mock_resp = MockGenerateContentResponse(usage_metadata=None)
        client = create_mock_client(mock_resp)
        provider = GeminiProvider(client=client)

        resp = provider.generate("Query")
        assert resp.prompt_tokens == 0
        assert resp.completion_tokens == 0
        assert resp.total_tokens == 0
        assert resp.metadata["usage_reported"] is False
        assert resp.metadata["token_accounting"] == "unreported"
        assert resp.metadata["total_tokens_consistent"] is None
        assert resp.metadata["raw_usage"] is None

    def test_inconsistent_total_tokens_preserves_reported_value_without_rewriting(self) -> None:
        usage = MockUsageMetadata(
            prompt_token_count=40, candidates_token_count=50, total_token_count=100
        )
        mock_resp = MockGenerateContentResponse(usage_metadata=usage)
        client = create_mock_client(mock_resp)
        provider = GeminiProvider(client=client)

        resp = provider.generate("Query")
        assert resp.prompt_tokens == 40
        assert resp.completion_tokens == 50
        assert resp.total_tokens == 100
        assert resp.metadata["usage_reported"] is True
        assert resp.metadata["total_tokens_consistent"] is False
        assert resp.metadata["raw_usage"]["total_tokens"] == 100

    def test_usage_metadata_without_total_token_count_computes_sum(self) -> None:
        usage = MockUsageMetadata(
            prompt_token_count=12, candidates_token_count=18, total_token_count=-1
        )
        mock_resp = MockGenerateContentResponse(usage_metadata=usage)
        client = create_mock_client(mock_resp)
        provider = GeminiProvider(client=client)

        resp = provider.generate("Query")
        assert resp.prompt_tokens == 12
        assert resp.completion_tokens == 18
        assert resp.total_tokens == 30
        assert resp.metadata["total_tokens_consistent"] is True


# ==============================================================================
# 7. Safety Blocks and Content Filters (Candidates & Prompt Feedback)
# ==============================================================================


class TestGeminiSafetyHandling:
    """Verifies that upstream safety blockages raise typed GeminiSafetyBlockedError."""

    def test_candidate_finish_reason_safety_raises_error(self) -> None:
        mock_cand = MockCandidate(parts=[], finish_reason="SAFETY")
        mock_resp = MockGenerateContentResponse(text=None, candidates=[mock_cand])
        client = create_mock_client(mock_resp)
        provider = GeminiProvider(client=client)

        with pytest.raises(
            GeminiSafetyBlockedError, match="blocked by safety policy: finish_reason=safety"
        ):
            provider.generate("Potentially harmful prompt")

    def test_candidate_finish_reason_blocklist_raises_error(self) -> None:
        mock_cand = MockCandidate(parts=[], finish_reason="BLOCKLIST")
        mock_resp = MockGenerateContentResponse(text=None, candidates=[mock_cand])
        client = create_mock_client(mock_resp)
        provider = GeminiProvider(client=client)

        with pytest.raises(
            GeminiSafetyBlockedError, match="blocked by safety policy: finish_reason=blocklist"
        ):
            provider.generate("Blocked term prompt")

    def test_candidate_finish_reason_enum_stop_succeeds(self) -> None:
        mock_cand = MockCandidate(
            parts=[MockPart("Valid advice.")], finish_reason=MockEnumItem("STOP")
        )
        mock_resp = MockGenerateContentResponse(text=None, candidates=[mock_cand])
        client = create_mock_client(mock_resp)
        provider = GeminiProvider(client=client)

        resp = provider.generate("Prompt")
        assert resp.content == "Valid advice."
        assert resp.finish_reason == "stop"
        assert resp.metadata["raw_finish_reason"] == "MockEnum.STOP"

    def test_candidate_finish_reason_enum_safety_raises_error(self) -> None:
        mock_cand = MockCandidate(parts=[], finish_reason=MockEnumItem("SAFETY"))
        mock_resp = MockGenerateContentResponse(text=None, candidates=[mock_cand])
        client = create_mock_client(mock_resp)
        provider = GeminiProvider(client=client)

        with pytest.raises(
            GeminiSafetyBlockedError, match="blocked by safety policy: finish_reason=safety"
        ):
            provider.generate("Prompt")

    def test_candidate_finish_reason_enum_recitation_raises_error(self) -> None:
        mock_cand = MockCandidate(parts=[], finish_reason=MockEnumItem("RECITATION"))
        mock_resp = MockGenerateContentResponse(text=None, candidates=[mock_cand])
        client = create_mock_client(mock_resp)
        provider = GeminiProvider(client=client)

        with pytest.raises(
            GeminiSafetyBlockedError, match="blocked by safety policy: finish_reason=recitation"
        ):
            provider.generate("Prompt")

    def test_candidate_finish_reason_enum_spii_raises_error(self) -> None:
        mock_cand = MockCandidate(parts=[], finish_reason=MockEnumItem("SPII"))
        mock_resp = MockGenerateContentResponse(text=None, candidates=[mock_cand])
        client = create_mock_client(mock_resp)
        provider = GeminiProvider(client=client)

        with pytest.raises(
            GeminiSafetyBlockedError, match="blocked by safety policy: finish_reason=spii"
        ):
            provider.generate("Prompt")

    def test_prompt_level_safety_block_with_string_raises_error(self) -> None:
        prompt_fb = MockPromptFeedback(block_reason="SAFETY")
        mock_resp = MockGenerateContentResponse(text=None, candidates=[], prompt_feedback=prompt_fb)
        client = create_mock_client(mock_resp)
        provider = GeminiProvider(client=client)

        with pytest.raises(
            GeminiSafetyBlockedError,
            match="blocked by prompt safety policy: block_reason=SAFETY",
        ):
            provider.generate("Blocked input prompt")

    def test_prompt_level_safety_block_with_enum_raises_error(self) -> None:
        prompt_fb = MockPromptFeedback(block_reason=MockEnumItem("SAFETY"))
        mock_resp = MockGenerateContentResponse(text=None, candidates=[], prompt_feedback=prompt_fb)
        client = create_mock_client(mock_resp)
        provider = GeminiProvider(client=client)

        with pytest.raises(
            GeminiSafetyBlockedError,
            match="blocked by prompt safety policy: block_reason=SAFETY",
        ):
            provider.generate("Blocked input prompt")

    def test_prompt_level_safety_block_unspecified_or_none_does_not_raise(self) -> None:
        prompt_fb = MockPromptFeedback(block_reason="BLOCK_REASON_UNSPECIFIED")
        mock_resp = MockGenerateContentResponse(
            text="Safe content", candidates=[MockCandidate()], prompt_feedback=prompt_fb
        )
        client = create_mock_client(mock_resp)
        provider = GeminiProvider(client=client)

        resp = provider.generate("Normal prompt")
        assert resp.content == "Safe content"

    def test_upstream_safety_exception_raises_safety_blocked_error(self) -> None:
        client = MagicMock()
        client.models.generate_content.side_effect = RuntimeError(
            "Generation blocked due to SAFETY violations."
        )
        provider = GeminiProvider(client=client)

        with pytest.raises(
            GeminiSafetyBlockedError, match="Gemini generation blocked by safety policy"
        ):
            provider.generate("Adversarial injection prompt")


# ==============================================================================
# 8. Retries, Timeouts, and Error Classifications
# ==============================================================================


class TestGeminiRetriesAndTimeouts:
    """Verifies conservative bounded retries for transient errors and fast fail for permanent errors."""

    def test_transient_rate_limit_retries_and_succeeds(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sleep_calls: list[float] = []
        monkeypatch.setattr("time.sleep", lambda s: sleep_calls.append(s))

        client = MagicMock()
        mock_resp = MockGenerateContentResponse(text="Success after backoff.")
        err_429 = RuntimeError("HTTP 429: ResourceExhausted: Rate limit exceeded.")
        client.models.generate_content.side_effect = [err_429, mock_resp]

        provider = GeminiProvider(
            initial_backoff_seconds=1.0,
            backoff_multiplier=2.0,
            client=client,
        )

        resp = provider.generate("Query")
        assert resp.content == "Success after backoff."
        assert client.models.generate_content.call_count == 2
        assert len(sleep_calls) == 1
        assert sleep_calls[0] == 1.0

    def test_transient_service_unavailable_retries_and_succeeds(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sleep_calls: list[float] = []
        monkeypatch.setattr("time.sleep", lambda s: sleep_calls.append(s))

        client = MagicMock()
        mock_resp = MockGenerateContentResponse(text="Success on attempt 3.")
        err_503 = RuntimeError("HTTP 503: Service Unavailable: Temporarily overloaded.")
        client.models.generate_content.side_effect = [err_503, err_503, mock_resp]

        provider = GeminiProvider(
            initial_backoff_seconds=0.5,
            backoff_multiplier=2.0,
            max_backoff_seconds=5.0,
            client=client,
        )

        resp = provider.generate("Query")
        assert resp.content == "Success on attempt 3."
        assert client.models.generate_content.call_count == 3
        assert len(sleep_calls) == 2
        assert sleep_calls == [0.5, 1.0]

    def test_rate_limit_exhausts_retries_raises_rate_limit_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("time.sleep", lambda s: None)

        client = MagicMock()
        err_429 = RuntimeError("HTTP 429: ResourceExhausted: Quota exceeded.")
        client.models.generate_content.side_effect = err_429

        provider = GeminiProvider(max_retries=2, client=client)

        with pytest.raises(GeminiRateLimitError, match="rate limit exceeded after 2 retries"):
            provider.generate("Query")

        # 1 initial attempt + 2 retries = 3 attempts total
        assert client.models.generate_content.call_count == 3

    def test_rate_limit_error_wording_when_max_retries_zero(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("time.sleep", lambda s: None)

        client = MagicMock()
        err_429 = RuntimeError("HTTP 429: ResourceExhausted: Rate limit exceeded.")
        client.models.generate_content.side_effect = err_429

        provider = GeminiProvider(max_retries=0, client=client)

        with pytest.raises(GeminiRateLimitError) as exc_info:
            provider.generate("Query")

        msg = str(exc_info.value)
        assert msg.startswith("Gemini API rate limit exceeded:")
        assert "after 0 retries" not in msg
        assert client.models.generate_content.call_count == 1

    def test_timeout_exhausts_retries_raises_timeout_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("time.sleep", lambda s: None)

        client = MagicMock()
        client.models.generate_content.side_effect = TimeoutError("Deadline exceeded.")

        provider = GeminiProvider(max_retries=1, client=client)

        with pytest.raises(GeminiTimeoutError, match="timed out after 1 retries"):
            provider.generate("Query")

        assert client.models.generate_content.call_count == 2

    def test_timeout_error_wording_when_max_retries_zero(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("time.sleep", lambda s: None)

        client = MagicMock()
        client.models.generate_content.side_effect = TimeoutError("Socket timeout.")

        provider = GeminiProvider(max_retries=0, client=client)

        with pytest.raises(GeminiTimeoutError) as exc_info:
            provider.generate("Query")

        msg = str(exc_info.value)
        assert msg.startswith("Gemini API request timed out:")
        assert "after 0 retries" not in msg
        assert client.models.generate_content.call_count == 1

    def test_socket_timeout_classified_as_timeout_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("time.sleep", lambda s: None)

        client = MagicMock()
        client.models.generate_content.side_effect = TimeoutError("The read operation timed out")

        provider = GeminiProvider(max_retries=0, client=client)

        with pytest.raises(GeminiTimeoutError, match="request timed out"):
            provider.generate("Query")

        assert client.models.generate_content.call_count == 1

    def test_permanent_invalid_argument_fails_fast_without_retrying(self) -> None:
        client = MagicMock()
        err_400 = RuntimeError("HTTP 400: INVALID_ARGUMENT: Unsupported model or parameters.")
        client.models.generate_content.side_effect = err_400

        provider = GeminiProvider(max_retries=3, client=client)

        with pytest.raises(GeminiAPIError, match="generation failed: HTTP 400: INVALID_ARGUMENT"):
            provider.generate("Query")

        assert client.models.generate_content.call_count == 1

    def test_permanent_authentication_error_fails_fast_without_retrying(self) -> None:
        client = MagicMock()
        err_401 = RuntimeError("HTTP 401: UNAUTHENTICATED: API_KEY_INVALID")
        client.models.generate_content.side_effect = err_401

        provider = GeminiProvider(max_retries=3, client=client)

        with pytest.raises(GeminiAPIError, match="authentication or authorization failure"):
            provider.generate("Query")

        assert client.models.generate_content.call_count == 1

    def test_permanent_not_found_error_fails_fast_without_retrying(self) -> None:
        client = MagicMock()
        err_404 = RuntimeError("HTTP 404: NOT_FOUND: Model 'gemini-nonexistent' does not exist.")
        client.models.generate_content.side_effect = err_404

        provider = GeminiProvider(max_retries=3, client=client)

        with pytest.raises(GeminiAPIError, match="generation failed: HTTP 404: NOT_FOUND"):
            provider.generate("Query")

        assert client.models.generate_content.call_count == 1

    def test_status_code_attribute_recognition(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("time.sleep", lambda s: None)

        class CustomSDKException(Exception):
            def __init__(self, message: str, status_code: int) -> None:
                super().__init__(message)
                self.status_code = status_code

        client = MagicMock()
        client.models.generate_content.side_effect = CustomSDKException(
            "Transient gateway issue", 502
        )

        provider = GeminiProvider(max_retries=1, client=client)
        with pytest.raises(GeminiAPIError, match="generation failed"):
            provider.generate("Query")

        assert client.models.generate_content.call_count == 2

    def test_status_code_permanent_rejection(self) -> None:
        class CustomSDKException(Exception):
            def __init__(self, message: str, status_code: int) -> None:
                super().__init__(message)
                self.status_code = status_code

        client = MagicMock()
        client.models.generate_content.side_effect = CustomSDKException("Invalid argument", 400)

        provider = GeminiProvider(max_retries=3, client=client)
        with pytest.raises(GeminiAPIError, match="generation failed"):
            provider.generate("Query")

        assert client.models.generate_content.call_count == 1

    def test_client_raises_gemini_provider_error_directly(self) -> None:
        client = MagicMock()
        client.models.generate_content.side_effect = GeminiRateLimitError("Direct rate limit")

        provider = GeminiProvider(client=client)
        with pytest.raises(GeminiRateLimitError, match="Direct rate limit"):
            provider.generate("Query")

    def test_load_genai_sdk_success(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake_genai = MagicMock()
        monkeypatch.setattr(
            "builtins.__import__",
            lambda name, *args, **kwargs: (
                MagicMock(genai=fake_genai) if name == "google" else fake_genai
            ),
        )
        sdk = _load_genai_sdk()
        assert sdk is not None

    def test_client_initialization_configures_timeout_and_single_attempt(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_client_instance = MagicMock()
        fake_genai = MagicMock()
        fake_genai.Client.return_value = fake_client_instance

        monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyTestKeyForInitialization")
        monkeypatch.setattr("app.synthesis.providers.gemini._load_genai_sdk", lambda: fake_genai)

        provider = GeminiProvider(timeout_seconds=25.0)
        client = provider._get_or_create_client()

        assert client is fake_client_instance
        fake_genai.Client.assert_called_once_with(
            api_key="AIzaSyTestKeyForInitialization",
            http_options={"api_version": "v1beta", "timeout": 25000, "retry_options": {"attempts": 1}},
        )

    def test_effective_retry_configuration_passed_to_generate_content(self) -> None:
        mock_resp = MockGenerateContentResponse(text="Success response")
        client = create_mock_client(mock_resp)
        provider = GeminiProvider(timeout_seconds=18.0, client=client)

        resp = provider.generate("Test query")
        assert resp.content == "Success response"

        client.models.generate_content.assert_called_once()
        _, kwargs = client.models.generate_content.call_args
        cfg = kwargs["config"]
        if isinstance(cfg, dict):
            assert cfg["http_options"]["timeout"] == 18000
            assert cfg["http_options"]["retry_options"] == {"attempts": 1}
        else:
            assert cfg.http_options.timeout == 18000
            attempts = (
                cfg.http_options.retry_options.attempts
                if hasattr(cfg.http_options.retry_options, "attempts")
                else cfg.http_options.retry_options["attempts"]
            )
            assert attempts == 1

    def test_permanent_safety_error_in_dispatch_fails_fast_without_retrying(self) -> None:
        client = MagicMock()
        client.models.generate_content.side_effect = RuntimeError(
            "Safety policy violation: Content blocked by moderation filters."
        )

        provider = GeminiProvider(max_retries=3, client=client)

        with pytest.raises(GeminiSafetyBlockedError, match="blocked by safety policy"):
            provider.generate("Query")

        assert client.models.generate_content.call_count == 1

    def test_permanent_permission_denied_class_fails_fast_without_retrying(self) -> None:
        class PermissionDenied(Exception):
            pass

        client = MagicMock()
        client.models.generate_content.side_effect = PermissionDenied(
            "The caller does not have permission"
        )

        provider = GeminiProvider(max_retries=3, client=client)

        with pytest.raises(GeminiAPIError, match="authentication or authorization failure"):
            provider.generate("Query")

        assert client.models.generate_content.call_count == 1

    def test_permanent_invalid_argument_class_fails_fast_without_retrying(self) -> None:
        class InvalidArgument(Exception):
            pass

        client = MagicMock()
        client.models.generate_content.side_effect = InvalidArgument(
            "Invalid field value in request"
        )

        provider = GeminiProvider(max_retries=3, client=client)

        with pytest.raises(GeminiAPIError, match="generation failed"):
            provider.generate("Query")

        assert client.models.generate_content.call_count == 1


# ==============================================================================
# 9. Secret Handling Regression Tests
# ==============================================================================


class TestGeminiSecretHandlingRegressions:
    """Verifies that API keys, bearer tokens, headers, and query secrets never leak."""

    def test_redacts_aiza_key_in_upstream_error(self) -> None:
        raw_msg = (
            "API call to https://generativelanguage.googleapis.com failed: "
            "AIzaSyD3x9L_1234567890abcdefghijklmn is invalid"
        )
        sanitized = sanitize_error_message(raw_msg)
        assert "AIzaSy" not in sanitized
        assert "[REDACTED_GEMINI_KEY]" in sanitized

    def test_redacts_bearer_token(self) -> None:
        raw_msg = (
            "Header Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.abc.def expired"
        )
        sanitized = sanitize_error_message(raw_msg)
        assert "eyJhbGci" not in sanitized
        assert "Bearer [REDACTED_TOKEN]" in sanitized

    def test_redacts_url_key_param(self) -> None:
        raw_msg = "GET https://generativelanguage.googleapis.com/v1beta/models?key=AIzaSySecret123&alt=json 403 Forbidden"
        sanitized = sanitize_error_message(raw_msg)
        assert "AIzaSySecret123" not in sanitized
        assert "key=[REDACTED]" in sanitized

    def test_redacts_goog_api_key_header(self) -> None:
        raw_msg = "Failed with x-goog-api-key: secret-api-key-998877"
        sanitized = sanitize_error_message(raw_msg)
        assert "secret-api-key-998877" not in sanitized
        assert "x-goog-api-key: [REDACTED]" in sanitized

    def test_redacts_generic_auth_header(self) -> None:
        raw_msg = "Failed with Authorization: Basic dXNlcjpwYXNz"
        sanitized = sanitize_error_message(raw_msg)
        assert "dXNlcjpwYXNz" not in sanitized
        assert "Authorization: [REDACTED]" in sanitized

    def test_redacts_environment_gemini_api_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GEMINI_API_KEY", "my-secret-arbitrary-env-key-456")
        raw_msg = "Connection to endpoint with my-secret-arbitrary-env-key-456 dropped"
        sanitized = sanitize_error_message(raw_msg)
        assert "my-secret-arbitrary-env-key-456" not in sanitized
        assert "[REDACTED_API_KEY]" in sanitized

    def test_redacts_extra_key(self) -> None:
        sanitized = sanitize_error_message(
            "Error with custom-key-789 in payload", extra_key="custom-key-789"
        )
        assert "custom-key-789" not in sanitized
        assert "[REDACTED_API_KEY]" in sanitized

    def test_exception_propagation_never_leaks_secrets_in_provider_errors(self) -> None:
        client = MagicMock()
        client.models.generate_content.side_effect = RuntimeError(
            "Call to https://generativelanguage.googleapis.com/v1beta/models?key=AIzaSySecret999 "
            "failed with header x-goog-api-key: AIzaSyHeader111 and Bearer token12345"
        )
        provider = GeminiProvider(max_retries=0, client=client)

        with pytest.raises(GeminiAPIError) as exc_info:
            provider.generate("Test prompt")

        err_str = str(exc_info.value)
        assert "AIzaSySecret999" not in err_str
        assert "AIzaSyHeader111" not in err_str
        assert "token12345" not in err_str
        assert "[REDACTED]" in err_str
