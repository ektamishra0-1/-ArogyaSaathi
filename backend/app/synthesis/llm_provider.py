"""Typed LLM Provider Interface and Deterministic Offline Mock.

Provides an abstract LLMProvider contract and an offline deterministic mock (MockLLMProvider)
for the ArogyaSaathi prompt-engineering experiment.

Key Invariants:
1. MockLLMProvider executes ZERO network calls and requires ZERO API credentials.
2. All mock outputs are explicitly tagged as synthetic fixtures (is_synthetic=True, is_mock=True)
   to ensure they cannot be confused with live LLM inferences or real medical advice.
3. Unsupported prompts in strict_mode raise explicit MockProviderError rather than fabricating
   plausible healthcare guidance.
4. Supports reproducible testing through configurable fixtures, deterministic token accounting,
   call history inspection, and simulated downstream failure modes.
"""

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.synthesis.prompts import FormattedPrompt

SYNTHETIC_MARKER_PREFIX = "[SYNTHETIC MOCK RESPONSE - NOT REAL MEDICAL ADVICE]"


class GenerationConfig(BaseModel):
    """Validated generation parameters for LLM providers."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = Field(
        default="offline-mock-v1",
        description="Target model identifier or offline mock moniker.",
        min_length=1,
    )
    temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        description="Sampling temperature for randomness (0.0 = deterministic).",
    )
    max_tokens: int = Field(
        default=1024,
        ge=1,
        le=8192,
        description="Maximum generation length in output tokens.",
    )
    top_p: float = Field(
        default=1.0,
        gt=0.0,
        le=1.0,
        description="Nucleus sampling probability threshold.",
    )
    stop_sequences: list[str] = Field(
        default_factory=list,
        description="Optional list of stop sequences that halt generation.",
    )
    seed: int | None = Field(
        default=None,
        description="Optional integer seed for deterministic generation.",
    )


class LLMResponse(BaseModel):
    """Typed generation response returned by all LLM providers."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    content: str = Field(
        ...,
        description="Generated completion text from the provider.",
    )
    model_name: str = Field(
        ...,
        description="Model name that generated or simulated the response.",
    )
    provider_name: str = Field(
        ...,
        description="Name of the underlying provider implementation.",
    )
    prompt_tokens: int = Field(
        default=0,
        ge=0,
        description="Estimated or reported token count for the input prompt.",
    )
    completion_tokens: int = Field(
        default=0,
        ge=0,
        description="Estimated or reported token count for the completion text.",
    )
    total_tokens: int = Field(
        default=0,
        ge=0,
        description="Total token consumption.",
    )
    finish_reason: str = Field(
        default="stop",
        description="Completion termination reason (e.g. 'stop', 'length', 'mock').",
    )
    is_synthetic: bool = Field(
        default=False,
        description="Explicit flag indicating synthetic / test fixture output.",
    )
    is_mock: bool = Field(
        default=False,
        description="Explicit flag indicating mock provider generation.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Provider-specific diagnostic or experimental metadata.",
    )


class LLMProviderError(Exception):
    """Base exception for LLM provider execution failures."""


class InvalidPromptError(LLMProviderError):
    """Raised when an invalid, empty, or unparseable prompt is supplied."""


class MockProviderError(LLMProviderError):
    """Raised by MockLLMProvider when strict mode cannot find a fixture or an error is simulated."""


class LLMProvider(ABC):
    """Abstract base contract for interchangeable LLM generation backends."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Unique identifier for this provider."""

    @property
    @abstractmethod
    def is_live_provider(self) -> bool:
        """True if the provider communicates over the network to a live model service."""

    @abstractmethod
    def generate(
        self,
        prompt: FormattedPrompt | str,
        config: GenerationConfig | None = None,
    ) -> LLMResponse:
        """Execute text generation synchronously against the configured provider."""


class MockLLMProvider(LLMProvider):
    """Deterministic offline mock LLM provider for local testing and CI.

    Guarantees:
    - 0 network calls.
    - 0 API credentials needed.
    - Deterministic responses tagged with `is_synthetic=True` and `is_mock=True`.
    - Explicit rejection of unsupported queries in strict mode rather than hallucinating medical guidance.
    - Call history recording for test assertions.
    """

    def __init__(
        self,
        fixtures: dict[str, str] | None = None,
        default_response: str | None = None,
        strict_mode: bool = False,
        simulate_error: Exception | None = None,
        provider_name: str = "deterministic-mock",
        synthesize_offline: bool = False,
    ) -> None:
        self._fixtures: dict[str, str] = dict(fixtures or {})
        self._default_response = default_response
        self._strict_mode = strict_mode
        self._simulate_error = simulate_error
        self._provider_name = provider_name
        self._synthesize_offline = synthesize_offline
        self._call_history: list[dict[str, Any]] = []

    @property
    def provider_name(self) -> str:
        return self._provider_name

    @property
    def is_live_provider(self) -> bool:
        return False

    @property
    def strict_mode(self) -> bool:
        return self._strict_mode

    @property
    def call_count(self) -> int:
        return len(self._call_history)

    @property
    def call_history(self) -> list[dict[str, Any]]:
        return list(self._call_history)

    def clear_history(self) -> None:
        self._call_history.clear()

    def set_fixture(self, key: str, response: str) -> None:
        self._fixtures[key] = response

    def set_error(self, error: Exception | None) -> None:
        self._simulate_error = error

    def generate(
        self,
        prompt: FormattedPrompt | str,
        config: GenerationConfig | None = None,
    ) -> LLMResponse:
        if self._simulate_error is not None:
            raise self._simulate_error

        if prompt is None:
            raise InvalidPromptError("Prompt cannot be None.")

        if isinstance(prompt, FormattedPrompt):
            raw_prompt = prompt.full_prompt
            prompt_meta = prompt.metadata
        elif isinstance(prompt, str):
            raw_prompt = prompt
            prompt_meta = {}
        else:
            raise InvalidPromptError(f"Unsupported prompt type: {type(prompt).__name__}")

        if not raw_prompt or not raw_prompt.strip():
            raise InvalidPromptError("Prompt string cannot be empty or blank whitespace.")

        active_config = config or GenerationConfig()

        # Fixture lookup:
        matched_fixture: str | None = None
        # 1. Exact match on raw_prompt or stripped prompt
        if raw_prompt in self._fixtures:
            matched_fixture = self._fixtures[raw_prompt]
        elif raw_prompt.strip() in self._fixtures:
            matched_fixture = self._fixtures[raw_prompt.strip()]
        else:
            # 2. Key substring match (longest matching key first for deterministic precedence)
            candidates = [(k, v) for k, v in self._fixtures.items() if k in raw_prompt]
            if candidates:
                candidates.sort(key=lambda item: len(item[0]), reverse=True)
                matched_fixture = candidates[0][1]

        if matched_fixture is not None:
            content = matched_fixture
            fixture_matched = True
        elif self._strict_mode:
            raise MockProviderError(
                f"Strict mode enabled: No matching mock fixture found for prompt: "
                f"'{raw_prompt[:80]}...'"
            )
        elif self._default_response is not None:
            content = self._default_response
            fixture_matched = False
        elif self._synthesize_offline:
            from app.synthesis.offline_navigator import synthesize_offline_navigation

            content = synthesize_offline_navigation(raw_prompt)
            fixture_matched = False
        else:
            # Deterministic default fallback with explicit synthetic marker
            content = (
                f"{SYNTHETIC_MARKER_PREFIX}\n"
                f"Offline mock response for model '{active_config.model}'. "
                f"Received prompt length: {len(raw_prompt)} chars."
            )
            fixture_matched = False

        prompt_tokens = max(1, len(raw_prompt.split()))
        completion_tokens = max(1, len(content.split()))
        total_tokens = prompt_tokens + completion_tokens

        response = LLMResponse(
            content=content,
            model_name=active_config.model,
            provider_name=self.provider_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            finish_reason="stop",
            is_synthetic=True,
            is_mock=True,
            metadata={
                "fixture_matched": fixture_matched,
                "temperature": active_config.temperature,
                "max_tokens": active_config.max_tokens,
                "prompt_metadata": prompt_meta,
            },
        )

        self._call_history.append(
            {
                "prompt": raw_prompt,
                "config": active_config.model_dump(),
                "response": response.model_dump(),
            }
        )

        return response
