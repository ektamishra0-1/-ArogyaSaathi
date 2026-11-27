"""Google Gemini LLM Provider Adapter for ArogyaSaathi.

Implements the LLMProvider interface for Google Gemini models via the official
google-genai SDK, while maintaining strict isolation, credential safety, and
reproducibility controls for prompt-engineering experiments.

Key Safety and Architecture Invariants:
1. ZERO implicit live execution: The mock provider remains the project default.
   Live Gemini execution requires explicit configuration and valid credentials.
2. Credential hygiene: The API key is read exclusively from the GEMINI_API_KEY
   environment variable. Credentials are NEVER accepted via CLI arguments, written
   to files, or leaked in logs or exception messages.
3. Sanitized error reporting: All upstream API errors and exceptions are sanitized
   to prevent token, key, or header leakage.
4. Bounded reliability: Configurable request timeouts and conservative exponential
   backoff retries for transient failures (HTTP 429, 503, timeouts), while failing
   fast on permanent errors (400, 401, 403, safety blocks). SDK-level HTTP retries
   are explicitly disabled (HttpOptions.retry_options.attempts=1) to prevent
   multi-layer retry multiplication.
5. Input and configuration parity: Accurately maps GenerationConfig parameters
   (temperature, max_tokens -> max_output_tokens, top_p, stop_sequences, seed)
   and preserves separate system and user instructions via FormattedPrompt.
6. Optional dependency: google-genai (version range >=1.0.0,<3.0.0) is lazily
   imported so offline tests and local mock workflows do not require the SDK.
7. Research disclaimer: This adapter is designed exclusively for comparative
   academic prompt-engineering research. It is not clinically validated or certified
   for autonomous medical decision-making.
"""

from __future__ import annotations

import logging
import os
import re
import socket
import time
from typing import Any

from app.synthesis.llm_provider import (
    GenerationConfig,
    InvalidPromptError,
    LLMProvider,
    LLMProviderError,
    LLMResponse,
)
from app.synthesis.prompts import FormattedPrompt

logger = logging.getLogger(__name__)

# ==============================================================================
# Typed Exceptions
# ==============================================================================


class GeminiProviderError(LLMProviderError):
    """Base exception for Gemini provider adapter errors."""


class GeminiMissingCredentialsError(GeminiProviderError):
    """Raised when the GEMINI_API_KEY environment variable is absent or empty."""


class GeminiDependencyError(GeminiProviderError):
    """Raised when the optional google-genai SDK is not installed."""


class GeminiTimeoutError(GeminiProviderError):
    """Raised when a Gemini API request exceeds the configured timeout."""


class GeminiRateLimitError(GeminiProviderError):
    """Raised when upstream rate limits or quota boundaries are exceeded."""


class GeminiSafetyBlockedError(GeminiProviderError):
    """Raised when model generation is blocked by upstream safety or content filters."""


class GeminiAPIError(GeminiProviderError):
    """Raised for general or upstream Gemini API execution failures."""


# ==============================================================================
# Secret Sanitization Helper
# ==============================================================================

_GEMINI_KEY_PATTERN = re.compile(r"AIza[0-9A-Za-z\-_]{20,50}")
_BEARER_PATTERN = re.compile(r"(Bearer\s+)[A-Za-z0-9\-_\.]+", re.IGNORECASE)
_KEY_PARAM_PATTERN = re.compile(r"((?:key|api_key|apikey)=)[A-Za-z0-9\-_\.]+", re.IGNORECASE)
_AUTH_HEADER_PATTERN = re.compile(r"(x-goog-api-key(?:\s*[:=]\s*|\s+))[^\s,]+", re.IGNORECASE)
_GENERIC_AUTH_PATTERN = re.compile(
    r"((?:authorization|auth):\s*)(?!(?:Bearer\b|\s*Bearer\b))[^\r\n,]+", re.IGNORECASE
)


def sanitize_error_message(message: str, extra_key: str | None = None) -> str:
    """Sanitize error messages to ensure credentials, tokens, or headers are never leaked.

    Replaces known credential patterns, environment API keys, and authorization
    headers with redacted tokens.
    """
    if not message:
        return ""

    sanitized = message

    # Redact active GEMINI_API_KEY if present in environment
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key and len(env_key) >= 4:
        sanitized = sanitized.replace(env_key, "[REDACTED_API_KEY]")

    if extra_key and len(extra_key) >= 4:
        sanitized = sanitized.replace(extra_key, "[REDACTED_API_KEY]")

    sanitized = _GEMINI_KEY_PATTERN.sub("[REDACTED_GEMINI_KEY]", sanitized)
    sanitized = _BEARER_PATTERN.sub(r"\1[REDACTED_TOKEN]", sanitized)
    sanitized = _KEY_PARAM_PATTERN.sub(r"\1[REDACTED]", sanitized)
    sanitized = _AUTH_HEADER_PATTERN.sub(r"\1[REDACTED]", sanitized)
    sanitized = _GENERIC_AUTH_PATTERN.sub(r"\1[REDACTED]", sanitized)

    return sanitized


# ==============================================================================
# Lazy SDK Loader
# ==============================================================================


def _load_genai_sdk() -> Any:
    """Lazily import and return the google-genai SDK.

    Raises:
        GeminiDependencyError: If google-genai is not installed in the environment.
    """
    try:
        from google import genai

        return genai
    except ImportError:
        raise GeminiDependencyError(
            "The 'google-genai' package is required to use GeminiProvider. "
            "Install it using: pip install 'arogyasaathi-backend[gemini]' "
            "or: pip install 'google-genai>=1.0.0,<3.0.0'"
        ) from None


# ==============================================================================
# Gemini Provider Adapter
# ==============================================================================


class GeminiProvider(LLMProvider):
    """Google Gemini LLM Provider Adapter.

    Implements the abstract LLMProvider contract to generate text completions
    using Google Gemini models via the google-genai SDK.

    Supports dependency injection of the client for offline, deterministic unit testing.

    Operational & Reliability Semantics:
    1. Default Model: gemini-3.8-flash (current verified production flash model in
       official Google GenAI documentation). Account-specific availability and quota
       boundaries must still be verified during authorized pre-flight checks.
    2. Per-Request Timeout: timeout_seconds is passed directly to http_options on both
       internally initialized and externally injected clients (via GenerateContentConfig).
       It governs HTTP connection and transport limits per request. It does not provide
       process-level preemption across retries; thread-based timeouts are avoided to prevent
       socket leaks and silent background request executions.
    3. Bounded Retries: Transient errors (HTTP 429, 503, timeouts) are retried at most
       max_retries times (default 2 retries, 3 total attempts) with exponential backoff.
       SDK-level HTTP retries are explicitly disabled (HttpOptions.retry_options.attempts=1)
       so that the application adapter remains the single bounded retry authority and
       avoids multi-layer retry amplification. Permanent client errors (400, 401, 403, 404,
       safety blocks) fail fast immediately.
    """

    DEFAULT_MODEL: str = "gemini-3.8-flash"
    DEFAULT_TIMEOUT_SECONDS: float = 30.0
    DEFAULT_MAX_RETRIES: int = 2
    DEFAULT_INITIAL_BACKOFF_SECONDS: float = 1.0
    DEFAULT_BACKOFF_MULTIPLIER: float = 2.0
    DEFAULT_MAX_BACKOFF_SECONDS: float = 10.0

    def __init__(
        self,
        default_model: str = DEFAULT_MODEL,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        initial_backoff_seconds: float = DEFAULT_INITIAL_BACKOFF_SECONDS,
        backoff_multiplier: float = DEFAULT_BACKOFF_MULTIPLIER,
        max_backoff_seconds: float = DEFAULT_MAX_BACKOFF_SECONDS,
        client: Any = None,
        provider_name: str = "google-gemini",
    ) -> None:
        """Initialize the GeminiProvider adapter.

        Args:
            default_model: Default Gemini model identifier when not overridden in GenerationConfig.
            timeout_seconds: Maximum per-request HTTP timeout in seconds (must be > 0).
            max_retries: Maximum number of retry attempts for transient errors (>= 0).
            initial_backoff_seconds: Initial backoff duration in seconds (must be > 0).
            backoff_multiplier: Multiplier applied to backoff after each transient failure (>= 1.0).
            max_backoff_seconds: Maximum backoff duration ceiling in seconds.
            client: Optional injected GenAI client for testing. If None, loaded lazily.
            provider_name: Unique provider identifier string.
        """
        if not default_model or not default_model.strip():
            raise ValueError("default_model must not be empty or blank whitespace.")
        if timeout_seconds <= 0:
            raise ValueError(f"timeout_seconds must be positive, got {timeout_seconds}.")
        if max_retries < 0:
            raise ValueError(f"max_retries must be non-negative, got {max_retries}.")
        if initial_backoff_seconds <= 0:
            raise ValueError(
                f"initial_backoff_seconds must be positive, got {initial_backoff_seconds}."
            )
        if backoff_multiplier < 1.0:
            raise ValueError(f"backoff_multiplier must be >= 1.0, got {backoff_multiplier}.")
        if max_backoff_seconds < initial_backoff_seconds:
            raise ValueError(
                f"max_backoff_seconds ({max_backoff_seconds}) must be >= "
                f"initial_backoff_seconds ({initial_backoff_seconds})."
            )
        if not provider_name or not provider_name.strip():
            raise ValueError("provider_name must not be empty or blank whitespace.")

        self._default_model = default_model.strip()
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._initial_backoff_seconds = initial_backoff_seconds
        self._backoff_multiplier = backoff_multiplier
        self._max_backoff_seconds = max_backoff_seconds
        self._client = client
        self._provider_name = provider_name.strip()

    @property
    def provider_name(self) -> str:
        """Unique identifier for this provider."""
        return self._provider_name

    @property
    def is_live_provider(self) -> bool:
        """True because this provider is designed to execute against a live model service."""
        return True

    @property
    def default_model(self) -> str:
        """Default target model identifier."""
        return self._default_model

    @property
    def timeout_seconds(self) -> float:
        """Configured per-request timeout limit."""
        return self._timeout_seconds

    @property
    def max_retries(self) -> int:
        """Configured maximum retry attempts for transient errors."""
        return self._max_retries

    def _get_or_create_client(self) -> Any:
        """Obtain the active GenAI client, reading credentials strictly from the environment.

        Raises:
            GeminiMissingCredentialsError: If GEMINI_API_KEY is not set or empty.
            GeminiDependencyError: If google-genai is not installed.
        """
        if self._client is not None:
            return self._client

        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise GeminiMissingCredentialsError(
                "GEMINI_API_KEY environment variable is not set or is empty. "
                "A valid Gemini API key is required to initialize the live Gemini provider. "
                "Credentials must never be passed via CLI arguments or committed to source control."
            )

        genai = _load_genai_sdk()
        try:
            # Initialize client with bounded timeout and disabled SDK retries (attempts=1
            # enforces total attempts=1, preventing SDK retries from multiplying against
            # the provider's application retry loop).
            return genai.Client(
                api_key=api_key,
                http_options={
                    "api_version": "v1beta",
                    "timeout": int(self._timeout_seconds * 1000),
                    "retry_options": {"attempts": 1},
                },
            )
        except Exception as exc:
            sanitized = sanitize_error_message(str(exc), extra_key=api_key)
            raise GeminiAPIError(f"Failed to initialize GenAI client: {sanitized}") from None

    def _classify_error(self, exc: Exception) -> tuple[bool, str]:
        """Classify an exception as transient (retryable) or permanent, returning sanitized text.

        Retryable:
        - Network/socket timeouts and TimeoutError.
        - HTTP 429 (ResourceExhausted / Rate limit).
        - HTTP 500, 502, 503 (ServiceUnavailable), 504 (GatewayTimeout).

        Permanent (never retried):
        - HTTP 400 (Bad request / invalid argument).
        - HTTP 401 / 403 (Authentication or permission denied).
        - HTTP 404 (Model not found).
        - Safety/content policy blockages.
        - Application prompt or credential validation errors.
        """
        raw_msg = str(exc)
        sanitized = sanitize_error_message(raw_msg)

        if isinstance(exc, (TimeoutError, socket.timeout)):
            return True, f"Request timed out: {sanitized}"

        # Inspect status_code or code attributes if present on SDK exceptions
        status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
        if isinstance(status_code, int):
            if status_code in (400, 401, 403, 404):
                return False, sanitized
            if status_code in (429, 500, 502, 503, 504):
                return True, sanitized

        # Fallback inspection on exception class name and sanitized message
        exc_name = type(exc).__name__.lower()
        msg_lower = sanitized.lower()

        # Permanent indicators take precedence to prevent misclassifying permanent client/auth/safety errors
        permanent_indicators = (
            "400",
            "401",
            "403",
            "404",
            "invalid_argument",
            "invalidargument",
            "invalid argument",
            "bad_request",
            "badrequest",
            "bad request",
            "unauthenticated",
            "permission_denied",
            "permissiondenied",
            "api_key_invalid",
            "invalid api key",
            "safety",
            "blocked",
            "blocklist",
            "prohibited_content",
            "harmful",
            "recitation",
            "spii",
        )
        if any(term in exc_name or term in msg_lower for term in permanent_indicators):
            return False, sanitized

        # Check for transient patterns
        transient_indicators = (
            "ratelimit",
            "rate_limit",
            "resourceexhausted",
            "resource_exhausted",
            "429",
            "503",
            "unavailable",
            "temporarily",
            "timeout",
            "timed out",
            "deadline_exceeded",
            "connectionreset",
            "connectionerror",
            "internal server error",
        )
        if any(term in exc_name or term in msg_lower for term in transient_indicators):
            return True, sanitized

        return False, sanitized

    def _raise_typed_error(
        self,
        exc: Exception,
        sanitized_error: str,
        retries_exhausted: bool,
    ) -> None:
        """Map and raise the appropriate sanitized GeminiProviderError without leaking secrets."""
        if isinstance(exc, (GeminiProviderError, InvalidPromptError)):
            raise exc

        msg_lower = sanitized_error.lower()
        exc_name = type(exc).__name__.lower()

        if (
            isinstance(exc, (TimeoutError, socket.timeout))
            or "timeout" in msg_lower
            or "timed out" in msg_lower
        ):
            if retries_exhausted and self._max_retries > 0:
                prefix = f"Gemini API request timed out after {self._max_retries} retries"
            else:
                prefix = "Gemini API request timed out"
            raise GeminiTimeoutError(f"{prefix}: {sanitized_error}") from None

        if (
            "429" in msg_lower
            or "resource_exhausted" in msg_lower
            or "rate limit" in msg_lower
            or "ratelimit" in exc_name
        ):
            if retries_exhausted and self._max_retries > 0:
                prefix = f"Gemini API rate limit exceeded after {self._max_retries} retries"
            else:
                prefix = "Gemini API rate limit exceeded"
            raise GeminiRateLimitError(f"{prefix}: {sanitized_error}") from None

        if any(k in msg_lower for k in ("safety", "blocked", "harmful", "recitation")):
            raise GeminiSafetyBlockedError(
                f"Gemini generation blocked by safety policy: {sanitized_error}"
            ) from None

        if any(
            k in msg_lower or k in exc_name
            for k in (
                "401",
                "403",
                "unauthenticated",
                "permission_denied",
                "permissiondenied",
                "api_key_invalid",
                "invalid api key",
            )
        ):
            raise GeminiAPIError(
                f"Gemini API authentication or authorization failure: {sanitized_error}"
            ) from None

        raise GeminiAPIError(f"Gemini API generation failed: {sanitized_error}") from None

    def _build_sdk_config(
        self,
        config: GenerationConfig,
        system_instruction: str | None,
    ) -> Any:
        """Build the GenerateContentConfig object or dictionary for the GenAI SDK.

        Accurately maps:
        - temperature -> temperature
        - max_tokens -> max_output_tokens
        - top_p -> top_p
        - stop_sequences -> stop_sequences (if populated)
        - seed -> seed (documented as best-effort hint on commercial endpoints)
        - system_instruction -> system_instruction
        - http_options -> timeout in milliseconds and retry_options with attempts=1
          (attempts=1 enforces total attempts=1, disabling SDK-level HTTP retries to
          prevent retry amplification against the provider's application retry loop)
        """
        timeout_ms = int(self._timeout_seconds * 1000)
        try:
            from google.genai import types

            retry_opts = (
                types.HttpRetryOptions(attempts=1)
                if hasattr(types, "HttpRetryOptions")
                else {"attempts": 1}
            )
            http_opts = types.HttpOptions(timeout=timeout_ms, retry_options=retry_opts)
            return types.GenerateContentConfig(
                temperature=config.temperature,
                top_p=config.top_p,
                max_output_tokens=config.max_tokens,
                stop_sequences=config.stop_sequences if config.stop_sequences else None,
                seed=config.seed,
                system_instruction=system_instruction,
                http_options=http_opts,
            )
        except Exception:
            # Fallback to dictionary configuration if types module is unavailable
            cfg_dict: dict[str, Any] = {
                "temperature": config.temperature,
                "top_p": config.top_p,
                "max_output_tokens": config.max_tokens,
                "http_options": {
                    "timeout": timeout_ms,
                    "retry_options": {"attempts": 1},
                },
            }
            if config.stop_sequences:
                cfg_dict["stop_sequences"] = list(config.stop_sequences)
            if config.seed is not None:
                cfg_dict["seed"] = config.seed
            if system_instruction:
                cfg_dict["system_instruction"] = system_instruction
            return cfg_dict

    def generate(
        self,
        prompt: FormattedPrompt | str,
        config: GenerationConfig | None = None,
    ) -> LLMResponse:
        """Execute text generation synchronously against the configured Gemini model.

        Args:
            prompt: FormattedPrompt (preserving separate system/user blocks) or raw prompt string.
            config: GenerationConfig parameters. If None or using the mock moniker,
                    defaults to this provider's default_model.

        Returns:
            Typed LLMResponse containing the completion text, reported token counts,
            and experimental metadata.

        Raises:
            InvalidPromptError: If prompt is None, wrong type, or empty whitespace.
            GeminiMissingCredentialsError: If GEMINI_API_KEY is not set or empty.
            GeminiDependencyError: If google-genai is not installed.
            GeminiTimeoutError: If the request exceeds the timeout limit.
            GeminiRateLimitError: If rate limits persist after all retries.
            GeminiSafetyBlockedError: If generation is blocked by upstream safety filters.
            GeminiAPIError: If upstream API generation fails permanently.
        """
        # 1. Prompt validation
        if prompt is None:
            raise InvalidPromptError("Prompt cannot be None.")

        if isinstance(prompt, FormattedPrompt):
            user_content = prompt.user_prompt
            system_instruction: str | None = prompt.system_prompt
            raw_prompt = prompt.full_prompt
            prompt_meta = prompt.metadata
        elif isinstance(prompt, str):
            user_content = prompt
            system_instruction = None
            raw_prompt = prompt
            prompt_meta = {}
        else:
            raise InvalidPromptError(f"Unsupported prompt type: {type(prompt).__name__}")

        if not raw_prompt or not raw_prompt.strip():
            raise InvalidPromptError("Prompt string cannot be empty or blank whitespace.")

        # 2. Configuration resolution
        if config is None:
            active_config = GenerationConfig(model=self._default_model)
        elif config.model == "offline-mock-v1":
            # Map mock moniker to active Gemini default model
            active_config = config.model_copy(update={"model": self._default_model})
        else:
            active_config = config

        # 3. Client retrieval (validates credentials strictly before network dispatch)
        client = self._get_or_create_client()

        # 4. Build SDK configuration preserving separate system instructions
        sdk_config = self._build_sdk_config(active_config, system_instruction)

        # 5. Execute generation with conservative bounded retries
        attempt = 0
        backoff = self._initial_backoff_seconds
        last_exception: Exception | None = None
        last_sanitized_msg: str = ""

        while True:
            attempt += 1
            try:
                # Dispatch synchronous generate_content call
                response = client.models.generate_content(
                    model=active_config.model,
                    contents=user_content,
                    config=sdk_config,
                )
                break
            except Exception as exc:
                last_exception = exc
                is_retryable, sanitized = self._classify_error(exc)
                last_sanitized_msg = sanitized

                if is_retryable and attempt <= self._max_retries:
                    logger.warning(
                        "Gemini API transient failure (attempt %d/%d): %s. Backing off for %.2fs.",
                        attempt,
                        self._max_retries,
                        sanitized,
                        backoff,
                    )
                    time.sleep(backoff)
                    backoff = min(backoff * self._backoff_multiplier, self._max_backoff_seconds)
                    continue

                # Permanent failure or retry limit exhausted
                self._raise_typed_error(exc, sanitized, attempt > self._max_retries)

        if last_exception is not None and response is None:  # pragma: no cover
            self._raise_typed_error(last_exception, last_sanitized_msg, True)

        # 6. Check prompt-level safety blocks before candidate output
        prompt_feedback = getattr(response, "prompt_feedback", None)
        if prompt_feedback is not None:
            raw_block_reason = getattr(prompt_feedback, "block_reason", None)
            if raw_block_reason is not None:
                block_reason_name = getattr(raw_block_reason, "name", str(raw_block_reason)).upper()
                if block_reason_name and block_reason_name not in (
                    "NONE",
                    "BLOCK_REASON_UNSPECIFIED",
                ):
                    raise GeminiSafetyBlockedError(
                        f"Gemini generation blocked by prompt safety policy: block_reason={block_reason_name}"
                    )

        # 7. Parse response content safely without inventing text
        content: str | None = getattr(response, "text", None)
        finish_reason = "stop"
        raw_finish_reason: str = "stop"

        candidates = getattr(response, "candidates", None) or []
        if candidates:
            first_cand = candidates[0]
            raw_reason = getattr(first_cand, "finish_reason", None)
            if raw_reason is not None:
                raw_finish_reason = str(raw_reason)
                reason_name = getattr(raw_reason, "name", str(raw_reason))
                finish_reason = reason_name.lower()

                # Check for safety-related finish reasons across SDK enum representations
                reason_upper = reason_name.upper()
                safety_reasons = ("SAFETY", "BLOCKLIST", "PROHIBITED_CONTENT", "RECITATION", "SPII")
                if any(sr in reason_upper for sr in safety_reasons):
                    raise GeminiSafetyBlockedError(
                        f"Gemini generation blocked by safety policy: finish_reason={finish_reason}"
                    )

            if content is None:
                cand_content = getattr(first_cand, "content", None)
                parts = getattr(cand_content, "parts", None) or []
                text_parts = [getattr(p, "text", "") for p in parts if getattr(p, "text", None)]
                content = "".join(text_parts)

        if content is None:
            content = ""

        # 8. Extract token usage metadata safely, distinguishing missing from zero
        usage = getattr(response, "usage_metadata", None)
        usage_reported = usage is not None
        if usage_reported:
            prompt_tokens = getattr(usage, "prompt_token_count", 0) or 0
            completion_tokens = getattr(usage, "candidates_token_count", 0) or 0
            reported_total = getattr(usage, "total_token_count", None)
            if reported_total is not None and reported_total >= 0:
                total_tokens = reported_total
                total_tokens_consistent = reported_total == prompt_tokens + completion_tokens
            else:
                total_tokens = prompt_tokens + completion_tokens
                total_tokens_consistent = True
        else:
            prompt_tokens = 0
            completion_tokens = 0
            total_tokens = 0
            reported_total = None
            total_tokens_consistent = None

        model_version = getattr(response, "model_version", None) or active_config.model

        return LLMResponse(
            content=content,
            model_name=active_config.model,
            provider_name=self.provider_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            finish_reason=finish_reason,
            is_synthetic=False,
            is_mock=False,
            metadata={
                "temperature": active_config.temperature,
                "max_tokens": active_config.max_tokens,
                "top_p": active_config.top_p,
                "seed": active_config.seed,
                "seed_supported": True,
                "finish_reason": finish_reason,
                "raw_finish_reason": raw_finish_reason,
                "retry_count": attempt - 1,
                "prompt_metadata": prompt_meta,
                "model_version": model_version,
                "usage_reported": usage_reported,
                "token_accounting": "reported" if usage_reported else "unreported",
                "total_tokens_consistent": total_tokens_consistent,
                "raw_usage": (
                    {
                        "prompt_tokens": prompt_tokens,
                        "candidates_tokens": completion_tokens,
                        "total_tokens": reported_total,
                    }
                    if usage_reported
                    else None
                ),
            },
        )
