"""Request schemas for ArogyaSaathi healthcare navigation.

These schemas define the input contracts for user interactions. In accordance with
the privacy and safety specifications:
- No personal identifying information (PII) such as name, phone number, address,
  or Aadhaar number is requested or accepted.
- No conversational history is accepted or persisted in this contract.
- Input strings are strictly validated and bounded to prevent resource exhaustion.
"""

import re
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator


class SupportedLanguage(StrEnum):
    """Supported languages for ArogyaSaathi navigation."""

    EN = "en"
    HI = "hi"
    MR = "mr"

    @classmethod
    def _missing_(cls, value: object) -> "SupportedLanguage | None":
        """Handle case-insensitive and common alias language representations."""
        if isinstance(value, str):
            normalized = value.strip().lower()
            mapping = {
                "en": cls.EN,
                "english": cls.EN,
                "hi": cls.HI,
                "hindi": cls.HI,
                "mr": cls.MR,
                "marathi": cls.MR,
            }
            if normalized in mapping:
                return mapping[normalized]
        return None


# Correlation ID regex: allows safe alphanumeric characters, dashes, and underscores (max 64 chars)
_CORRELATION_ID_REGEX = re.compile(r"^[a-zA-Z0-9_\-]{1,64}$")


class HealthcareQueryRequest(BaseModel):
    """Request model for submitting a public healthcare navigation query.

    Attributes:
        message: The user's query regarding healthcare schemes, facilities,
                 or entitlement navigation. Must be non-empty and non-whitespace.
        language: The target interaction language (English 'en', Hindi 'hi', Marathi 'mr').
        correlation_id: An optional pseudonymous tracking token for diagnostics,
                        containing no personal identity.
    """

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    message: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The navigation question or inquiry from the user.",
        examples=["What documents are required for Mahatma Jyotirao Phule Jan Arogya Yojana?"],
    )

    language: SupportedLanguage = Field(
        ...,
        description="Language code for the interaction: 'en' (English), 'hi' (Hindi), or 'mr' (Marathi).",
        examples=["en", "hi", "mr"],
    )

    correlation_id: str | None = Field(
        default=None,
        max_length=64,
        description="Optional pseudonymous identifier for request tracing and debugging.",
        examples=["req-2026-abc-001"],
    )

    @field_validator("message", mode="before")
    @classmethod
    def validate_message_not_empty_or_whitespace(cls, v: object) -> str:
        """Reject empty strings or strings consisting solely of whitespace."""
        if not isinstance(v, str):
            raise ValueError("Message must be a string.")
        stripped = v.strip()
        if not stripped:
            raise ValueError("Message cannot be empty or contain only whitespace.")
        return stripped

    @field_validator("correlation_id")
    @classmethod
    def validate_correlation_id_format(cls, v: str | None) -> str | None:
        """Ensure correlation IDs do not contain arbitrary data or personal identifiers."""
        if v is None:
            return None
        stripped = v.strip()
        if not _CORRELATION_ID_REGEX.match(stripped):
            raise ValueError(
                "Correlation ID must be an alphanumeric string (with hyphens/underscores) up to 64 characters."
            )
        return stripped
