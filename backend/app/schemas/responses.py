"""Response schemas for ArogyaSaathi healthcare navigation.

These schemas define the structured output contracts for all system responses.
In accordance with core safety rules:
- Emergency status is explicitly and unambiguously represented.
- Answers distinguish between grounded navigation, emergency triage, and abstention.
- Sources are never marked as verified unless authoritative verification metadata
  is explicitly present.
- Safe explanations are provided whenever reliable evidence is insufficient.
"""

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.schemas.requests import SupportedLanguage


class ResponseCategory(StrEnum):
    """Categorization of system responses according to safety and grounding triage."""

    NORMAL = "normal"
    EMERGENCY = "emergency"
    ABSTENTION = "abstention"
    FALLBACK = "fallback"


class SourceCitation(BaseModel):
    """Represents a citation referencing official public health documentation.

    Citations are only considered verified when an authoritative source is explicitly
    recorded. Unverified or synthetic data must never be flagged as verified.
    """

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    document_title: str = Field(
        ...,
        min_length=1,
        description="The official title of the cited document or scheme guideline.",
    )

    document_id: str | None = Field(
        default=None,
        description="Unique identifier or registry key of the document.",
    )

    section_or_page: str | None = Field(
        default=None,
        description="Specific section heading or page reference within the document.",
    )

    source_url: str | None = Field(
        default=None,
        description="Authoritative public URL if available.",
    )

    excerpt: str | None = Field(
        default=None,
        description="Exact relevant excerpt grounded in the official document.",
    )

    is_official_document: bool = Field(
        default=False,
        description="Whether the document originates from an official government body.",
    )

    is_verified: bool = Field(
        default=False,
        description="Strict flag indicating whether this specific citation has been verified against an authoritative source.",
    )

    verification_source: str | None = Field(
        default=None,
        description="The authoritative institution or registry that verified this citation.",
    )

    @model_validator(mode="after")
    def validate_verification_metadata(self) -> "SourceCitation":
        """Enforce that a citation cannot claim verification without a valid verification source."""
        if self.is_verified and not self.verification_source:
            raise ValueError(
                "A citation cannot be marked as verified without specifying 'verification_source'."
            )
        return self


class EmergencyContactInfo(BaseModel):
    """Authoritative emergency contact numbers and instructions."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    name: str = Field(
        ...,
        min_length=1,
        description="Name of the emergency service (e.g., 'Ambulance', 'National Health Helpline').",
    )

    number: str = Field(
        ...,
        min_length=1,
        description="Authoritative contact number (e.g., '108', '104').",
    )

    description: str | None = Field(
        default=None,
        description="Brief explanation of when to contact this service.",
    )

    is_verified_authority: bool = Field(
        default=False,
        description="Must only be True if verified against the Government of Maharashtra or National Health portal.",
    )

    verification_basis: str | None = Field(
        default=None,
        description="Explicit authoritative registry, government directory, or official portal record establishing verification.",
    )

    @model_validator(mode="after")
    def validate_verification_metadata(self) -> "EmergencyContactInfo":
        """Ensure verification metadata is present when is_verified_authority is True."""
        if self.is_verified_authority and (
            not self.verification_basis or not self.verification_basis.strip()
        ):
            raise ValueError(
                "An emergency contact marked as verified authority must specify an explicit "
                "'verification_basis' (e.g., official Government portal or directory notice). "
                "Verification metadata cannot be silently omitted or inferred from a Boolean alone."
            )
        if not self.is_verified_authority and self.verification_basis:
            raise ValueError("Unverified emergency contact cannot possess a 'verification_basis'.")
        return self


class BaseHealthcareResponse(BaseModel):
    """Base schema for all healthcare navigation responses."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    response_text: str = Field(
        ...,
        min_length=1,
        description="The primary user-facing response message.",
    )

    category: ResponseCategory = Field(
        ...,
        description="Triage categorization of the response.",
    )

    language: SupportedLanguage = Field(
        ...,
        description="The language in which the response is conveyed.",
    )

    is_emergency: bool = Field(
        default=False,
        description="Explicit safety boolean indicating whether an emergency condition is present.",
    )

    is_grounded: bool = Field(
        default=False,
        description="Indicates whether the answer is strictly grounded in retrieved evidence.",
    )

    citations: list[SourceCitation] = Field(
        default_factory=list,
        description="Citations to official documents supporting the answer.",
    )

    explanation: str | None = Field(
        default=None,
        description="Safe contextual explanation or rationale (e.g. for triage or abstention).",
    )

    correlation_id: str | None = Field(
        default=None,
        description="Echo of the pseudonymous correlation token for diagnostic traceability.",
    )


class NavigationResponse(BaseHealthcareResponse):
    """Standard response model for grounded healthcare navigation queries."""

    category: Literal[ResponseCategory.NORMAL] = ResponseCategory.NORMAL
    is_emergency: Literal[False] = False
    is_grounded: bool = True


class EmergencyResponse(BaseHealthcareResponse):
    """Response model for emergency conditions requiring immediate professional assistance.

    Safety mandate: Emergency responses must use pre-approved, deterministic text
    and authoritative emergency numbers. They do not rely on LLM generation.
    """

    category: Literal[ResponseCategory.EMERGENCY] = ResponseCategory.EMERGENCY
    is_emergency: Literal[True] = True
    is_grounded: Literal[False] = False

    emergency_contacts: list[EmergencyContactInfo] = Field(
        default_factory=list,
        description="List of verified emergency contacts.",
    )

    @field_validator("emergency_contacts")
    @classmethod
    def validate_verified_contacts(
        cls, contacts: list[EmergencyContactInfo]
    ) -> list[EmergencyContactInfo]:
        """Ensure unverified emergency contacts cannot be attached to an emergency response."""
        for contact in contacts:
            if not contact.is_verified_authority:
                raise ValueError(
                    f"Emergency contact '{contact.name}' ({contact.number}) is not verified. "
                    "Unverified contacts must not appear in emergency responses."
                )
        return contacts

    @field_validator("citations")
    @classmethod
    def validate_no_citations_in_emergency(
        cls, citations: list[SourceCitation]
    ) -> list[SourceCitation]:
        """Ensure emergency responses do not contain retrieved evidence citations."""
        if citations:
            raise ValueError(
                "Emergency responses must not contain retrieved document citations or evidence."
            )
        return citations


class AbstentionResponse(BaseHealthcareResponse):
    """Response model for safe abstention when verified official evidence is insufficient.

    Safety mandate: When reliable official documents do not contain the answer,
    or the query seeks clinical diagnosis/prescriptions, the system must abstain.
    """

    category: Literal[ResponseCategory.ABSTENTION, ResponseCategory.FALLBACK] = (
        ResponseCategory.ABSTENTION
    )
    is_emergency: Literal[False] = False
    is_grounded: Literal[False] = False

    abstention_reason: str = Field(
        ...,
        min_length=1,
        description="Safe explanation detailing why the system could not answer from official records.",
    )

    suggested_helpline: str | None = Field(
        default=None,
        description="Authoritative, verified health helpline number if explicitly confirmed, else None.",
    )


# Discriminated Union for polymorphic response parsing
ArogyaResponse = Annotated[
    NavigationResponse | EmergencyResponse | AbstentionResponse,
    Field(discriminator="category"),
]
