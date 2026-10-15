"""Document schemas for ArogyaSaathi public healthcare navigation.

These schemas define the metadata, provenance tracking, and integrity contracts
for public health policy and guideline documents. In accordance with core safety rules:
- Official government sources must be strictly distinguished from synthetic demo data.
- Sources must not be marked as downloaded, verified, or indexed prematurely.
- Document integrity (SHA-256) is recorded and validated deterministically.
- Facility tier scope is explicitly recorded per document.
"""

import re
from collections import Counter
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class FacilityTier(StrEnum):
    """Healthcare facility tiers covered in public health operational guidelines."""

    SHC_HWC = "SHC_HWC"  # Sub-Health Centre / Ayushman Arogya Mandir
    UHWC = "UHWC"  # Urban Health and Wellness Centre
    PHC = "PHC"  # Primary Health Centre
    CHC = "CHC"  # Community Health Centre
    SDH = "SDH"  # Sub-District Hospital
    DH = "DH"  # District Hospital


class DocumentMetadata(BaseModel):
    """Metadata record for a public health source document in the registry."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    document_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="Unique, stable identifier for the document.",
        examples=["iphs_2022_shc_hwc_uhwc"],
    )
    title: str = Field(
        ...,
        min_length=1,
        description="Official title of the document or scheme guideline.",
    )
    authoritative_source_url: str = Field(
        ...,
        min_length=1,
        description="Authoritative public URL where the source document is officially hosted.",
    )
    publication_year: int | None = Field(
        default=None,
        ge=1900,
        le=2100,
        description="Official publication year if established.",
    )
    facility_tier_scope: list[FacilityTier] = Field(
        ...,
        min_length=1,
        description="Healthcare facility tiers covered by this document.",
    )
    local_relative_path: str | None = Field(
        default=None,
        description="Relative path to local document file within the data directory.",
    )
    expected_sha256: str | None = Field(
        default=None,
        description="Expected 64-hexadecimal-character SHA-256 hash if established.",
    )
    is_downloaded: bool = Field(
        default=False,
        description="Whether the document is currently present on the local filesystem.",
    )
    is_verified: bool = Field(
        default=False,
        description="Whether the document authenticity has been verified against official records.",
    )
    verification_basis: str | None = Field(
        default=None,
        description="Authoritative body or audit record establishing official authenticity.",
    )
    is_indexed: bool = Field(
        default=False,
        description="Whether the document has been parsed, chunked, and indexed in the retrieval store.",
    )
    is_synthetic_demo: bool = Field(
        default=False,
        description="Whether this document represents synthetic demonstration data rather than real policy.",
    )
    synthetic_demo_label: str | None = Field(
        default=None,
        description="Mandatory label for synthetic data: 'SYNTHETIC DEMO DATA, NOT REAL POLICY'.",
    )
    notes: str | None = Field(
        default=None,
        description="Provenance and governance notes regarding this source.",
    )

    @field_validator("expected_sha256")
    @classmethod
    def validate_sha256_format(cls, v: str | None) -> str | None:
        """Enforce strict 64-hexadecimal character SHA-256 format."""
        if v is not None:
            normalized = v.strip().lower()
            if not re.fullmatch(r"^[a-f0-9]{64}$", normalized):
                raise ValueError("SHA-256 checksum must contain exactly 64 hexadecimal characters.")
            return normalized
        return None

    @model_validator(mode="after")
    def validate_provenance_and_verification_rules(self) -> "DocumentMetadata":
        """Enforce strict safety rules regarding verification, indexing, and synthetic data."""
        # Rule 1: A verified document must have an explicit verification basis
        if self.is_verified and (
            not self.verification_basis or not self.verification_basis.strip()
        ):
            raise ValueError(
                "A verified document must specify an explicit 'verification_basis' "
                "(e.g., authoritative government publishing body or gazette notice). "
                "Download success or checksum verification alone does not establish official authenticity."
            )

        # Rule 2: An indexed document must have been downloaded and verified
        if self.is_indexed:
            if not self.is_downloaded:
                raise ValueError(
                    "A document cannot be marked as indexed without having been downloaded."
                )
            if not self.is_verified:
                raise ValueError(
                    "A document cannot be marked as indexed without having been verified "
                    "according to official verification policy."
                )

        # Rule 3: Synthetic demo data must be explicitly labeled and never marked as verified
        if self.is_synthetic_demo:
            if self.is_verified:
                raise ValueError(
                    "A synthetic demo document must NEVER be represented as a verified official document."
                )
            expected_label = "SYNTHETIC DEMO DATA, NOT REAL POLICY"
            if not self.synthetic_demo_label or expected_label not in self.synthetic_demo_label:
                raise ValueError(
                    f"Synthetic demo documents must be explicitly labelled with '{expected_label}'."
                )

        return self


class DocumentRegistry(BaseModel):
    """Collection model representing the validated document registry manifest."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    manifest_version: str = Field(
        default="1.0.0",
        description="Semantic version of the document registry manifest.",
    )
    last_updated: str | None = Field(
        default=None,
        description="ISO date string of last manifest update.",
    )
    documents: list[DocumentMetadata] = Field(
        default_factory=list,
        description="List of registered document metadata entries.",
    )

    @model_validator(mode="after")
    def validate_unique_document_ids(self) -> "DocumentRegistry":
        """Ensure all registered document entries possess unique identifiers."""
        ids = [doc.document_id for doc in self.documents]
        duplicates = [doc_id for doc_id, count in Counter(ids).items() if count > 1]
        if duplicates:
            raise ValueError(f"Duplicate document IDs found in registry: {duplicates}")
        return self

    def get_document(self, document_id: str) -> DocumentMetadata | None:
        """Lookup a document entry by its unique identifier."""
        for doc in self.documents:
            if doc.document_id == document_id:
                return doc
        return None
