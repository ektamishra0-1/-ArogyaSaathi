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


class GeographicScope(StrEnum):
    """Geographic applicability for health policies and guidelines."""

    NATIONAL = "NATIONAL"
    MAHARASHTRA = "MAHARASHTRA"


class HealthcareDomain(StrEnum):
    """Healthcare knowledge domain covered by the document."""

    FACILITY_STANDARDS = "FACILITY_STANDARDS"
    MATERNAL_AND_NEWBORN_HEALTH = "MATERNAL_AND_NEWBORN_HEALTH"
    CHILD_HEALTH = "CHILD_HEALTH"
    COMMUNICABLE_DISEASES = "COMMUNICABLE_DISEASES"
    NON_COMMUNICABLE_DISEASES = "NON_COMMUNICABLE_DISEASES"
    GOVERNMENT_SCHEMES = "GOVERNMENT_SCHEMES"
    HEALTHCARE_ACCESS_AND_PATIENT_NAVIGATION = "HEALTHCARE_ACCESS_AND_PATIENT_NAVIGATION"
    PUBLIC_HEALTH_GUIDANCE = "PUBLIC_HEALTH_GUIDANCE"


class ReviewStatus(StrEnum):
    """Editorial and extraction review status of the document."""

    CANDIDATE = "CANDIDATE"
    UNDER_REVIEW = "UNDER_REVIEW"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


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
    geographic_scope: GeographicScope = Field(
        default=GeographicScope.NATIONAL,
        description="Geographic applicability of the guideline (NATIONAL or state-specific, e.g., MAHARASHTRA).",
    )
    healthcare_domain: HealthcareDomain = Field(
        default=HealthcareDomain.FACILITY_STANDARDS,
        description="Primary healthcare domain covered by the document.",
    )
    publication_date: str | None = Field(
        default=None,
        description="Official publication date string (e.g. '2022-05' or ISO date).",
    )
    document_version: str | None = Field(
        default=None,
        description="Official publication edition, revision, or version string.",
    )
    last_verified_date: str | None = Field(
        default=None,
        description="ISO date string when document provenance and source URL were last verified.",
    )
    review_status: ReviewStatus = Field(
        default=ReviewStatus.APPROVED,
        description="Review status of the document (CANDIDATE, UNDER_REVIEW, APPROVED, REJECTED).",
    )
    notes: str | None = Field(
        default=None,
        description="Provenance and governance notes regarding this source.",
    )

    @property
    def is_official_document(self) -> bool:
        """Indicate whether the document is an official government publication rather than synthetic demo data."""
        return not self.is_synthetic_demo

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


class ExtractedPDFPage(BaseModel):
    """Extracted text and provenance metadata for a single PDF page."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=False,
        frozen=True,
    )

    document_id: str = Field(
        ...,
        min_length=1,
        description="Stable identifier of the parent source document.",
    )
    document_title: str = Field(
        ...,
        min_length=1,
        description="Official title of the parent source document.",
    )
    page_number: int = Field(
        ...,
        ge=1,
        description="One-based physical page number within the source PDF document.",
    )
    text: str = Field(
        default="",
        description="Extracted plain text content. Empty string indicates a valid page with no extractable text.",
    )
    source_url: str = Field(
        ...,
        min_length=1,
        description="Authoritative source URL of the parent document.",
    )
    is_official_document: bool = Field(
        ...,
        description="Whether this page belongs to an official government document rather than synthetic demo data.",
    )
    is_verified: bool = Field(
        ...,
        description="Whether the parent document has been independently verified against official records.",
    )
    is_indexed: bool = Field(
        default=False,
        description="Whether the document has been indexed in the retrieval store.",
    )
    has_text: bool = Field(
        default=False,
        description="Explicit flag indicating whether the page contains non-whitespace extractable text.",
    )
    character_count: int = Field(
        default=0,
        ge=0,
        description="Total character count of the extracted text.",
    )

    @model_validator(mode="after")
    def validate_page_provenance(self) -> "ExtractedPDFPage":
        """Enforce strict safety rules on extracted page provenance."""
        # Non-official or synthetic pages must never be represented as verified
        if not self.is_official_document and self.is_verified:
            raise ValueError(
                "A non-official or synthetic document page cannot be marked as verified."
            )
        # An unverified page cannot be marked as indexed
        if self.is_indexed and not self.is_verified:
            raise ValueError("An unverified document page cannot be marked as indexed.")
        # Ensure has_text and character_count accurately reflect text
        expected_has_text = bool(self.text and self.text.strip())
        if self.has_text != expected_has_text:
            object.__setattr__(self, "has_text", expected_has_text)
        if self.character_count != len(self.text):
            object.__setattr__(self, "character_count", len(self.text))
        return self

    @classmethod
    def from_document_page(
        cls,
        doc: DocumentMetadata,
        page_number: int,
        text: str,
    ) -> "ExtractedPDFPage":
        """Construct an ExtractedPDFPage from parent DocumentMetadata while preserving provenance."""
        cleaned_text = text if text is not None else ""
        return cls(
            document_id=doc.document_id,
            document_title=doc.title,
            page_number=page_number,
            text=cleaned_text,
            source_url=doc.authoritative_source_url,
            is_official_document=doc.is_official_document,
            is_verified=doc.is_verified,
            is_indexed=doc.is_indexed,
            has_text=bool(cleaned_text and cleaned_text.strip()),
            character_count=len(cleaned_text),
        )


class DocumentChunk(BaseModel):
    """Searchable text chunk derived from an ExtractedPDFPage with complete source provenance."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=False,
        frozen=True,
    )

    chunk_id: str = Field(
        ...,
        min_length=1,
        max_length=256,
        description="Deterministic, collision-resistant identifier for the chunk.",
    )
    document_id: str = Field(
        ...,
        min_length=1,
        description="Stable identifier of the parent source document.",
    )
    document_title: str = Field(
        ...,
        min_length=1,
        description="Official title of the parent source document.",
    )
    page_number: int = Field(
        ...,
        ge=1,
        description="One-based physical page number within the source PDF document.",
    )
    source_url: str = Field(
        ...,
        min_length=1,
        description="Authoritative source URL of the parent document.",
    )
    is_official_document: bool = Field(
        ...,
        description="Whether this chunk belongs to an official government document rather than synthetic demo data.",
    )
    is_verified: bool = Field(
        ...,
        description="Whether the parent document has been independently verified against official records.",
    )
    is_indexed: bool = Field(
        default=False,
        description="Whether the chunk belongs to an indexed document in the retrieval store.",
    )
    text: str = Field(
        ...,
        min_length=1,
        description="Text content of the chunk.",
    )
    character_count: int = Field(
        default=0,
        ge=0,
        description="Total character count of the chunk text.",
    )
    chunk_index: int = Field(
        default=0,
        ge=0,
        description="Zero-based sequence index of this chunk within the originating page.",
    )

    @model_validator(mode="after")
    def validate_chunk_provenance(self) -> "DocumentChunk":
        """Enforce strict safety and provenance invariants on document chunks."""
        # Non-official or synthetic chunks must never be represented as verified
        if not self.is_official_document and self.is_verified:
            raise ValueError(
                "A non-official or synthetic document chunk cannot be marked as verified."
            )
        # An unverified chunk cannot be marked as indexed
        if self.is_indexed and not self.is_verified:
            raise ValueError("An unverified document chunk cannot be marked as indexed.")
        if self.character_count != len(self.text):
            object.__setattr__(self, "character_count", len(self.text))
        return self

    @classmethod
    def from_page(
        cls,
        page: ExtractedPDFPage,
        chunk_id: str,
        text: str,
        chunk_index: int = 0,
    ) -> "DocumentChunk":
        """Construct a DocumentChunk directly from an ExtractedPDFPage, preserving exact provenance."""
        return cls(
            chunk_id=chunk_id,
            document_id=page.document_id,
            document_title=page.document_title,
            page_number=page.page_number,
            source_url=page.source_url,
            is_official_document=page.is_official_document,
            is_verified=page.is_verified,
            is_indexed=page.is_indexed,
            text=text,
            character_count=len(text),
            chunk_index=chunk_index,
        )
