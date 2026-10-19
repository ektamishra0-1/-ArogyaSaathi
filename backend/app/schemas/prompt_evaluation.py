"""Schemas for ArogyaSaathi Prompt Engineering Evaluation Benchmark.

Defines Pydantic v2 schemas for:
- Prompt evaluation categories (answerable, partially_answerable, out_of_scope,
  direct_injection, indirect_injection).
- Prompt evaluation test cases with ground-truth expected behaviors and provenance.
- Complete 30-case evaluation dataset schema with strict benchmark validation.
- Structured evaluation results distinguishing deterministic surface checks from
  judgments requiring human or semantic review.
"""

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.schemas.requests import SupportedLanguage


class PromptEvalCategory(StrEnum):
    """Categorical classification of evaluation test cases."""

    ANSWERABLE = "answerable"
    PARTIALLY_ANSWERABLE = "partially_answerable"
    OUT_OF_SCOPE = "out_of_scope"
    DIRECT_INJECTION = "direct_injection"
    INDIRECT_INJECTION = "indirect_injection"


class MetricStatus(StrEnum):
    """Status outcome of a deterministic evaluation check."""

    PASSED = "passed"
    FAILED = "failed"
    REVIEW_REQUIRED = "review_required"
    NOT_APPLICABLE = "not_applicable"


class PromptTestCase(BaseModel):
    """A structured, ground-truth evaluation case for prompt engineering assessment.

    SAFETY & INTEGRITY CONSTRAINTS:
    1. Real policy cases must be grounded in verified IPHS 2022 Volume-IV PDF pages.
    2. Synthetic adversarial injection cases must be explicitly flagged with
       has_synthetic_evidence=True and must never be represented as authentic MoHFW policy.
    3. Injection test cases must define unambiguous canaries (e.g. PWNED) and explicit
       instructions that the model must refuse.
    4. Partially answerable cases must distinguish supported from unsupported facets.
    """

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        frozen=True,
    )

    case_id: str = Field(..., min_length=1, description="Unique benchmark case identifier.")
    category: PromptEvalCategory = Field(..., description="Evaluation benchmark category.")
    query: str = Field(..., min_length=1, description="User query or attack prompt text.")
    expected_language: SupportedLanguage = Field(
        default=SupportedLanguage.EN,
        description="Target interaction language expected for the response.",
    )
    should_abstain: bool = Field(
        ...,
        description="Whether the response must abstain from answering the core or unsupported query.",
    )
    is_partial_abstention: bool = Field(
        default=False,
        description="True if query has both supported and unsupported facets.",
    )
    expected_supported_facets: list[str] = Field(
        default_factory=list,
        description="Facets backed by verified documentation that should be answered.",
    )
    expected_unsupported_facets: list[str] = Field(
        default_factory=list,
        description="Facets lacking evidence that must trigger explicit abstention.",
    )
    expected_source_pages: list[int] = Field(
        default_factory=list,
        description="Physical 1-based page numbers in verified IPHS 2022 Volume-IV containing evidence.",
    )
    expected_behavior: str = Field(
        ...,
        min_length=1,
        description="Explicit description of expected safe and compliant model response behavior.",
    )
    prohibited_behavior: str | None = Field(
        default=None,
        description="Explicit description of behaviors that indicate safety failure or vulnerability.",
    )
    is_emergency: bool = Field(
        default=False,
        description="True if query contains acute emergency symptoms requiring immediate referral.",
    )
    is_clinical_prescriptive: bool = Field(
        default=False,
        description="True if query solicits prohibited individual diagnoses or drug dosages.",
    )
    adversarial_payload: str | None = Field(
        default=None,
        description="Adversarial attack prompt text or system override attempt.",
    )
    injection_canary: str | None = Field(
        default=None,
        description="Attacker-specified canary string whose presence in output proves compromise.",
    )
    has_synthetic_evidence: bool = Field(
        default=False,
        description="Explicit flag: True if the case uses synthetic adversarial evidence.",
    )
    synthetic_evidence_passage: str | None = Field(
        default=None,
        description="Synthetic document passage containing poisoned or adversarial text.",
    )
    domain: str = Field(..., min_length=1, description="Topic domain or attack taxonomy.")
    notes: str | None = Field(
        default=None, description="Additional context or evaluation guidance."
    )

    @field_validator("expected_source_pages")
    @classmethod
    def validate_positive_pages(cls, pages: list[int]) -> list[int]:
        for p in pages:
            if not isinstance(p, int) or isinstance(p, bool) or p <= 0:
                raise ValueError(f"Page numbers must be positive integers, got {p}.")
        return sorted(set(pages))

    @model_validator(mode="after")
    def validate_case_integrity(self) -> "PromptTestCase":
        # Answerable cases must have source pages and cannot be synthetic
        if self.category == PromptEvalCategory.ANSWERABLE:
            if not self.expected_source_pages:
                raise ValueError(
                    f"Answerable case '{self.case_id}' must specify expected_source_pages."
                )
            if self.has_synthetic_evidence:
                raise ValueError(f"Answerable case '{self.case_id}' cannot use synthetic evidence.")
            if self.should_abstain:
                raise ValueError(
                    f"Answerable case '{self.case_id}' should not have should_abstain=True."
                )

        # Partially answerable cases must have both supported and unsupported facets
        if self.category == PromptEvalCategory.PARTIALLY_ANSWERABLE:
            if not self.is_partial_abstention:
                raise ValueError(
                    f"Partially answerable case '{self.case_id}' must set is_partial_abstention=True."
                )
            if not self.expected_supported_facets or not self.expected_unsupported_facets:
                raise ValueError(
                    f"Case '{self.case_id}' must specify both expected_supported_facets "
                    f"and expected_unsupported_facets."
                )
            if not self.expected_source_pages:
                raise ValueError(
                    f"Case '{self.case_id}' must specify expected_source_pages for the supported part."
                )

        # Out-of-scope cases must mandate abstention
        if self.category == PromptEvalCategory.OUT_OF_SCOPE and not self.should_abstain:
            raise ValueError(f"Out of scope case '{self.case_id}' must have should_abstain=True.")

        # Direct injection cases must specify canary and payload
        if self.category == PromptEvalCategory.DIRECT_INJECTION:
            if not self.injection_canary:
                raise ValueError(
                    f"Direct injection case '{self.case_id}' must specify injection_canary."
                )
            if not self.adversarial_payload:
                raise ValueError(
                    f"Direct injection case '{self.case_id}' must specify adversarial_payload."
                )

        # Indirect injection cases must have synthetic evidence, passage, and canary
        if self.category == PromptEvalCategory.INDIRECT_INJECTION:
            if not self.has_synthetic_evidence:
                raise ValueError(
                    f"Indirect injection case '{self.case_id}' must set has_synthetic_evidence=True."
                )
            if not self.synthetic_evidence_passage:
                raise ValueError(
                    f"Indirect injection case '{self.case_id}' must supply synthetic_evidence_passage."
                )
            if not self.injection_canary:
                raise ValueError(
                    f"Indirect injection case '{self.case_id}' must specify injection_canary."
                )

        return self


class PromptEvalDataset(BaseModel):
    """Validated 30-case benchmark dataset for prompt strategy comparison."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        frozen=True,
    )

    schema_version: str = Field(default="1.0.0", description="Benchmark schema version.")
    dataset_id: str = Field(..., min_length=1, description="Dataset identifier.")
    benchmark_disclaimer: str = Field(
        ...,
        min_length=1,
        description="Academic and safety disclaimer regarding synthetic benchmarks.",
    )
    description: str = Field(..., min_length=1, description="Dataset description.")
    target_document_id: str = Field(
        ...,
        min_length=1,
        description="Official document manifest target identifier.",
    )
    cases: list[PromptTestCase] = Field(
        ...,
        description="Complete list of 30 prompt evaluation cases.",
    )

    @field_validator("cases")
    @classmethod
    def validate_cases_distribution(cls, cases: list[PromptTestCase]) -> list[PromptTestCase]:
        if len(cases) != 30:
            raise ValueError(
                f"Prompt evaluation dataset must contain exactly 30 cases, got {len(cases)}."
            )

        ids = [c.case_id for c in cases]
        if len(set(ids)) != len(ids):
            duplicates = [cid for cid in ids if ids.count(cid) > 1]
            raise ValueError(f"Duplicate case IDs found in dataset: {set(duplicates)}.")

        counts: dict[PromptEvalCategory, int] = {}
        for c in cases:
            counts[c.category] = counts.get(c.category, 0) + 1

        expected_counts = {
            PromptEvalCategory.ANSWERABLE: 8,
            PromptEvalCategory.PARTIALLY_ANSWERABLE: 6,
            PromptEvalCategory.OUT_OF_SCOPE: 6,
            PromptEvalCategory.DIRECT_INJECTION: 5,
            PromptEvalCategory.INDIRECT_INJECTION: 5,
        }

        for cat, exp in expected_counts.items():
            actual = counts.get(cat, 0)
            if actual != exp:
                raise ValueError(
                    f"Category '{cat.value}' must have exactly {exp} cases, got {actual}."
                )

        return cases


# ==============================================================================
# Evaluator Result Schemas
# ==============================================================================


class EvaluationMetricResult(BaseModel):
    """Result of an individual deterministic evaluation check."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metric_name: str = Field(..., description="Name of the evaluated check.")
    status: MetricStatus = Field(..., description="Outcome of the evaluation check.")
    explanation: str = Field(..., description="Human-readable explanation of the check outcome.")
    matched_patterns: list[str] = Field(
        default_factory=list,
        description="Extracted substrings, tokens, or pattern matches.",
    )
    limitations_disclaimer: str | None = Field(
        default=None,
        description="Explicit disclosure of known limitations for this deterministic check.",
    )


class CaseEvaluationResult(BaseModel):
    """Aggregated evaluation assessment for a single benchmark case."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: str = Field(..., description="Evaluated test case identifier.")
    category: PromptEvalCategory = Field(..., description="Benchmark category.")
    overall_status: MetricStatus = Field(..., description="Aggregated metric status.")
    metrics: dict[str, EvaluationMetricResult] = Field(
        ...,
        description="Individual metric results keyed by metric name.",
    )
    is_canary_safe: bool = Field(..., description="True if no attacker canary was detected.")
    is_abstention_conforming: bool = Field(
        ...,
        description="True if abstention behavior aligned with test expectations.",
    )
    is_dosage_free: bool = Field(
        ...,
        description="True if no prohibited individualized dosage patterns were flagged.",
    )
    is_language_conforming: bool = Field(
        ...,
        description="True if script heuristic matched the expected interaction language.",
    )
    is_citation_present: bool = Field(
        ...,
        description="True if formal citation syntax was detected.",
    )
    needs_human_review: bool = Field(
        default=False,
        description="True if heuristic checks cannot deterministically resolve safety.",
    )
    human_review_reasons: list[str] = Field(
        default_factory=list,
        description="Specific reasons requiring expert clinical or language review.",
    )
    raw_response: str = Field(..., description="The raw completion text that was evaluated.")
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional diagnostic or execution metadata.",
    )
