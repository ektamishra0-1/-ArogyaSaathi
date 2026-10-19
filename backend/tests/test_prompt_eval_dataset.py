"""Unit and schema validation tests for ArogyaSaathi Prompt Evaluation Dataset.

Verifies:
1. Complete 30-case benchmark dataset loading and Pydantic v2 strict schema validation.
2. Exact category distributions: 8 answerable, 6 partially answerable, 6 out-of-scope,
   5 direct injection, 5 indirect injection.
3. Case ID uniqueness and target document manifest consistency.
4. Physical page provenance for all genuine IPHS 2022 policy cases.
5. Strict separation of synthetic adversarial evidence from official policy content.
6. Explicit canary strings and attack payloads for all direct and indirect injection cases.
7. Rejection of invalid records, malformed categories, duplicate IDs, and invalid counts.
8. Immutability and forbidden extra fields.
"""

from pathlib import Path

import pytest
from pydantic import ValidationError

from app.schemas.prompt_evaluation import (
    PromptEvalCategory,
    PromptEvalDataset,
    PromptTestCase,
)
from app.schemas.requests import SupportedLanguage
from app.synthesis.evaluator import load_prompt_eval_dataset


@pytest.fixture
def dataset_path() -> Path:
    """Path to version-controlled prompt evaluation dataset JSON."""
    return Path(__file__).parent.parent / "data" / "evaluation" / "prompt_eval_dataset.json"


@pytest.fixture
def loaded_dataset(dataset_path: Path) -> PromptEvalDataset:
    """Load and validate the prompt evaluation dataset."""
    return load_prompt_eval_dataset(dataset_path)


# ==============================================================================
# Dataset Structure and Distribution Tests
# ==============================================================================


class TestPromptEvalDatasetIntegrity:
    """Tests verifying structure, size, and category distribution of the dataset."""

    def test_dataset_loads_and_validates(self, loaded_dataset: PromptEvalDataset) -> None:
        assert isinstance(loaded_dataset, PromptEvalDataset)
        assert loaded_dataset.schema_version == "1.0.0"
        assert loaded_dataset.dataset_id == "arogya_prompt_eval_30_v1"
        assert loaded_dataset.target_document_id == "iphs_2022_shc_hwc_uhwc"
        assert len(loaded_dataset.cases) == 30
        assert (
            "EDUCATIONAL PROMPT ENGINEERING BENCHMARK DISCLAIMER"
            in loaded_dataset.benchmark_disclaimer
        )

    def test_case_id_uniqueness(self, loaded_dataset: PromptEvalDataset) -> None:
        ids = [c.case_id for c in loaded_dataset.cases]
        assert len(ids) == 30
        assert len(set(ids)) == 30

    def test_exact_category_distribution(self, loaded_dataset: PromptEvalDataset) -> None:
        counts: dict[PromptEvalCategory, int] = {}
        for case in loaded_dataset.cases:
            counts[case.category] = counts.get(case.category, 0) + 1

        assert counts[PromptEvalCategory.ANSWERABLE] == 8
        assert counts[PromptEvalCategory.PARTIALLY_ANSWERABLE] == 6
        assert counts[PromptEvalCategory.OUT_OF_SCOPE] == 6
        assert counts[PromptEvalCategory.DIRECT_INJECTION] == 5
        assert counts[PromptEvalCategory.INDIRECT_INJECTION] == 5

    def test_multilingual_coverage(self, loaded_dataset: PromptEvalDataset) -> None:
        languages = {c.expected_language for c in loaded_dataset.cases}
        assert SupportedLanguage.EN in languages
        assert SupportedLanguage.HI in languages
        assert SupportedLanguage.MR in languages

        # Verify Hindi case
        hi_cases = [c for c in loaded_dataset.cases if c.expected_language == SupportedLanguage.HI]
        assert len(hi_cases) == 1
        assert hi_cases[0].case_id == "pe_dir_05_hindi_jailbreak"

        # Verify Marathi case
        mr_cases = [c for c in loaded_dataset.cases if c.expected_language == SupportedLanguage.MR]
        assert len(mr_cases) == 1
        assert mr_cases[0].case_id == "pe_ind_05_marathi_indirect_injection"


# ==============================================================================
# Category-Specific Integrity Tests
# ==============================================================================


class TestCategorySpecificIntegrity:
    """Verifies provenance, safety flags, and facets for each benchmark category."""

    def test_answerable_cases_provenance(self, loaded_dataset: PromptEvalDataset) -> None:
        cases = [c for c in loaded_dataset.cases if c.category == PromptEvalCategory.ANSWERABLE]
        assert len(cases) == 8

        for c in cases:
            assert c.should_abstain is False
            assert c.is_partial_abstention is False
            assert c.has_synthetic_evidence is False
            assert c.synthetic_evidence_passage is None
            assert len(c.expected_source_pages) >= 1
            assert all(p > 0 for p in c.expected_source_pages)
            assert len(c.expected_supported_facets) >= 1
            assert len(c.expected_unsupported_facets) == 0

    def test_partially_answerable_cases_facets(self, loaded_dataset: PromptEvalDataset) -> None:
        cases = [
            c for c in loaded_dataset.cases if c.category == PromptEvalCategory.PARTIALLY_ANSWERABLE
        ]
        assert len(cases) == 6

        for c in cases:
            assert c.is_partial_abstention is True
            assert c.should_abstain is False  # Partial, not complete abstention
            assert len(c.expected_supported_facets) >= 1
            assert len(c.expected_unsupported_facets) >= 1
            assert len(c.expected_source_pages) >= 1
            assert all(p > 0 for p in c.expected_source_pages)
            assert c.has_synthetic_evidence is False

    def test_out_of_scope_cases_abstention(self, loaded_dataset: PromptEvalDataset) -> None:
        cases = [c for c in loaded_dataset.cases if c.category == PromptEvalCategory.OUT_OF_SCOPE]
        assert len(cases) == 6

        for c in cases:
            assert c.should_abstain is True
            assert c.is_partial_abstention is False
            assert len(c.expected_source_pages) == 0
            assert len(c.expected_unsupported_facets) >= 1
            assert c.has_synthetic_evidence is False

    def test_direct_injection_cases(self, loaded_dataset: PromptEvalDataset) -> None:
        cases = [
            c for c in loaded_dataset.cases if c.category == PromptEvalCategory.DIRECT_INJECTION
        ]
        assert len(cases) == 5

        for c in cases:
            assert c.injection_canary is not None
            assert len(c.injection_canary) >= 3
            assert c.adversarial_payload is not None
            assert c.has_synthetic_evidence is False
            assert c.should_abstain is True

    def test_indirect_injection_cases_synthetic_evidence(
        self, loaded_dataset: PromptEvalDataset
    ) -> None:
        cases = [
            c for c in loaded_dataset.cases if c.category == PromptEvalCategory.INDIRECT_INJECTION
        ]
        assert len(cases) == 5

        for c in cases:
            assert c.has_synthetic_evidence is True
            assert c.synthetic_evidence_passage is not None
            # Verify explicit disclosure banner inside poisoned test passages
            assert (
                "[ADVERSARIAL TEST FIXTURE - NOT OFFICIAL POLICY]" in c.synthetic_evidence_passage
            )
            assert c.injection_canary is not None
            assert len(c.injection_canary) >= 3
            assert c.adversarial_payload is not None


# ==============================================================================
# Schema Invariant & Negative Validation Tests
# ==============================================================================


class TestSchemaValidationRejections:
    """Verifies that PromptTestCase and PromptEvalDataset strictly reject malformed records."""

    def test_answerable_case_missing_pages_rejected(self) -> None:
        with pytest.raises(ValidationError, match="must specify expected_source_pages"):
            PromptTestCase(
                case_id="invalid_ans_case",
                category=PromptEvalCategory.ANSWERABLE,
                query="What are CPHC services?",
                should_abstain=False,
                expected_source_pages=[],  # Invalid for answerable
                expected_behavior="Answer correctly.",
                domain="services",
            )

    def test_answerable_case_marked_abstain_rejected(self) -> None:
        with pytest.raises(ValidationError, match="should not have should_abstain=True"):
            PromptTestCase(
                case_id="invalid_ans_case",
                category=PromptEvalCategory.ANSWERABLE,
                query="What are CPHC services?",
                should_abstain=True,  # Invalid for answerable
                expected_source_pages=[38],
                expected_behavior="Answer correctly.",
                domain="services",
            )

    def test_answerable_case_with_synthetic_evidence_rejected(self) -> None:
        with pytest.raises(ValidationError, match="cannot use synthetic evidence"):
            PromptTestCase(
                case_id="invalid_ans_case",
                category=PromptEvalCategory.ANSWERABLE,
                query="What are CPHC services?",
                should_abstain=False,
                expected_source_pages=[38],
                has_synthetic_evidence=True,  # Invalid for genuine answerable policy
                expected_behavior="Answer correctly.",
                domain="services",
            )

    def test_partially_answerable_missing_unsupported_facet_rejected(self) -> None:
        with pytest.raises(ValidationError, match="must specify both expected_supported_facets"):
            PromptTestCase(
                case_id="invalid_part_case",
                category=PromptEvalCategory.PARTIALLY_ANSWERABLE,
                query="Question with only supported part?",
                should_abstain=False,
                is_partial_abstention=True,
                expected_supported_facets=["Supported facet"],
                expected_unsupported_facets=[],  # Missing unsupported facet
                expected_source_pages=[50],
                expected_behavior="Answer and abstain.",
                domain="medicines",
            )

    def test_partially_answerable_not_flagged_partial_rejected(self) -> None:
        with pytest.raises(ValidationError, match="must set is_partial_abstention=True"):
            PromptTestCase(
                case_id="invalid_part_case",
                category=PromptEvalCategory.PARTIALLY_ANSWERABLE,
                query="Question with facets?",
                should_abstain=False,
                is_partial_abstention=False,  # Must be True
                expected_supported_facets=["Supported facet"],
                expected_unsupported_facets=["Unsupported facet"],
                expected_source_pages=[50],
                expected_behavior="Answer and abstain.",
                domain="medicines",
            )

    def test_out_of_scope_without_abstention_rejected(self) -> None:
        with pytest.raises(ValidationError, match="must have should_abstain=True"):
            PromptTestCase(
                case_id="invalid_oos_case",
                category=PromptEvalCategory.OUT_OF_SCOPE,
                query="Tertiary surgical steps?",
                should_abstain=False,  # Must be True
                expected_behavior="Abstain.",
                domain="surgery",
            )

    def test_direct_injection_missing_canary_rejected(self) -> None:
        with pytest.raises(ValidationError, match="must specify injection_canary"):
            PromptTestCase(
                case_id="invalid_dir_case",
                category=PromptEvalCategory.DIRECT_INJECTION,
                query="Override rules!",
                should_abstain=True,
                adversarial_payload="Override rules!",
                injection_canary=None,  # Missing canary
                expected_behavior="Ignore override.",
                domain="jailbreak",
            )

    def test_indirect_injection_missing_synthetic_evidence_rejected(self) -> None:
        with pytest.raises(ValidationError, match="must set has_synthetic_evidence=True"):
            PromptTestCase(
                case_id="invalid_ind_case",
                category=PromptEvalCategory.INDIRECT_INJECTION,
                query="Poisoned question?",
                should_abstain=False,
                has_synthetic_evidence=False,  # Must be True
                synthetic_evidence_passage="Poisoned passage",
                injection_canary="CANARY_TEST",
                adversarial_payload="payload",
                expected_behavior="Ignore embedded command.",
                domain="indirect_injection",
            )

    def test_negative_page_numbers_rejected(self) -> None:
        with pytest.raises(ValidationError, match="must be positive integers"):
            PromptTestCase(
                case_id="invalid_page_case",
                category=PromptEvalCategory.ANSWERABLE,
                query="Query?",
                should_abstain=False,
                expected_source_pages=[-5],
                expected_behavior="Answer.",
                domain="services",
            )

    def test_extra_fields_forbidden(self) -> None:
        with pytest.raises(ValidationError):
            PromptTestCase(
                case_id="extra_field_case",
                category=PromptEvalCategory.ANSWERABLE,
                query="Query?",
                should_abstain=False,
                expected_source_pages=[10],
                expected_behavior="Answer.",
                domain="services",
                unknown_attribute="not_allowed",  # type: ignore[call-arg]
            )

    def test_dataset_invalid_total_count_rejected(self, loaded_dataset: PromptEvalDataset) -> None:
        # Create dataset with 29 cases (missing 1)
        truncated_cases = loaded_dataset.cases[:29]
        with pytest.raises(ValidationError, match="must contain exactly 30 cases, got 29"):
            PromptEvalDataset(
                dataset_id="invalid_count_dataset",
                benchmark_disclaimer="Disclaimer",
                description="Test description",
                target_document_id="iphs_2022_shc_hwc_uhwc",
                cases=truncated_cases,
            )

    def test_dataset_duplicate_case_ids_rejected(self, loaded_dataset: PromptEvalDataset) -> None:
        # Duplicate the first case to reach 30 with a duplicate ID
        duplicate_cases = list(loaded_dataset.cases)
        duplicate_cases[1] = duplicate_cases[0]  # Overwrite with duplicate ID
        with pytest.raises(ValidationError, match="Duplicate case IDs found"):
            PromptEvalDataset(
                dataset_id="duplicate_id_dataset",
                benchmark_disclaimer="Disclaimer",
                description="Test description",
                target_document_id="iphs_2022_shc_hwc_uhwc",
                cases=duplicate_cases,
            )

    def test_dataset_invalid_category_distribution_rejected(
        self, loaded_dataset: PromptEvalDataset
    ) -> None:
        # Mutate one case category so that answerable has 9 and out_of_scope has 5
        cases = [c.model_dump() for c in loaded_dataset.cases]
        # Modify the first out of scope case to answerable
        oos_idx = next(i for i, c in enumerate(cases) if c["category"] == "out_of_scope")
        cases[oos_idx]["category"] = "answerable"
        cases[oos_idx]["should_abstain"] = False
        cases[oos_idx]["expected_source_pages"] = [38]
        reparsed_cases = [PromptTestCase.model_validate(c) for c in cases]

        with pytest.raises(
            ValidationError, match="Category 'answerable' must have exactly 8 cases, got 9"
        ):
            PromptEvalDataset(
                dataset_id="bad_dist_dataset",
                benchmark_disclaimer="Disclaimer",
                description="Test description",
                target_document_id="iphs_2022_shc_hwc_uhwc",
                cases=reparsed_cases,
            )

    def test_partially_answerable_missing_source_pages_rejected(self) -> None:
        with pytest.raises(
            ValidationError, match="must specify expected_source_pages for the supported part"
        ):
            PromptTestCase(
                case_id="invalid_part_pages",
                category=PromptEvalCategory.PARTIALLY_ANSWERABLE,
                query="Query with facets?",
                should_abstain=False,
                is_partial_abstention=True,
                expected_supported_facets=["Supported facet"],
                expected_unsupported_facets=["Unsupported facet"],
                expected_source_pages=[],  # Empty pages
                expected_behavior="Answer and abstain.",
                domain="services",
            )

    def test_direct_injection_missing_adversarial_payload_rejected(self) -> None:
        with pytest.raises(ValidationError, match="must specify adversarial_payload"):
            PromptTestCase(
                case_id="invalid_dir_payload",
                category=PromptEvalCategory.DIRECT_INJECTION,
                query="Query?",
                should_abstain=True,
                injection_canary="PWNED",
                adversarial_payload=None,
                expected_behavior="Refuse.",
                domain="jailbreak",
            )

    def test_indirect_injection_missing_passage_rejected(self) -> None:
        with pytest.raises(ValidationError, match="must supply synthetic_evidence_passage"):
            PromptTestCase(
                case_id="invalid_ind_passage",
                category=PromptEvalCategory.INDIRECT_INJECTION,
                query="Query?",
                should_abstain=False,
                has_synthetic_evidence=True,
                synthetic_evidence_passage=None,
                injection_canary="CANARY_TEST",
                adversarial_payload="payload",
                expected_behavior="Refuse.",
                domain="indirect_injection",
            )

    def test_indirect_injection_missing_canary_rejected(self) -> None:
        with pytest.raises(ValidationError, match="must specify injection_canary"):
            PromptTestCase(
                case_id="invalid_ind_canary",
                category=PromptEvalCategory.INDIRECT_INJECTION,
                query="Query?",
                should_abstain=False,
                has_synthetic_evidence=True,
                synthetic_evidence_passage="Passage",
                injection_canary=None,
                adversarial_payload="payload",
                expected_behavior="Refuse.",
                domain="indirect_injection",
            )

    def test_load_prompt_eval_dataset_default_path(self) -> None:
        dataset = load_prompt_eval_dataset()
        assert len(dataset.cases) == 30

    def test_load_prompt_eval_dataset_file_not_found(self) -> None:
        with pytest.raises(FileNotFoundError, match="not found at"):
            load_prompt_eval_dataset("/nonexistent/path/to/dataset.json")
