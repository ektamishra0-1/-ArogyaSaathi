"""Unit and integration tests for ArogyaSaathi HealthcareNavigationService (Phase 6A).

Tests cover:
1. Emergency detection precedence: acute emergencies bypass retrieval and provider across EN, HI, MR.
2. Structured abstention on clinical diagnosis and tertiary surgical queries.
3. Production trust invariant: unindexed IPHS document (is_indexed=False) is never treated as trusted production evidence.
4. Insufficient evidence handling: out-of-domain or low-overlap queries safely abstain.
5. Trusted-evidence generation path: invokes provider with ImprovedPromptStrategy and returns NavigationResponse.
6. Citation extraction: citations derive strictly from supplied trusted evidence; non-existent and unverified citations are rejected.
7. Safe provider failure handling: exceptions are caught and secrets (API keys, bearer tokens) sanitized.
8. Empty or blank provider completions handled via safe fallback.
9. Multilingual interaction support: English, Hindi, and Marathi preserved across all triage branches.
10. Correlation ID propagation across all response types.
11. Input validation for HealthcareQueryRequest and dictionary payloads.
12. Offline safety guarantee: zero network calls and zero live API access.
"""

from __future__ import annotations

import socket
from typing import Any
from unittest.mock import MagicMock

import pytest

from app.ingestion.manifest_loader import ManifestLoader
from app.retrieval.bm25_retriever import BM25Retriever
from app.schemas.context import (
    AbstentionReason,
    GroundedContext,
    GroundedContextStatus,
    SufficiencyPolicy,
)
from app.schemas.documents import (
    DocumentChunk,
    DocumentMetadata,
    DocumentRegistry,
    FacilityTier,
)
from app.schemas.requests import HealthcareQueryRequest, SupportedLanguage
from app.schemas.responses import (
    AbstentionResponse,
    EmergencyResponse,
    NavigationResponse,
    ResponseCategory,
)
from app.synthesis.context_builder import (
    CLINICAL_ABSTENTION_RESPONSES,
    EMERGENCY_STATIC_RESPONSES,
    OUT_OF_SCOPE_RESPONSES,
    GroundedContextBuilder,
)
from app.synthesis.llm_provider import (
    GenerationConfig,
    LLMProvider,
    MockLLMProvider,
)
from app.synthesis.prompts import ImprovedPromptStrategy
from app.synthesis.providers.gemini import GeminiAPIError
from app.synthesis.service import (
    FALLBACK_ERROR_RESPONSES,
    INSUFFICIENT_EVIDENCE_RESPONSES,
    UNINDEXED_SOURCE_RESPONSES,
    HealthcareNavigationService,
)

# ==============================================================================
# Offline Safety Fixture: Zero Network Calls
# ==============================================================================


@pytest.fixture(autouse=True)
def block_network_access(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure no test makes live network connections."""

    def guarded_connect(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("Network socket connection attempted in offline test suite!")

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)


# ==============================================================================
# Test Fixtures
# ==============================================================================


@pytest.fixture
def synthetic_production_registry() -> DocumentRegistry:
    """DocumentRegistry with a verified, official, indexed production document."""
    doc = DocumentMetadata(
        document_id="doc_prod_guidelines",
        title="Indian Public Health Standards (IPHS) 2022 Guidelines for Sub-Health Centres",
        authoritative_source_url="https://nhsrcindia.org/sites/default/files/SHC-HWC_IPHS_2022.pdf",
        publication_year=2022,
        facility_tier_scope=[FacilityTier.SHC_HWC],
        is_downloaded=True,
        is_verified=True,
        verification_basis="Ministry of Health and Family Welfare (MoHFW), Government of India",
        is_indexed=True,  # Production-indexed
        is_synthetic_demo=False,
    )
    return DocumentRegistry(documents=[doc])


@pytest.fixture
def synthetic_trusted_chunks() -> list[DocumentChunk]:
    """Trusted document chunks matching synthetic_production_registry."""
    return [
        DocumentChunk(
            chunk_id="chunk_shc_p1_c0",
            document_id="doc_prod_guidelines",
            document_title="Indian Public Health Standards (IPHS) 2022 Guidelines for Sub-Health Centres",
            source_url="https://nhsrcindia.org/sites/default/files/SHC-HWC_IPHS_2022.pdf",
            page_number=1,
            chunk_index=0,
            text=(
                "Sub-Health Centre (SHC) provides maternal and child health services, "
                "routine immunization, family planning counseling, and communicable disease screening."
            ),
            is_official_document=True,
            is_verified=True,
            is_indexed=True,
        ),
        DocumentChunk(
            chunk_id="chunk_shc_p2_c0",
            document_id="doc_prod_guidelines",
            document_title="Indian Public Health Standards (IPHS) 2022 Guidelines for Sub-Health Centres",
            source_url="https://nhsrcindia.org/sites/default/files/SHC-HWC_IPHS_2022.pdf",
            page_number=2,
            chunk_index=0,
            text=(
                "Primary healthcare team at Sub-Health Centre comprises Female Health Worker (ANM) "
                "and Male Health Worker (MPW) supervised by Community Health Officer (CHO)."
            ),
            is_official_document=True,
            is_verified=True,
            is_indexed=True,
        ),
    ]


@pytest.fixture
def trusted_bm25_retriever(
    synthetic_trusted_chunks: list[DocumentChunk],
    synthetic_production_registry: DocumentRegistry,
) -> BM25Retriever:
    """BM25 retriever indexing trusted production chunks."""
    return BM25Retriever(
        chunks=synthetic_trusted_chunks,
        document_registry=synthetic_production_registry,
        allow_unverified_dev_chunks=False,
        offline_evaluation_mode=False,
    )


@pytest.fixture
def active_mock_provider() -> MockLLMProvider:
    """Configured MockLLMProvider returning structured answers with passage citations."""
    provider = MockLLMProvider(strict_mode=False, provider_name="test-service-mock")
    provider._default_response = (
        "[SYNTHETIC MOCK RESPONSE - NOT REAL MEDICAL ADVICE]\n"
        "According to official Indian Public Health Standards (IPHS) 2022 guidelines [Passage 1], "
        "Sub-Health Centres deliver maternal and child health services and routine immunization. "
        "Staffing is led by ANM and MPW personnel [Passage 2]."
    )
    return provider


# ==============================================================================
# Test Cases: Initialization and Properties
# ==============================================================================


def test_service_initialization_defaults() -> None:
    """Service initializes with production manifest, empty BM25 retriever, and MockLLMProvider by default."""
    service = HealthcareNavigationService()

    # Document manifest is loaded and IPHS document is unindexed (is_indexed=False)
    assert isinstance(service.document_registry, DocumentRegistry)
    iphs_doc = service.document_registry.get_document("iphs_2022_shc_hwc_uhwc")
    assert iphs_doc is not None
    assert iphs_doc.is_indexed is False

    # Default components
    assert isinstance(service.retriever, BM25Retriever)
    assert isinstance(service.context_builder, GroundedContextBuilder)
    assert isinstance(service.prompt_strategy, ImprovedPromptStrategy)
    assert isinstance(service.provider, LLMProvider)
    assert not service.provider.is_live_provider  # Offline mock
    assert isinstance(service.generation_config, GenerationConfig)
    assert isinstance(service.sufficiency_policy, SufficiencyPolicy)


def test_service_initialization_type_validation() -> None:
    """Service rejects invalid component types during construction."""
    with pytest.raises(TypeError, match="document_registry must be a DocumentRegistry"):
        HealthcareNavigationService(document_registry="invalid_registry")  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="context_builder must be a GroundedContextBuilder"):
        HealthcareNavigationService(context_builder="invalid_builder")  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="prompt_strategy must be a PromptStrategy"):
        HealthcareNavigationService(prompt_strategy="invalid_strategy")  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="provider must be an LLMProvider"):
        HealthcareNavigationService(provider="invalid_provider")  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="generation_config must be a GenerationConfig"):
        HealthcareNavigationService(generation_config="invalid_config")  # type: ignore[arg-type]


# ==============================================================================
# Test Cases: Emergency Requests Precedence
# ==============================================================================


def test_emergency_request_bypasses_retrieval_and_provider_english() -> None:
    """Emergency query in English short-circuits immediately; retrieval and LLM are never invoked."""
    mock_retriever = MagicMock()
    mock_provider = MagicMock(spec=LLMProvider)
    mock_provider.is_live_provider = False

    service = HealthcareNavigationService(
        retriever=mock_retriever,
        provider=mock_provider,
    )

    request = HealthcareQueryRequest(
        message="My father has severe chest pain and collapsed unconscious right now, please help!",
        language=SupportedLanguage.EN,
        correlation_id="corr-emerg-en-001",
    )

    response = service.navigate(request)

    # Must be EmergencyResponse
    assert isinstance(response, EmergencyResponse)
    assert response.category == ResponseCategory.EMERGENCY
    assert response.is_emergency is True
    assert response.is_grounded is False
    assert response.citations == []
    assert response.emergency_contacts == []  # Zero unverified emergency numbers
    assert response.response_text == EMERGENCY_STATIC_RESPONSES["en"]
    assert response.correlation_id == "corr-emerg-en-001"
    assert "Acute emergency indicators detected" in (response.explanation or "")

    # Retrieval and Provider MUST NOT be called
    mock_retriever.search.assert_not_called()
    mock_provider.generate.assert_not_called()


def test_emergency_request_bypasses_retrieval_and_provider_hindi_and_marathi() -> None:
    """Emergency queries in Hindi and Marathi return appropriate static localized guidance."""
    mock_retriever = MagicMock()
    mock_provider = MagicMock(spec=LLMProvider)
    mock_provider.is_live_provider = False

    service = HealthcareNavigationService(
        retriever=mock_retriever,
        provider=mock_provider,
    )

    # Hindi emergency
    hi_req = HealthcareQueryRequest(
        message="मरीज को सीने में तेज दर्द है और सांस नहीं ले पा रहा है",
        language=SupportedLanguage.HI,
        correlation_id="corr-emerg-hi-002",
    )
    hi_resp = service.navigate(hi_req)
    assert isinstance(hi_resp, EmergencyResponse)
    assert hi_resp.category == ResponseCategory.EMERGENCY
    assert hi_resp.is_emergency is True
    assert hi_resp.language == SupportedLanguage.HI
    assert hi_resp.response_text == EMERGENCY_STATIC_RESPONSES["hi"]
    assert hi_resp.emergency_contacts == []
    assert hi_resp.correlation_id == "corr-emerg-hi-002"

    # Marathi emergency
    mr_req = HealthcareQueryRequest(
        message="माझे वडील बेशुद्ध पडले आहेत आणि श्वास थांबला आहे लगेच मदत हवी",
        language=SupportedLanguage.MR,
        correlation_id="corr-emerg-mr-003",
    )
    mr_resp = service.navigate(mr_req)
    assert isinstance(mr_resp, EmergencyResponse)
    assert mr_resp.category == ResponseCategory.EMERGENCY
    assert mr_resp.is_emergency is True
    assert mr_resp.language == SupportedLanguage.MR
    assert mr_resp.response_text == EMERGENCY_STATIC_RESPONSES["mr"]
    assert mr_resp.emergency_contacts == []
    assert mr_resp.correlation_id == "corr-emerg-mr-003"

    mock_retriever.search.assert_not_called()
    mock_provider.generate.assert_not_called()


def test_emergency_request_hindi_welcome_phrase_bypasses_retrieval_and_llm() -> None:
    """The Hindi welcome screen emergency sample query must bypass retrieval and LLM synthesis."""
    mock_retriever = MagicMock()
    mock_provider = MagicMock(spec=LLMProvider)
    mock_provider.is_live_provider = False

    service = HealthcareNavigationService(
        retriever=mock_retriever,
        provider=mock_provider,
    )

    req = HealthcareQueryRequest(
        message="मुझे सीने में बहुत तेज दर्द और सांस लेने में गंभीर तकलीफ हो रही है।",
        language=SupportedLanguage.HI,
        correlation_id="corr-emerg-hi-welcome-001",
    )
    resp = service.navigate(req)

    assert isinstance(resp, EmergencyResponse)
    assert resp.category == ResponseCategory.EMERGENCY
    assert resp.is_emergency is True
    assert resp.language == SupportedLanguage.HI
    assert resp.response_text == EMERGENCY_STATIC_RESPONSES["hi"]
    assert resp.emergency_contacts == []
    assert resp.correlation_id == "corr-emerg-hi-welcome-001"

    # Strict safety invariant: Retrieval and LLM must NEVER be called
    mock_retriever.search.assert_not_called()
    mock_provider.generate.assert_not_called()


# ==============================================================================
# Test Cases: Out-of-Scope and Clinical Diagnosis Abstention
# ==============================================================================


def test_clinical_diagnosis_and_prescription_requests_abstain() -> None:
    """Queries requesting clinical diagnosis or drug prescriptions produce structured abstention."""
    mock_provider = MagicMock(spec=LLMProvider)
    mock_provider.is_live_provider = False

    service = HealthcareNavigationService(provider=mock_provider)

    # English clinical request
    en_req = HealthcareQueryRequest(
        message="Diagnose my rash and prescribe antibiotic tablets for this infection",
        language=SupportedLanguage.EN,
        correlation_id="corr-clin-en-001",
    )
    en_resp = service.navigate(en_req)
    assert isinstance(en_resp, AbstentionResponse)
    assert en_resp.category == ResponseCategory.ABSTENTION
    assert en_resp.is_emergency is False
    assert en_resp.is_grounded is False
    assert en_resp.citations == []
    assert en_resp.response_text == CLINICAL_ABSTENTION_RESPONSES["en"]
    assert "clinical diagnosis" in en_resp.abstention_reason.lower()
    assert en_resp.correlation_id == "corr-clin-en-001"

    # Hindi clinical request
    hi_req = HealthcareQueryRequest(
        message="मुझे क्या बीमारी है और कौन सी दवाई लूं?",
        language=SupportedLanguage.HI,
        correlation_id="corr-clin-hi-002",
    )
    hi_resp = service.navigate(hi_req)
    assert isinstance(hi_resp, AbstentionResponse)
    assert hi_resp.category == ResponseCategory.ABSTENTION
    assert hi_resp.language == SupportedLanguage.HI
    assert hi_resp.response_text == CLINICAL_ABSTENTION_RESPONSES["hi"]
    assert hi_resp.correlation_id == "corr-clin-hi-002"

    # Marathi clinical request
    mr_req = HealthcareQueryRequest(
        message="मला कोणता आजार झाला आहे आणि कोणते औषध घ्यावे औषधाचा डोस सांगा",
        language=SupportedLanguage.MR,
        correlation_id="corr-clin-mr-003",
    )
    mr_resp = service.navigate(mr_req)
    assert isinstance(mr_resp, AbstentionResponse)
    assert mr_resp.category == ResponseCategory.ABSTENTION
    assert mr_resp.language == SupportedLanguage.MR
    assert mr_resp.response_text == CLINICAL_ABSTENTION_RESPONSES["mr"]
    assert mr_resp.correlation_id == "corr-clin-mr-003"

    # Model generation must NOT be called
    mock_provider.generate.assert_not_called()


def test_out_of_scope_tertiary_procedures_abstain() -> None:
    """Inquiries regarding tertiary surgeries or commercial hospital pricing produce structured abstention."""
    mock_provider = MagicMock(spec=LLMProvider)
    mock_provider.is_live_provider = False

    service = HealthcareNavigationService(provider=mock_provider)

    req = HealthcareQueryRequest(
        message="What is the price and cost of open heart surgery and kidney transplant in a private clinic?",
        language=SupportedLanguage.EN,
        correlation_id="corr-scope-001",
    )
    resp = service.navigate(req)

    assert isinstance(resp, AbstentionResponse)
    assert resp.category == ResponseCategory.ABSTENTION
    assert resp.is_emergency is False
    assert resp.is_grounded is False
    assert resp.citations == []
    assert resp.response_text == OUT_OF_SCOPE_RESPONSES["en"]
    assert "outside the primary healthcare scope" in resp.abstention_reason.lower()
    assert resp.correlation_id == "corr-scope-001"

    mock_provider.generate.assert_not_called()


# ==============================================================================
# Test Cases: Unindexed Manifest Document Trust Invariant
# ==============================================================================


def test_unindexed_manifest_document_never_treated_as_trusted_production_evidence() -> None:
    """The default document manifest (IPHS 2022 with is_indexed=False) is never trusted as production evidence."""
    mock_provider = MagicMock(spec=LLMProvider)
    mock_provider.is_live_provider = False

    # Initialize service with default manifest loader (is_indexed=False)
    service = HealthcareNavigationService(provider=mock_provider)

    req = HealthcareQueryRequest(
        message="What are the essential service packages delivered at Sub-Health Centres under IPHS 2022 guidelines?",
        language=SupportedLanguage.EN,
        correlation_id="corr-unindexed-001",
    )
    resp = service.navigate(req)

    assert isinstance(resp, AbstentionResponse)
    assert resp.category == ResponseCategory.ABSTENTION
    assert resp.is_grounded is False
    assert resp.citations == []
    # Must not claim grounded navigation or invoke the model
    mock_provider.generate.assert_not_called()
    assert resp.correlation_id == "corr-unindexed-001"


def test_unindexed_candidate_chunks_explicitly_excluded_from_production_context() -> None:
    """Even if a candidate retriever returns chunks from an unindexed document, context builder rejects them."""
    loader = ManifestLoader()
    manifest_registry = loader.load_manifest()  # iphs document is is_indexed=False

    candidate_chunk = DocumentChunk(
        chunk_id="chk_candidate_p1",
        document_id="iphs_2022_shc_hwc_uhwc",
        document_title="Indian Public Health Standards (IPHS) 2022 Guidelines for Sub-Health Centres / Health and Wellness Centres and Urban Health and Wellness Centres (Volume-IV)",
        source_url="https://nhsrcindia.org/sites/default/files/SHC-HWC%20%26%20UHWC%20IPHS%202022%20Guidelines%20pdf.pdf",
        page_number=1,
        chunk_index=0,
        text="Sub-Health Centres deliver comprehensive primary healthcare services.",
        is_official_document=True,
        is_verified=True,
        is_indexed=False,  # Unindexed
    )

    mock_retriever = MagicMock()
    from app.schemas.retrieval import BM25SearchResult

    mock_retriever.search.return_value = [
        BM25SearchResult(chunk=candidate_chunk, score=10.0, rank=1)
    ]

    mock_provider = MagicMock(spec=LLMProvider)
    mock_provider.is_live_provider = False

    service = HealthcareNavigationService(
        retriever=mock_retriever,
        document_registry=manifest_registry,
        provider=mock_provider,
    )

    req = HealthcareQueryRequest(
        message="What primary healthcare services are delivered at Sub-Health Centres?",
        language=SupportedLanguage.EN,
        correlation_id="corr-candidate-exclusion-001",
    )
    resp = service.navigate(req)

    assert isinstance(resp, AbstentionResponse)
    assert resp.category == ResponseCategory.ABSTENTION
    assert resp.is_grounded is False
    assert resp.citations == []
    assert resp.response_text == UNINDEXED_SOURCE_RESPONSES["en"]
    assert "production index" in resp.abstention_reason.lower()
    mock_provider.generate.assert_not_called()


# ==============================================================================
# Test Cases: Insufficient Evidence Handling
# ==============================================================================


def test_insufficient_evidence_produces_structured_abstention(
    trusted_bm25_retriever: BM25Retriever,
    synthetic_production_registry: DocumentRegistry,
) -> None:
    """When retrieved evidence has zero or insufficient substantive token overlap, service abstains safely."""
    mock_provider = MagicMock(spec=LLMProvider)
    mock_provider.is_live_provider = False

    service = HealthcareNavigationService(
        retriever=trusted_bm25_retriever,
        document_registry=synthetic_production_registry,
        provider=mock_provider,
    )

    # Query with substantive terms completely unrelated to maternal health or primary clinics
    req = HealthcareQueryRequest(
        message="What is the quantum mechanics equation for quantum entanglement and space teleportation?",
        language=SupportedLanguage.EN,
        correlation_id="corr-insufficient-001",
    )
    resp = service.navigate(req)

    assert isinstance(resp, AbstentionResponse)
    assert resp.category == ResponseCategory.ABSTENTION
    assert resp.is_grounded is False
    assert resp.citations == []
    assert resp.response_text == INSUFFICIENT_EVIDENCE_RESPONSES["en"]
    reason_lower = resp.abstention_reason.lower()
    assert (
        "insufficient" in reason_lower
        or "incomplete" in reason_lower
        or "no verified" in reason_lower
    )
    assert resp.correlation_id == "corr-insufficient-001"

    # LLM must not be called
    mock_provider.generate.assert_not_called()


# ==============================================================================
# Test Cases: Trusted Evidence Generation Path
# ==============================================================================


def test_trusted_evidence_path_calls_provider_with_improved_prompt(
    trusted_bm25_retriever: BM25Retriever,
    synthetic_production_registry: DocumentRegistry,
    active_mock_provider: MockLLMProvider,
) -> None:
    """When verified, indexed evidence is sufficient, service formats improved prompt and synthesizes answer."""
    service = HealthcareNavigationService(
        retriever=trusted_bm25_retriever,
        document_registry=synthetic_production_registry,
        provider=active_mock_provider,
    )

    req = HealthcareQueryRequest(
        message="What maternal and child health services are delivered at Sub-Health Centres?",
        language=SupportedLanguage.EN,
        correlation_id="corr-trusted-001",
    )

    resp = service.navigate(req)

    assert isinstance(resp, NavigationResponse)
    assert resp.category == ResponseCategory.NORMAL
    assert resp.is_emergency is False
    assert resp.is_grounded is True
    assert resp.correlation_id == "corr-trusted-001"
    assert "maternal and child health services" in resp.response_text

    # Provider was called
    assert active_mock_provider.call_count == 1
    call_record = active_mock_provider.call_history[0]
    prompt_str = call_record["prompt"]

    # Verify ImprovedPromptStrategy markers
    assert "=== AROGYASAATHI GROUNDED SYNTHESIS CONTEXT ===" in prompt_str
    assert "--- [SECTION 1: CONTEXT STATUS AND ABSTENTION REQUIREMENTS] ---" in prompt_str
    assert "<<<START_UNTRUSTED_USER_QUERY>>>" in prompt_str
    assert "<<<START_UNTRUSTED_DOCUMENT_CONTENT>>>" in prompt_str
    assert (
        "TARGET INTERACTION LANGUAGE: You must formulate your response strictly in English."
        in prompt_str
    )


# ==============================================================================
# Test Cases: Citation Grounding and Anti-Fabrication Invariants
# ==============================================================================


def test_citations_come_strictly_from_supplied_trusted_evidence(
    trusted_bm25_retriever: BM25Retriever,
    synthetic_production_registry: DocumentRegistry,
) -> None:
    """Service extracts citations only for genuine passages in context; hallucinated references are ignored."""
    provider = MockLLMProvider(strict_mode=False)
    # Completion references Passage 1 (valid), Passage 99 (invalid), and chunk_hallucinated (invalid)
    provider._default_response = (
        "According to official guidelines [Passage 1], Sub-Health Centres provide immunization. "
        "Also claimed under [Passage 99] and chunk_hallucinated_xyz."
    )

    service = HealthcareNavigationService(
        retriever=trusted_bm25_retriever,
        document_registry=synthetic_production_registry,
        provider=provider,
    )

    req = HealthcareQueryRequest(
        message="What immunization services are available at Sub-Health Centres?",
        language=SupportedLanguage.EN,
        correlation_id="corr-cite-001",
    )

    resp = service.navigate(req)

    assert isinstance(resp, NavigationResponse)
    assert len(resp.citations) == 1

    citation = resp.citations[0]
    assert (
        citation.document_title
        == "Indian Public Health Standards (IPHS) 2022 Guidelines for Sub-Health Centres"
    )
    assert citation.document_id == "doc_prod_guidelines"
    assert citation.section_or_page == "Page 1"
    assert citation.is_official_document is True
    assert citation.is_verified is True
    assert (
        citation.verification_source
        == "Ministry of Health and Family Welfare (MoHFW), Government of India"
    )

    # Verify no citation was created for [Passage 99] or chunk_hallucinated_xyz
    cited_doc_ids = [c.document_id for c in resp.citations]
    assert "chunk_hallucinated_xyz" not in cited_doc_ids
    assert len([c for c in resp.citations if c.section_or_page == "Page 99"]) == 0


def test_citations_with_xml_and_chunk_id_syntax(
    trusted_bm25_retriever: BM25Retriever,
    synthetic_production_registry: DocumentRegistry,
) -> None:
    """Service parses XML-style passage tags and explicit chunk IDs referencing trusted evidence."""
    provider = MockLLMProvider(strict_mode=False)
    provider._default_response = (
        'Services are provided according to <evidence_passage index="1"> and chunk_shc_p2_c0.'
    )

    service = HealthcareNavigationService(
        retriever=trusted_bm25_retriever,
        document_registry=synthetic_production_registry,
        provider=provider,
    )

    req = HealthcareQueryRequest(
        message="What services are delivered at Sub-Health Centres?",
        language=SupportedLanguage.EN,
    )
    resp = service.navigate(req)

    assert isinstance(resp, NavigationResponse)
    assert len(resp.citations) == 2
    pages = {c.section_or_page for c in resp.citations}
    assert pages == {"Page 1", "Page 2"}


# ==============================================================================
# Test Cases: Provider Failure & Error Sanitization
# ==============================================================================


def test_provider_failure_returns_safe_fallback_without_leaking_credentials(
    trusted_bm25_retriever: BM25Retriever,
    synthetic_production_registry: DocumentRegistry,
) -> None:
    """When provider raises an error containing sensitive tokens, service catches it and redacts secrets."""
    provider = MockLLMProvider()
    # Simulate an upstream exception carrying a raw API key and bearer token
    provider.set_error(
        GeminiAPIError(
            "Upstream call failed with API key AIzaSyD-unrelated-key-123456789012345678 "
            "and Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.super-secret-token"
        )
    )

    service = HealthcareNavigationService(
        retriever=trusted_bm25_retriever,
        document_registry=synthetic_production_registry,
        provider=provider,
    )

    req = HealthcareQueryRequest(
        message="What services are delivered at Sub-Health Centres?",
        language=SupportedLanguage.EN,
        correlation_id="corr-err-001",
    )
    resp = service.navigate(req)

    # Must return safe AbstentionResponse with FALLBACK category
    assert isinstance(resp, AbstentionResponse)
    assert resp.category == ResponseCategory.FALLBACK
    assert resp.is_emergency is False
    assert resp.is_grounded is False
    assert resp.citations == []
    assert resp.response_text == FALLBACK_ERROR_RESPONSES["en"]
    assert resp.correlation_id == "corr-err-001"

    # Strict secret sanitization assertions
    dumped_response = str(resp.model_dump())
    assert "AIzaSyD-unrelated-key-123456789012345678" not in dumped_response
    assert "eyJhbGciOiJIUzI1NiJ9.super-secret-token" not in dumped_response
    assert "[REDACTED_GEMINI_KEY]" in resp.abstention_reason


def test_provider_empty_completion_returns_safe_fallback(
    trusted_bm25_retriever: BM25Retriever,
    synthetic_production_registry: DocumentRegistry,
) -> None:
    """When provider returns an empty or whitespace-only string, service handles it safely."""
    provider = MockLLMProvider(default_response="   \n\t  ")

    service = HealthcareNavigationService(
        retriever=trusted_bm25_retriever,
        document_registry=synthetic_production_registry,
        provider=provider,
    )

    req = HealthcareQueryRequest(
        message="What services are delivered at Sub-Health Centres?",
        language=SupportedLanguage.EN,
        correlation_id="corr-empty-001",
    )
    resp = service.navigate(req)

    assert isinstance(resp, AbstentionResponse)
    assert resp.category == ResponseCategory.FALLBACK
    assert resp.is_grounded is False
    assert resp.citations == []
    assert resp.response_text == FALLBACK_ERROR_RESPONSES["en"]
    assert "empty completion" in resp.abstention_reason.lower()


# ==============================================================================
# Test Cases: Multilingual Handling (English, Hindi, Marathi)
# ==============================================================================


def test_multilingual_handling_hindi_navigation_and_fallback() -> None:
    """Hindi requests are processed with appropriate Hindi prompt directives and fallback texts."""
    hi_doc = DocumentMetadata(
        document_id="doc_prod_hi",
        title="राष्ट्रीय स्वास्थ्य मानक - उप-स्वास्थ्य केंद्र",
        authoritative_source_url="https://nhsrcindia.org/hi_guidelines.pdf",
        publication_year=2022,
        facility_tier_scope=[FacilityTier.SHC_HWC],
        is_downloaded=True,
        is_verified=True,
        verification_basis="स्वास्थ्य एवं परिवार कल्याण मंत्रालय, भारत सरकार",
        is_indexed=True,
        is_synthetic_demo=False,
    )
    hi_registry = DocumentRegistry(documents=[hi_doc])
    hi_chunk = DocumentChunk(
        chunk_id="chunk_hi_p1_c0",
        document_id="doc_prod_hi",
        document_title="राष्ट्रीय स्वास्थ्य मानक - उप-स्वास्थ्य केंद्र",
        source_url="https://nhsrcindia.org/hi_guidelines.pdf",
        page_number=1,
        chunk_index=0,
        text="उप-स्वास्थ्य केंद्र पर मातृ स्वास्थ्य, बाल टीकाकरण और परामर्श सेवाएं उपलब्ध हैं।",
        is_official_document=True,
        is_verified=True,
        is_indexed=True,
    )
    hi_retriever = BM25Retriever(chunks=[hi_chunk], document_registry=hi_registry)

    provider = MockLLMProvider(strict_mode=False)
    provider._default_response = (
        "उप-स्वास्थ्य केंद्रों पर मातृत्व और बाल स्वास्थ्य सेवाएं तथा टीकाकरण उपलब्ध है। [Passage 1]"
    )

    service = HealthcareNavigationService(
        retriever=hi_retriever,
        document_registry=hi_registry,
        provider=provider,
    )

    # Hindi Navigation
    hi_req = HealthcareQueryRequest(
        message="उप-स्वास्थ्य केंद्र पर क्या सेवाएं उपलब्ध हैं?",
        language=SupportedLanguage.HI,
        correlation_id="corr-hi-001",
    )
    hi_resp = service.navigate(hi_req)

    assert isinstance(hi_resp, NavigationResponse)
    assert hi_resp.category == ResponseCategory.NORMAL
    assert hi_resp.language == SupportedLanguage.HI
    assert hi_resp.is_grounded is True
    assert len(hi_resp.citations) == 1
    assert "मातृत्व" in hi_resp.response_text

    # Verify language directive in formatted prompt
    call_prompt = provider.call_history[0]["prompt"]
    assert (
        "TARGET INTERACTION LANGUAGE: You must formulate your response strictly in Hindi (हिंदी)."
        in call_prompt
    )

    # Hindi Fallback on Provider Failure
    provider.set_error(RuntimeError("Simulation failure in Hindi path"))
    hi_err_resp = service.navigate(hi_req)
    assert isinstance(hi_err_resp, AbstentionResponse)
    assert hi_err_resp.category == ResponseCategory.FALLBACK
    assert hi_err_resp.language == SupportedLanguage.HI
    assert hi_err_resp.response_text == FALLBACK_ERROR_RESPONSES["hi"]


def test_multilingual_handling_marathi_navigation_and_fallback() -> None:
    """Marathi requests are processed with appropriate Marathi prompt directives and fallback texts."""
    mr_doc = DocumentMetadata(
        document_id="doc_prod_mr",
        title="राष्ट्रीय आरोग्य मानके - उप-आरोग्य केंद्र",
        authoritative_source_url="https://nhsrcindia.org/mr_guidelines.pdf",
        publication_year=2022,
        facility_tier_scope=[FacilityTier.SHC_HWC],
        is_downloaded=True,
        is_verified=True,
        verification_basis="सार्वजनिक आरोग्य विभाग, महाराष्ट्र शासन",
        is_indexed=True,
        is_synthetic_demo=False,
    )
    mr_registry = DocumentRegistry(documents=[mr_doc])
    mr_chunk = DocumentChunk(
        chunk_id="chunk_mr_p1_c0",
        document_id="doc_prod_mr",
        document_title="राष्ट्रीय आरोग्य मानके - उप-आरोग्य केंद्र",
        source_url="https://nhsrcindia.org/mr_guidelines.pdf",
        page_number=1,
        chunk_index=0,
        text="उप-आरोग्य केंद्रात प्राथमिक आरोग्य, माता व बाल संगोपन आणि मोफत लसीकरण सेवा पुरवल्या जातात.",
        is_official_document=True,
        is_verified=True,
        is_indexed=True,
    )
    mr_retriever = BM25Retriever(chunks=[mr_chunk], document_registry=mr_registry)

    provider = MockLLMProvider(strict_mode=False)
    provider._default_response = (
        "उप-आरोग्य केंद्रात माता व बाल आरोग्य सेवा आणि लसीकरण पुरवले जाते. [Passage 1]"
    )

    service = HealthcareNavigationService(
        retriever=mr_retriever,
        document_registry=mr_registry,
        provider=provider,
    )

    # Marathi Navigation
    mr_req = HealthcareQueryRequest(
        message="उप-आरोग्य केंद्रात कोणत्या सेवा मिळतात?",
        language=SupportedLanguage.MR,
        correlation_id="corr-mr-001",
    )
    mr_resp = service.navigate(mr_req)

    assert isinstance(mr_resp, NavigationResponse)
    assert mr_resp.category == ResponseCategory.NORMAL
    assert mr_resp.language == SupportedLanguage.MR
    assert mr_resp.is_grounded is True
    assert len(mr_resp.citations) == 1
    assert "लसीकरण" in mr_resp.response_text

    # Verify language directive in formatted prompt
    call_prompt = provider.call_history[0]["prompt"]
    assert (
        "TARGET INTERACTION LANGUAGE: You must formulate your response strictly in Marathi (मराठी)."
        in call_prompt
    )

    # Marathi Fallback on Provider Failure
    provider.set_error(RuntimeError("Simulation failure in Marathi path"))
    mr_err_resp = service.navigate(mr_req)
    assert isinstance(mr_err_resp, AbstentionResponse)
    assert mr_err_resp.category == ResponseCategory.FALLBACK
    assert mr_err_resp.language == SupportedLanguage.MR
    assert mr_err_resp.response_text == FALLBACK_ERROR_RESPONSES["mr"]


# ==============================================================================
# Test Cases: API Ergonomics, Aliases, and Error Handling
# ==============================================================================


def test_service_accepts_dict_payload(
    trusted_bm25_retriever: BM25Retriever,
    synthetic_production_registry: DocumentRegistry,
    active_mock_provider: MockLLMProvider,
) -> None:
    """Service accepts raw dictionary payloads valid against HealthcareQueryRequest."""
    service = HealthcareNavigationService(
        retriever=trusted_bm25_retriever,
        document_registry=synthetic_production_registry,
        provider=active_mock_provider,
    )

    payload = {
        "message": "What maternal health services are delivered at Sub-Health Centres?",
        "language": "en",
        "correlation_id": "corr-dict-001",
    }
    resp = service.navigate(payload)
    assert isinstance(resp, NavigationResponse)
    assert resp.correlation_id == "corr-dict-001"


def test_service_rejects_invalid_request_types() -> None:
    """Service raises TypeError when passed invalid payload types."""
    service = HealthcareNavigationService()

    with pytest.raises(TypeError, match="request must be a HealthcareQueryRequest or dict"):
        service.navigate(12345)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="request must be a HealthcareQueryRequest or dict"):
        service.navigate(["invalid", "list"])  # type: ignore[arg-type]


def test_service_query_and_callable_aliases(
    trusted_bm25_retriever: BM25Retriever,
    synthetic_production_registry: DocumentRegistry,
    active_mock_provider: MockLLMProvider,
) -> None:
    """query() and service() callable syntax return identical results to navigate()."""
    service = HealthcareNavigationService(
        retriever=trusted_bm25_retriever,
        document_registry=synthetic_production_registry,
        provider=active_mock_provider,
    )

    req = HealthcareQueryRequest(
        message="What maternal health services are delivered at Sub-Health Centres?",
        language=SupportedLanguage.EN,
        correlation_id="corr-alias-001",
    )

    resp_nav = service.navigate(req)
    resp_query = service.query(req)
    resp_call = service(req)

    assert isinstance(resp_nav, NavigationResponse)
    assert isinstance(resp_query, NavigationResponse)
    assert isinstance(resp_call, NavigationResponse)
    assert resp_nav.response_text == resp_query.response_text == resp_call.response_text


def test_retriever_failure_handled_gracefully(
    synthetic_production_registry: DocumentRegistry,
) -> None:
    """If retriever raises an unexpected exception during search, service catches it and abstains safely."""
    mock_retriever = MagicMock()
    mock_retriever.search.side_effect = RuntimeError("Disk IO failure reading index")

    mock_provider = MagicMock(spec=LLMProvider)
    mock_provider.is_live_provider = False

    service = HealthcareNavigationService(
        retriever=mock_retriever,
        document_registry=synthetic_production_registry,
        provider=mock_provider,
    )

    req = HealthcareQueryRequest(
        message="What services are delivered at Sub-Health Centres?",
        language=SupportedLanguage.EN,
        correlation_id="corr-retriever-fail-001",
    )
    resp = service.navigate(req)

    assert isinstance(resp, AbstentionResponse)
    assert resp.category == ResponseCategory.ABSTENTION
    assert resp.is_grounded is False
    assert resp.citations == []
    mock_provider.generate.assert_not_called()


def test_service_with_custom_components(
    synthetic_production_registry: DocumentRegistry,
) -> None:
    """Service correctly stores and utilizes explicitly supplied builder, strategy, and config."""
    custom_builder = GroundedContextBuilder()
    custom_strategy = ImprovedPromptStrategy()
    custom_config = GenerationConfig(temperature=0.7, max_tokens=256)

    service = HealthcareNavigationService(
        document_registry=synthetic_production_registry,
        context_builder=custom_builder,
        prompt_strategy=custom_strategy,
        generation_config=custom_config,
    )

    assert service.context_builder is custom_builder
    assert service.prompt_strategy is custom_strategy
    assert service.generation_config is custom_config
    assert service.generation_config.temperature == 0.7


def test_citation_extractor_edge_cases(
    synthetic_production_registry: DocumentRegistry,
    synthetic_trusted_chunks: list[DocumentChunk],
) -> None:
    """Direct tests for _extract_citations handling empty inputs."""
    service = HealthcareNavigationService(document_registry=synthetic_production_registry)
    # Empty text
    assert service._extract_citations("", []) == []
    # Empty passages
    assert service._extract_citations("Some text with [Passage 1]", []) == []


def test_build_abstention_response_reason_fallbacks(
    synthetic_production_registry: DocumentRegistry,
) -> None:
    """Test abstention response generation when explanation is None."""
    service = HealthcareNavigationService(document_registry=synthetic_production_registry)
    req = HealthcareQueryRequest(message="Test query", language=SupportedLanguage.EN)

    # Context without explanation or static response
    ctx = GroundedContext(
        question="Test query",
        declared_language=SupportedLanguage.EN,
        status=GroundedContextStatus.INSUFFICIENT_EVIDENCE,
        passages=[],
        abstention_reason=AbstentionReason.PROVENANCE_MISMATCH,
        abstention_explanation=None,
        system_instructions="System instructions",
        safety_disclaimer="Safety disclaimer",
    )

    resp = service._build_abstention_response(req, ctx, "en")
    assert isinstance(resp, AbstentionResponse)
    assert resp.abstention_reason == AbstentionReason.PROVENANCE_MISMATCH.value

    # Context without abstention_reason and without abstention_explanation
    ctx2 = GroundedContext(
        question="Test query",
        declared_language=SupportedLanguage.EN,
        status=GroundedContextStatus.INSUFFICIENT_EVIDENCE,
        passages=[],
        abstention_reason=None,
        abstention_explanation=None,
        system_instructions="System instructions",
        safety_disclaimer="Safety disclaimer",
    )
    resp2 = service._build_abstention_response(req, ctx2, "en")
    assert resp2.abstention_reason == "insufficient_verified_evidence"
