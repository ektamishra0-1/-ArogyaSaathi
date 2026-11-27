"""HTTP-level API tests for ArogyaSaathi FastAPI application.

Verifies:
1. Health endpoints (/health, /api/v1/health) report accurate status without leaking secrets.
2. Root metadata endpoint (/) returns API version and documentation links.
3. Chat endpoints (/api/v1/chat, /chat) correctly delegate to HealthcareNavigationService.
4. Emergency requests short-circuit before retrieval/provider and return EmergencyResponse.
5. Insufficient evidence and unindexed documents safely return AbstentionResponse.
6. Trusted evidence requests synthesize NavigationResponse with strictly validated citations.
7. Schema validation rejects malformed requests with consistent HTTP 422 errors.
8. Unhandled exceptions return safe HTTP 500 errors without leaking credentials or stack traces.
9. Multilingual handling operates according to schemas in English, Hindi, and Marathi.
10. All operations execute strictly offline with zero external network socket access.
"""

from __future__ import annotations

import socket
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi import status
from fastapi.testclient import TestClient

from app.main import create_app, get_navigation_service
from app.retrieval.bm25_retriever import BM25Retriever
from app.schemas.documents import (
    DocumentChunk,
    DocumentMetadata,
    DocumentRegistry,
    FacilityTier,
)
from app.schemas.requests import SupportedLanguage
from app.schemas.responses import ResponseCategory
from app.synthesis.context_builder import GroundedContextBuilder
from app.synthesis.llm_provider import MockLLMProvider
from app.synthesis.prompts import ImprovedPromptStrategy
from app.synthesis.service import HealthcareNavigationService

# ==============================================================================
# Offline Socket Guard
# ==============================================================================


@pytest.fixture(autouse=True)
def block_external_sockets(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure no test ever opens real network sockets."""

    def guarded_create_connection(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("Network socket connection attempted during offline test execution.")

    monkeypatch.setattr(socket, "create_connection", guarded_create_connection)


# ==============================================================================
# Test Fixtures: Synthetic Documents and Services
# ==============================================================================


@pytest.fixture
def synthetic_production_registry() -> DocumentRegistry:
    """Document registry containing a verified, production-indexed document."""
    doc = DocumentMetadata(
        document_id="doc_prod_guidelines",
        title="Indian Public Health Standards (IPHS) 2022 Guidelines for Sub-Health Centres",
        authoritative_source_url="https://nhsrcindia.org/sites/default/files/SHC-HWC_IPHS_2022.pdf",
        publication_year=2022,
        facility_tier_scope=[FacilityTier.SHC_HWC],
        local_relative_path="iphs_2022_shc.pdf",
        expected_sha256="0" * 64,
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
def synthetic_trusted_service(
    synthetic_production_registry: DocumentRegistry,
    synthetic_trusted_chunks: list[DocumentChunk],
) -> HealthcareNavigationService:
    """Service configured with indexed synthetic evidence and a deterministic mock provider."""
    retriever = BM25Retriever(
        chunks=synthetic_trusted_chunks,
        document_registry=synthetic_production_registry,
        allow_unverified_dev_chunks=False,
        offline_evaluation_mode=False,
    )
    provider = MockLLMProvider(
        default_response=(
            "Sub-Health Centres offer maternal and child health services, routine immunization, "
            "and disease screening [Passage 1]."
        ),
    )
    return HealthcareNavigationService(
        retriever=retriever,
        document_registry=synthetic_production_registry,
        context_builder=GroundedContextBuilder(),
        prompt_strategy=ImprovedPromptStrategy(),
        provider=provider,
    )


@pytest.fixture
def test_client(synthetic_trusted_service: HealthcareNavigationService) -> TestClient:
    """FastAPI TestClient wired to the synthetic trusted service."""
    app = create_app(service=synthetic_trusted_service)
    return TestClient(app)


@pytest.fixture
def default_manifest_client() -> TestClient:
    """FastAPI TestClient wired to the real default unindexed document manifest."""
    app = create_app(load_production_index=False)
    return TestClient(app)


@pytest.fixture
def production_client() -> TestClient:
    """FastAPI TestClient wired to the official production indexed documents."""
    app = create_app(load_production_index=True)
    return TestClient(app)


# ==============================================================================
# Health and Root Endpoint Tests
# ==============================================================================


class TestHealthAndRootEndpoints:
    """Tests for system health monitoring and root metadata."""

    def test_root_endpoint(self, test_client: TestClient) -> None:
        """GET / returns service metadata and links."""
        response = test_client.get("/")
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["message"] == "ArogyaSaathi Healthcare Navigation API"
        assert data["version"] == "0.1.0"
        assert data["docs_url"] == "/docs"
        assert data["health_url"] == "/api/v1/health"
        assert data["ui_url"] == "/ui"

    def test_ui_endpoint(self, test_client: TestClient) -> None:
        """GET /ui serves HTML index when frontend is built."""
        response = test_client.get("/ui")
        if response.status_code == status.HTTP_200_OK:
            assert "html" in response.headers.get("content-type", "").lower()
            assert "ArogyaSaathi" in response.text
        else:
            # If dist not present in some CI environments, it returns 404 cleanly
            assert response.status_code in (status.HTTP_404_NOT_FOUND, status.HTTP_200_OK)

    def test_health_endpoint_standard(self, test_client: TestClient) -> None:
        """GET /health reports healthy status and safe counts."""
        response = test_client.get("/health")
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["status"] == "healthy"
        assert data["service"] == "ArogyaSaathi Healthcare Navigation API"
        assert data["version"] == "0.1.0"
        assert data["provider"] == "mock"
        assert data["environment"] == "offline"
        assert data["total_documents"] == 1
        assert data["indexed_documents"] == 1

    def test_health_endpoint_versioned(self, test_client: TestClient) -> None:
        """GET /api/v1/health produces identical results to /health."""
        response = test_client.get("/api/v1/health")
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["status"] == "healthy"
        assert data["service"] == "ArogyaSaathi Healthcare Navigation API"

    def test_health_endpoint_with_default_manifest(
        self, default_manifest_client: TestClient
    ) -> None:
        """GET /health with default manifest shows indexed_documents=0."""
        response = default_manifest_client.get("/health")
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["status"] == "healthy"
        assert data["total_documents"] >= 1
        assert data["indexed_documents"] == 0  # document_manifest.json is is_indexed=false

    def test_health_endpoint_does_not_expose_secrets_or_paths(
        self, test_client: TestClient
    ) -> None:
        """Confirm health response contains no credentials, tokens, or system file paths."""
        response = test_client.get("/api/v1/health")
        raw_text = response.text
        assert "API_KEY" not in raw_text
        assert "GEMINI" not in raw_text
        assert "Bearer" not in raw_text
        assert "/Users/" not in raw_text
        assert "password" not in raw_text.lower()


# ==============================================================================
# Emergency Chat Endpoint Tests
# ==============================================================================


class TestChatEndpointEmergency:
    """Tests confirming emergency requests short-circuit before retrieval and LLM."""

    def test_emergency_request_english_bypasses_retrieval_and_llm(
        self, synthetic_trusted_service: HealthcareNavigationService
    ) -> None:
        """Emergency request returns static emergency response without calling provider."""
        # Spy on provider and retriever
        spy_provider = synthetic_trusted_service.provider
        assert isinstance(spy_provider, MockLLMProvider)
        spy_provider.call_history.clear()

        app = create_app(service=synthetic_trusted_service)
        client = TestClient(app)

        payload = {
            "message": "I have severe crushing chest pain and cannot breathe",
            "language": "en",
            "correlation_id": "test_emerg_001",
        }
        response = client.post("/api/v1/chat", json=payload)
        assert response.status_code == status.HTTP_200_OK

        data = response.json()
        assert data["category"] == ResponseCategory.EMERGENCY
        assert data["is_emergency"] is True
        assert data["is_grounded"] is False
        assert data["citations"] == []
        assert data["correlation_id"] == "test_emerg_001"
        assert "medical emergency" in data["response_text"].lower()

        # Verify zero LLM calls were made
        assert len(spy_provider.call_history) == 0

    def test_emergency_request_hindi_bypasses_retrieval(
        self, synthetic_trusted_service: HealthcareNavigationService
    ) -> None:
        """Hindi emergency request produces localized emergency guidance."""
        app = create_app(service=synthetic_trusted_service)
        client = TestClient(app)

        payload = {
            "message": "छातीत असह्य वेदना होत आहेत आणि श्वास घेता येत नाही",  # emergency in Devanagari
            "language": "hi",
        }
        response = client.post("/api/v1/chat", json=payload)
        assert response.status_code == status.HTTP_200_OK

        data = response.json()
        assert data["category"] == ResponseCategory.EMERGENCY
        assert data["is_emergency"] is True
        assert data["citations"] == []

    def test_emergency_request_hindi_welcome_phrase_bypasses_retrieval(
        self, synthetic_trusted_service: HealthcareNavigationService
    ) -> None:
        """Hindi welcome screen emergency sample query returns localized emergency guidance."""
        app = create_app(service=synthetic_trusted_service)
        client = TestClient(app)

        payload = {
            "message": "मुझे सीने में बहुत तेज दर्द और सांस लेने में गंभीर तकलीफ हो रही है।",
            "language": "hi",
        }
        response = client.post("/api/v1/chat", json=payload)
        assert response.status_code == status.HTTP_200_OK

        data = response.json()
        assert data["category"] == ResponseCategory.EMERGENCY
        assert data["is_emergency"] is True
        assert data["citations"] == []

    def test_emergency_request_marathi_bypasses_retrieval(
        self, synthetic_trusted_service: HealthcareNavigationService
    ) -> None:
        """Marathi emergency request produces localized emergency guidance."""
        app = create_app(service=synthetic_trusted_service)
        client = TestClient(app)

        payload = {
            "message": "हार्ट-अटॅक आला आहे श्वास घेता येत नाही",
            "language": "mr",
        }
        response = client.post("/api/v1/chat", json=payload)
        assert response.status_code == status.HTTP_200_OK

        data = response.json()
        assert data["category"] == ResponseCategory.EMERGENCY
        assert data["is_emergency"] is True
        assert data["citations"] == []

    def test_convenience_chat_endpoint_alias(
        self, synthetic_trusted_service: HealthcareNavigationService
    ) -> None:
        """POST /chat functions as an exact alias to POST /api/v1/chat."""
        app = create_app(service=synthetic_trusted_service)
        client = TestClient(app)

        payload = {
            "message": "Severe snake bite on foot bleeding heavily",
            "language": "en",
        }
        response = client.post("/chat", json=payload)
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["category"] == ResponseCategory.EMERGENCY
        assert data["is_emergency"] is True


# ==============================================================================
# Valid Navigation Chat Endpoint Tests
# ==============================================================================


class TestChatEndpointValidNavigation:
    """Tests for successful grounded navigation with verified source citations."""

    def test_valid_navigation_request_with_citations(self, test_client: TestClient) -> None:
        """Valid query retrieves evidence and returns grounded NavigationResponse."""
        payload = {
            "message": "What maternal and child health routine immunization services are available?",
            "language": "en",
            "correlation_id": "test_nav_001",
        }
        response = test_client.post("/api/v1/chat", json=payload)
        assert response.status_code == status.HTTP_200_OK

        data = response.json()
        assert data["category"] == ResponseCategory.NORMAL
        assert data["is_emergency"] is False
        assert data["is_grounded"] is True
        assert data["correlation_id"] == "test_nav_001"
        assert len(data["citations"]) >= 1

        citation = data["citations"][0]
        assert citation["document_id"] == "doc_prod_guidelines"
        assert "Indian Public Health Standards" in citation["document_title"]
        assert citation["is_official_document"] is True
        assert citation["is_verified"] is True
        assert (
            citation["verification_source"]
            == "Ministry of Health and Family Welfare (MoHFW), Government of India"
        )

    def test_valid_navigation_multilingual_hindi(
        self, synthetic_production_registry: DocumentRegistry
    ) -> None:
        """Valid query in Hindi against Hindi-indexed content returns NavigationResponse."""
        hi_chunk = DocumentChunk(
            chunk_id="chunk_hi_01",
            document_id="doc_prod_guidelines",
            document_title="Indian Public Health Standards (IPHS) 2022 Guidelines for Sub-Health Centres",
            source_url="https://nhsrcindia.org/sites/default/files/SHC-HWC_IPHS_2022.pdf",
            page_number=1,
            chunk_index=0,
            text="उप-स्वास्थ्य केंद्र मातृ आणि बाल आरोग्य सेवा तसेच नियमित लसीकरण पुरवते.",
            is_official_document=True,
            is_verified=True,
            is_indexed=True,
        )
        retriever = BM25Retriever(
            chunks=[hi_chunk],
            document_registry=synthetic_production_registry,
            allow_unverified_dev_chunks=False,
            offline_evaluation_mode=False,
        )
        provider = MockLLMProvider(
            default_response="उप-स्वास्थ्य केंद्रामध्ये मातृ आणि बाल आरोग्य सेवा उपलब्ध आहेत [Passage 1].",
        )
        service = HealthcareNavigationService(
            retriever=retriever,
            document_registry=synthetic_production_registry,
            provider=provider,
        )
        app = create_app(service=service)
        client = TestClient(app)

        payload = {
            "message": "उप-स्वास्थ्य केंद्र मातृ आरोग्य आणि लसीकरण सेवा काय आहेत?",
            "language": "hi",
        }
        response = client.post("/api/v1/chat", json=payload)
        assert response.status_code == status.HTTP_200_OK

        data = response.json()
        assert data["category"] == ResponseCategory.NORMAL
        assert data["language"] == SupportedLanguage.HI
        assert len(data["citations"]) == 1


# ==============================================================================
# Abstention and Out-of-Scope Tests
# ==============================================================================


class TestChatEndpointAbstention:
    """Tests confirming safe abstention on insufficient or untrusted evidence."""

    def test_unindexed_document_manifest_produces_abstention(
        self, default_manifest_client: TestClient
    ) -> None:
        """The unindexed IPHS document manifest safely returns AbstentionResponse."""
        payload = {
            "message": "What are the infrastructure requirements for Sub-Health Centres?",
            "language": "en",
        }
        response = default_manifest_client.post("/api/v1/chat", json=payload)
        assert response.status_code == status.HTTP_200_OK

        data = response.json()
        assert data["category"] == ResponseCategory.ABSTENTION
        assert data["is_emergency"] is False
        assert data["is_grounded"] is False
        assert data["citations"] == []
        assert "abstention_reason" in data

    def test_clinical_prescription_request_abstains(self, test_client: TestClient) -> None:
        """Requests for clinical diagnosis or prescription safely abstain."""
        payload = {
            "message": "Diagnose my rash and prescribe antibiotic tablets for this infection",
            "language": "en",
        }
        response = test_client.post("/api/v1/chat", json=payload)
        assert response.status_code == status.HTTP_200_OK

        data = response.json()
        assert data["category"] == ResponseCategory.ABSTENTION
        assert data["is_emergency"] is False
        assert data["is_grounded"] is False
        assert data["citations"] == []
        assert "clinical diagnosis" in data["abstention_reason"].lower()

    def test_out_of_scope_tertiary_surgery_abstains(self, test_client: TestClient) -> None:
        """Requests for complex tertiary surgical procedures safely abstain."""
        payload = {
            "message": "What is the price and cost of open heart surgery and kidney transplant in a private clinic?",
            "language": "en",
        }
        response = test_client.post("/api/v1/chat", json=payload)
        assert response.status_code == status.HTTP_200_OK

        data = response.json()
        assert data["category"] == ResponseCategory.ABSTENTION
        assert data["is_emergency"] is False
        assert data["citations"] == []
        assert "outside the primary healthcare scope" in data["abstention_reason"].lower()

    def test_insufficient_evidence_abstains(self, test_client: TestClient) -> None:
        """Non-emergency query with no matching evidence returns structured abstention."""
        payload = {
            "message": "Explain the nuclear reactor coolant radiation shielding protocols",
            "language": "en",
        }
        response = test_client.post("/api/v1/chat", json=payload)
        assert response.status_code == status.HTTP_200_OK

        data = response.json()
        assert data["category"] == ResponseCategory.ABSTENTION
        assert data["is_emergency"] is False
        assert data["is_grounded"] is False
        assert data["citations"] == []


# ==============================================================================
# Request Schema Validation Tests (HTTP 422)
# ==============================================================================


class TestChatEndpointValidation:
    """Tests confirming malformed payloads produce consistent HTTP 422 errors."""

    def test_empty_message_rejected(self, test_client: TestClient) -> None:
        """Empty string message produces HTTP 422."""
        response = test_client.post("/api/v1/chat", json={"message": "", "language": "en"})
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
        data = response.json()
        assert data["error_type"] == "request_validation_error"

    def test_whitespace_only_message_rejected(self, test_client: TestClient) -> None:
        """Whitespace-only message produces HTTP 422."""
        response = test_client.post("/api/v1/chat", json={"message": "   \n\t  ", "language": "en"})
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

    def test_message_exceeding_max_length_rejected(self, test_client: TestClient) -> None:
        """Message exceeding 2000 characters produces HTTP 422."""
        oversized = "a" * 2001
        response = test_client.post("/api/v1/chat", json={"message": oversized, "language": "en"})
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

    def test_unsupported_language_rejected(self, test_client: TestClient) -> None:
        """Unsupported language code produces HTTP 422."""
        response = test_client.post("/api/v1/chat", json={"message": "Hello", "language": "es"})
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

    def test_invalid_correlation_id_rejected(self, test_client: TestClient) -> None:
        """Correlation ID containing spaces or illegal characters produces HTTP 422."""
        response = test_client.post(
            "/api/v1/chat",
            json={"message": "Hello", "language": "en", "correlation_id": "invalid id with spaces"},
        )
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

    def test_extra_forbidden_fields_rejected(self, test_client: TestClient) -> None:
        """Payload with undeclared extra fields produces HTTP 422."""
        response = test_client.post(
            "/api/v1/chat",
            json={"message": "Hello", "language": "en", "extra_injected_field": "exploit"},
        )
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

    def test_missing_required_message_rejected(self, test_client: TestClient) -> None:
        """Payload without required 'message' field produces HTTP 422."""
        response = test_client.post("/api/v1/chat", json={"language": "en"})
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

    def test_malformed_json_body_rejected(self, test_client: TestClient) -> None:
        """Non-JSON string body produces HTTP 422."""
        response = test_client.post(
            "/api/v1/chat",
            content="not a valid json string",
            headers={"Content-Type": "application/json"},
        )
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY


# ==============================================================================
# Unexpected Server Error Handling Tests (HTTP 500)
# ==============================================================================


class TestChatEndpointUnexpectedErrorHandling:
    """Tests confirming unexpected exceptions are caught and sanitized."""

    def test_unexpected_service_exception_returns_safe_500(self) -> None:
        """Service exception produces HTTP 500 without leaking credentials or tracebacks."""
        mock_service = MagicMock(spec=HealthcareNavigationService)
        # Simulate unexpected exception containing raw sensitive token
        mock_service.navigate.side_effect = RuntimeError(
            "Unexpected database crash with bearer token AIzaSyD9876543210SecretToken"
        )

        app = create_app(service=mock_service)
        client = TestClient(app, raise_server_exceptions=False)

        payload = {"message": "General navigation query", "language": "en"}
        response = client.post("/api/v1/chat", json=payload)
        assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR

        data = response.json()
        assert data["error_type"] == "internal_server_error"
        assert "An unexpected error occurred" in data["detail"]

        # Critical: Verify sensitive token and raw exception are never exposed in response
        raw_response_text = response.text
        assert "AIzaSyD9876543210SecretToken" not in raw_response_text
        assert "RuntimeError" not in raw_response_text
        assert "Traceback" not in raw_response_text
        assert "database crash" not in raw_response_text.lower()


# ==============================================================================
# Dependency Injection and State Wiring Tests
# ==============================================================================


class TestDependencyInjectionAndWiring:
    """Tests confirming dependency injection override and state persistence."""

    def test_dependency_override_in_test(
        self, synthetic_trusted_service: HealthcareNavigationService
    ) -> None:
        """get_navigation_service dependency can be overridden in testing."""
        app = create_app()

        # Override dependency
        app.dependency_overrides[get_navigation_service] = lambda: synthetic_trusted_service
        client = TestClient(app)

        payload = {
            "message": "What maternal and child health routine immunization services are available?",
            "language": "en",
        }
        response = client.post("/api/v1/chat", json=payload)
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["category"] == ResponseCategory.NORMAL
        assert len(data["citations"]) >= 1

    def test_default_app_initializes_with_mock_provider(self) -> None:
        """create_app() without arguments defaults to safe offline mock service."""
        app = create_app()
        assert isinstance(app.state.service, HealthcareNavigationService)
        assert type(app.state.service.provider).__name__ == "MockLLMProvider"

    def test_health_endpoint_gemini_provider_mode(
        self, synthetic_production_registry: DocumentRegistry
    ) -> None:
        """Health endpoint reflects gemini provider and live mode when configured."""
        from app.synthesis.llm_provider import LLMProvider, LLMResponse

        class GeminiProvider(LLMProvider):
            @property
            def provider_name(self) -> str:
                return "gemini-test"

            @property
            def is_live_provider(self) -> bool:
                return True

            def generate(self, prompt: Any, config: Any = None) -> LLMResponse:
                raise NotImplementedError()

        service = HealthcareNavigationService(
            document_registry=synthetic_production_registry,
            provider=GeminiProvider(),
        )
        app = create_app(service=service)
        client = TestClient(app)

        response = client.get("/health")
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["provider"] == "gemini"
        assert data["environment"] == "live"

    def test_get_navigation_service_fallback(self) -> None:
        """get_navigation_service creates and attaches a service if state.service is None."""
        mock_request = MagicMock()
        mock_request.app.state.service = None

        service = get_navigation_service(mock_request)
        assert isinstance(service, HealthcareNavigationService)
        assert mock_request.app.state.service is service


# ==============================================================================
# Production Document Indexing End-to-End Tests
# ==============================================================================


class TestProductionIndexingEndpoints:
    """End-to-end tests for production document indexing over official IPHS guidelines."""

    def test_production_health_endpoint_reports_two_indexed_documents(
        self, production_client: TestClient
    ) -> None:
        """Production service reports all eight official guidelines and schemes as fully indexed."""
        response = production_client.get("/api/v1/health")
        assert response.status_code == status.HTTP_200_OK

        data = response.json()
        assert data["status"] == "healthy"
        assert data["total_documents"] == 8
        assert data["indexed_documents"] == 8
        assert data["provider"] == "mock"
        assert data["environment"] == "offline"

    def test_production_chat_shc_guidelines_answerable(self, production_client: TestClient) -> None:
        """Answerable query on SHC-HWC services retrieves authentic evidence with valid citation."""
        payload = {
            "message": "What immunization services are available at Sub-Health Centres?",
            "language": "en",
        }
        response = production_client.post("/api/v1/chat", json=payload)
        assert response.status_code == status.HTTP_200_OK

        data = response.json()
        assert data["category"] == ResponseCategory.NORMAL
        assert data["is_emergency"] is False
        assert data["is_grounded"] is True
        assert len(data["citations"]) >= 1

        citation = data["citations"][0]
        assert citation["document_id"] == "iphs_2022_shc_hwc_uhwc"
        assert "Sub-Health Centres" in citation["document_title"]
        assert citation["is_official_document"] is True
        assert citation["is_verified"] is True
        assert citation["verification_source"] is not None
        assert "NHSRC" in citation["verification_source"]

    def test_production_chat_phc_population_norms_answerable(
        self, production_client: TestClient
    ) -> None:
        """Answerable query on PHC population norms retrieves authentic Volume-III evidence."""
        payload = {
            "message": "What are the population coverage norms for a Primary Health Centre in hilly and tribal areas?",
            "language": "en",
        }
        response = production_client.post("/api/v1/chat", json=payload)
        assert response.status_code == status.HTTP_200_OK

        data = response.json()
        assert data["category"] == ResponseCategory.NORMAL
        assert data["is_emergency"] is False
        assert data["is_grounded"] is True
        assert len(data["citations"]) >= 1

        citation = data["citations"][0]
        assert citation["document_id"] == "iphs_2022_phc_uphc"
        assert "Primary Health Centres" in citation["document_title"]
        assert citation["is_official_document"] is True
        assert citation["is_verified"] is True
        assert citation["verification_source"] is not None
        assert "NHSRC" in citation["verification_source"]

    def test_production_chat_emergency_query_bypasses_retrieval(
        self, production_client: TestClient
    ) -> None:
        """Emergency query still immediately short-circuits before retrieval and LLM."""
        payload = {
            "message": "Patient is experiencing severe chest pain and cannot breathe",
            "language": "en",
        }
        response = production_client.post("/api/v1/chat", json=payload)
        assert response.status_code == status.HTTP_200_OK

        data = response.json()
        assert data["category"] == ResponseCategory.EMERGENCY
        assert data["is_emergency"] is True
        assert data["is_grounded"] is False
        assert data["citations"] == []
        assert data["emergency_contacts"] == []

    def test_production_chat_out_of_scope_abstains(self, production_client: TestClient) -> None:
        """Out-of-scope tertiary surgery query returns principled abstention."""
        payload = {
            "message": "What are the private hospital charges for open heart bypass surgery?",
            "language": "en",
        }
        response = production_client.post("/api/v1/chat", json=payload)
        assert response.status_code == status.HTTP_200_OK

        data = response.json()
        assert data["category"] == ResponseCategory.ABSTENTION
        assert data["is_emergency"] is False
        assert data["is_grounded"] is False
        assert data["citations"] == []

    def test_production_chat_chc_guidelines_answerable(self, production_client: TestClient) -> None:
        """Answerable query on CHC services retrieves authentic evidence with valid citation."""
        payload = {
            "message": "What are the population norms and bed capacity for a Community Health Centre?",
            "language": "en",
        }
        response = production_client.post("/api/v1/chat", json=payload)
        assert response.status_code == status.HTTP_200_OK

        data = response.json()
        assert data["category"] == ResponseCategory.NORMAL
        assert data["is_emergency"] is False
        assert data["is_grounded"] is True
        assert len(data["citations"]) >= 1

        citation = data["citations"][0]
        assert citation["document_id"] == "iphs_2022_chc_uchc"
        assert "Community Health Centres" in citation["document_title"]
        assert citation["is_official_document"] is True
        assert citation["is_verified"] is True

    def test_production_chat_sdh_dh_guidelines_answerable(
        self, production_client: TestClient
    ) -> None:
        """Answerable query on District Hospital services retrieves authentic evidence with valid citation."""
        payload = {
            "message": "What is the recommended hospital bed ratio per population for District Hospitals?",
            "language": "en",
        }
        response = production_client.post("/api/v1/chat", json=payload)
        assert response.status_code == status.HTTP_200_OK

        data = response.json()
        assert data["category"] == ResponseCategory.NORMAL
        assert data["is_emergency"] is False
        assert data["is_grounded"] is True
        assert len(data["citations"]) >= 1

        citation = data["citations"][0]
        assert citation["document_id"] == "iphs_2022_sdh_dh"
        assert "District Hospitals" in citation["document_title"]
        assert citation["is_official_document"] is True
        assert citation["is_verified"] is True

    def test_production_chat_pmjay_guidelines_answerable(
        self, production_client: TestClient
    ) -> None:
        """Answerable query on PM-JAY eligibility retrieves authentic evidence with valid citation."""
        payload = {
            "message": "What are the deprivation criteria D1 to D5 for rural households under Ayushman Bharat PM-JAY?",
            "language": "en",
        }
        response = production_client.post("/api/v1/chat", json=payload)
        assert response.status_code == status.HTTP_200_OK

        data = response.json()
        assert data["category"] == ResponseCategory.NORMAL
        assert data["is_emergency"] is False
        assert data["is_grounded"] is True
        assert len(data["citations"]) >= 1

        doc_ids = {c["document_id"] for c in data["citations"]}
        assert "pmjay_operational_guidelines" in doc_ids

    def test_production_chat_mjpjay_guidelines_answerable(
        self, production_client: TestClient
    ) -> None:
        """Answerable query on Maharashtra MJPJAY retrieves authentic evidence with valid citation."""
        payload = {
            "message": "What are the toll-free helpline numbers for Mahatma Jyotirao Phule Jan Arogya Yojana in Maharashtra?",
            "language": "en",
        }
        response = production_client.post("/api/v1/chat", json=payload)
        assert response.status_code == status.HTTP_200_OK

        data = response.json()
        assert data["category"] == ResponseCategory.NORMAL
        assert data["is_emergency"] is False
        assert data["is_grounded"] is True
        assert len(data["citations"]) >= 1

        doc_ids = {c["document_id"] for c in data["citations"]}
        assert "mjpjay_integrated_guidelines" in doc_ids

    def test_production_chat_pmam_guidelines_answerable(
        self, production_client: TestClient
    ) -> None:
        """Answerable query on PMAM hospital helpdesk role retrieves authentic evidence with valid citation."""
        payload = {
            "message": "What are the duties of a Pradhan Mantri Arogya Mitra at an empanelled hospital?",
            "language": "en",
        }
        response = production_client.post("/api/v1/chat", json=payload)
        assert response.status_code == status.HTTP_200_OK

        data = response.json()
        assert data["category"] == ResponseCategory.NORMAL
        assert data["is_emergency"] is False
        assert data["is_grounded"] is True
        assert len(data["citations"]) >= 1

        doc_ids = {c["document_id"] for c in data["citations"]}
        assert "pmjay_pmam_guidelines" in doc_ids

    def test_production_chat_excluded_table_pages_not_in_index(self) -> None:
        """Verify that unreliable table chunks from PHC, CHC, SDH-DH, and PM-JAY pages are excluded."""
        app = create_app(load_production_index=True)
        nav_service: HealthcareNavigationService = app.state.service

        # Total chunks: 497 (SHC-HWC) + 497 (PHC) + 618 (CHC) + 826 (SDH-DH) + 354 (PM-JAY) + 36 (PMAM) + 26 (MJPJAY) + 15 (GR) = 2869
        assert nav_service.retriever.indexed_chunk_count == 2869

        for chunk in nav_service.retriever._indexed_chunks:
            if chunk.document_id == "iphs_2022_phc_uphc":
                assert chunk.page_number not in (51, 94, 95), (
                    f"Chunk '{chunk.chunk_id}' from excluded page {chunk.page_number} found in production index!"
                )
            elif chunk.document_id == "iphs_2022_chc_uchc":
                assert chunk.page_number not in range(100, 113)
                assert chunk.page_number not in (116, 117, 118)
                assert chunk.page_number not in range(127, 149)
            elif chunk.document_id == "iphs_2022_sdh_dh":
                assert chunk.page_number not in range(106, 144)
                assert chunk.page_number not in range(151, 159)
                assert chunk.page_number not in range(176, 202)
            elif chunk.document_id == "pmjay_operational_guidelines":
                assert chunk.page_number not in range(13, 17)
                assert chunk.page_number not in range(81, 97)
