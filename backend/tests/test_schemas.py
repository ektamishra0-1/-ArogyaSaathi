"""Unit tests for ArogyaSaathi request and response schemas.

Tests verify strict input bounds, forbidden extra fields (anti-PII injection),
multilingual language support, deterministic emergency status representation,
and citation verification constraints using synthetic data only.
"""

import pytest
from pydantic import TypeAdapter, ValidationError

from app.schemas.requests import HealthcareQueryRequest, SupportedLanguage
from app.schemas.responses import (
    AbstentionResponse,
    ArogyaResponse,
    EmergencyContactInfo,
    EmergencyResponse,
    NavigationResponse,
    ResponseCategory,
    SourceCitation,
)


class TestHealthcareQueryRequest:
    """Tests for HealthcareQueryRequest validation and boundaries."""

    def test_valid_request_minimal(self) -> None:
        """A valid message and language should parse successfully."""
        req = HealthcareQueryRequest(
            message="How do I enroll in Mahatma Jyotirao Phule Jan Arogya Yojana?",
            language=SupportedLanguage.EN,
        )
        assert req.message == "How do I enroll in Mahatma Jyotirao Phule Jan Arogya Yojana?"
        assert req.language == SupportedLanguage.EN
        assert req.correlation_id is None

    def test_valid_request_with_correlation_id(self) -> None:
        """A valid pseudonymous correlation identifier should be accepted."""
        req = HealthcareQueryRequest(
            message="राशन कार्डद्वारे मोफत उपचार कसे मिळतील?",
            language=SupportedLanguage.MR,
            correlation_id="test-run-session-001",
        )
        assert req.language == SupportedLanguage.MR
        assert req.correlation_id == "test-run-session-001"

    @pytest.mark.parametrize(
        "lang_input, expected_enum",
        [
            ("en", SupportedLanguage.EN),
            ("EN", SupportedLanguage.EN),
            ("English", SupportedLanguage.EN),
            ("hi", SupportedLanguage.HI),
            ("Hindi", SupportedLanguage.HI),
            ("mr", SupportedLanguage.MR),
            ("Marathi", SupportedLanguage.MR),
        ],
    )
    def test_supported_languages_accepted(
        self, lang_input: str, expected_enum: SupportedLanguage
    ) -> None:
        """Supported languages (English, Hindi, Marathi) and common variants must be accepted."""
        req = HealthcareQueryRequest(
            message="Test query message",
            language=lang_input,
        )
        assert req.language == expected_enum

    @pytest.mark.parametrize("unsupported_lang", ["fr", "es", "de", "zh", "invalid", ""])
    def test_unsupported_languages_rejected(self, unsupported_lang: str) -> None:
        """Languages outside English, Hindi, and Marathi must be rejected."""
        with pytest.raises(ValidationError) as exc_info:
            HealthcareQueryRequest(
                message="Test query message",
                language=unsupported_lang,
            )
        assert "language" in str(exc_info.value)

    @pytest.mark.parametrize(
        "invalid_message",
        [
            "",
            "   ",
            "\t\n  \r\n",
        ],
    )
    def test_empty_and_whitespace_only_messages_rejected(self, invalid_message: str) -> None:
        """Empty or purely whitespace queries must be rejected."""
        with pytest.raises(ValidationError) as exc_info:
            HealthcareQueryRequest(
                message=invalid_message,
                language=SupportedLanguage.EN,
            )
        assert "Message cannot be empty or contain only whitespace" in str(exc_info.value)

    def test_overlong_messages_rejected(self) -> None:
        """Queries exceeding maximum character boundary (2000 characters) must be rejected."""
        overlong_message = "A" * 2001
        with pytest.raises(ValidationError) as exc_info:
            HealthcareQueryRequest(
                message=overlong_message,
                language=SupportedLanguage.EN,
            )
        assert "String should have at most 2000 characters" in str(exc_info.value)

    def test_maximum_allowed_length_message_accepted(self) -> None:
        """Message exactly at maximum boundary should be valid."""
        max_message = "A" * 2000
        req = HealthcareQueryRequest(
            message=max_message,
            language=SupportedLanguage.EN,
        )
        assert len(req.message) == 2000

    def test_unexpected_fields_rejected(self) -> None:
        """Extra fields, especially PII (e.g. name, Aadhaar), must be strictly rejected."""
        with pytest.raises(ValidationError) as exc_info:
            HealthcareQueryRequest.model_validate(
                {
                    "message": "Valid query message",
                    "language": "en",
                    "user_name": "Test User",
                    "aadhaar_number": "123456789012",
                }
            )
        err_msg = str(exc_info.value)
        assert "Extra inputs are not permitted" in err_msg
        assert "user_name" in err_msg
        assert "aadhaar_number" in err_msg

    def test_non_string_message_rejected(self) -> None:
        """Non-string message types must be rejected."""
        with pytest.raises(ValidationError) as exc_info:
            HealthcareQueryRequest(
                message=12345,
                language=SupportedLanguage.EN,
            )
        assert "Message must be a string" in str(exc_info.value)

    def test_explicit_none_correlation_id(self) -> None:
        """Explicitly providing None as correlation_id should remain None."""
        req = HealthcareQueryRequest(
            message="Valid query",
            language=SupportedLanguage.EN,
            correlation_id=None,
        )
        assert req.correlation_id is None

    def test_invalid_correlation_id_rejected(self) -> None:
        """Malicious or ill-formed correlation IDs containing spaces or special symbols are rejected."""
        with pytest.raises(ValidationError) as exc_info:
            HealthcareQueryRequest(
                message="Valid query",
                language=SupportedLanguage.EN,
                correlation_id="invalid id with spaces & symbols!",
            )
        assert "Correlation ID must be an alphanumeric string" in str(exc_info.value)


class TestSourceCitation:
    """Tests for SourceCitation validation and verification invariants."""

    def test_minimal_citation_defaults(self) -> None:
        """A citation with only required title defaults to unverified and non-official."""
        citation = SourceCitation(document_title="MJPJAY Operational Guidelines 2024")
        assert citation.document_title == "MJPJAY Operational Guidelines 2024"
        assert citation.document_id is None
        assert citation.section_or_page is None
        assert citation.source_url is None
        assert citation.excerpt is None
        assert citation.is_official_document is False
        assert citation.is_verified is False
        assert citation.verification_source is None

    def test_full_verified_citation(self) -> None:
        """A fully specified verified citation must include verification authority."""
        citation = SourceCitation(
            document_title="PMJAY Health Benefit Packages 2.2",
            document_id="DOC-PMJAY-HBP-2.2",
            section_or_page="Section 4, Page 12",
            source_url="https://example.gov.in/pmjay/guidelines",
            excerpt="Synthetic test excerpt regarding secondary hospitalization coverage.",
            is_official_document=True,
            is_verified=True,
            verification_source="State Health Assurance Society, Maharashtra",
        )
        assert citation.is_verified is True
        assert citation.verification_source == "State Health Assurance Society, Maharashtra"

    def test_verified_citation_without_source_rejected(self) -> None:
        """A citation claiming is_verified=True must provide a verification_source."""
        with pytest.raises(ValidationError) as exc_info:
            SourceCitation(
                document_title="Unverified Document Claiming Verification",
                is_verified=True,
                verification_source=None,
            )
        assert (
            "A citation cannot be marked as verified without specifying 'verification_source'"
            in str(exc_info.value)
        )

    def test_extra_fields_rejected_in_citation(self) -> None:
        """Unexpected fields on citations must be rejected."""
        with pytest.raises(ValidationError) as exc_info:
            SourceCitation.model_validate(
                {
                    "document_title": "Guidelines",
                    "unauthorized_field": "data",
                }
            )
        assert "Extra inputs are not permitted" in str(exc_info.value)


class TestResponseSchemas:
    """Tests for specialized and polymorphic response schemas."""

    def test_navigation_response_structure(self) -> None:
        """NavigationResponse models standard grounded guidance with citations."""
        citation = SourceCitation(
            document_title="MJPJAY Citizen Charter",
            is_official_document=True,
            is_verified=True,
            verification_source="Government of Maharashtra Health Dept",
        )
        resp = NavigationResponse(
            response_text="Yellow and Orange ration card holders in Maharashtra are eligible for MJPJAY coverage.",
            language=SupportedLanguage.EN,
            citations=[citation],
        )
        assert resp.category == ResponseCategory.NORMAL
        assert resp.is_emergency is False
        assert resp.is_grounded is True
        assert len(resp.citations) == 1
        assert resp.citations[0].document_title == "MJPJAY Citizen Charter"

    def test_emergency_response_structure(self) -> None:
        """EmergencyResponse must explicitly indicate emergency and provide verified contacts."""
        contact = EmergencyContactInfo(
            name="Maharashtra Emergency Ambulance",
            number="108",
            description="Toll-free 24/7 emergency medical ambulance service.",
            is_verified_authority=True,
            verification_basis="Government of Maharashtra Public Health Department Directory",
        )
        resp = EmergencyResponse(
            response_text="Emergency condition indicated. Please call emergency services immediately.",
            language=SupportedLanguage.EN,
            emergency_contacts=[contact],
        )
        assert resp.category == ResponseCategory.EMERGENCY
        assert resp.is_emergency is True
        assert resp.is_grounded is False
        assert len(resp.emergency_contacts) == 1
        assert resp.emergency_contacts[0].number == "108"
        assert resp.emergency_contacts[0].is_verified_authority is True
        assert (
            resp.emergency_contacts[0].verification_basis
            == "Government of Maharashtra Public Health Department Directory"
        )

    def test_emergency_contact_requires_verification_basis(self) -> None:
        """EmergencyContactInfo cannot claim is_verified_authority=True without verification_basis."""
        with pytest.raises(ValidationError, match="must specify an explicit 'verification_basis'"):
            EmergencyContactInfo(
                name="Ambulance",
                number="108",
                is_verified_authority=True,
            )

        with pytest.raises(ValidationError, match="must specify an explicit 'verification_basis'"):
            EmergencyContactInfo(
                name="Ambulance",
                number="108",
                is_verified_authority=True,
                verification_basis="   ",
            )

    def test_emergency_contact_unverified_cannot_have_verification_basis(self) -> None:
        """EmergencyContactInfo cannot possess verification_basis if is_verified_authority is False."""
        with pytest.raises(ValidationError, match="cannot possess a 'verification_basis'"):
            EmergencyContactInfo(
                name="Ambulance",
                number="108",
                is_verified_authority=False,
                verification_basis="Some Registry",
            )

    def test_emergency_response_rejects_unverified_contacts(self) -> None:
        """EmergencyResponse must reject any emergency contact where is_verified_authority is False."""
        unverified_contact = EmergencyContactInfo(
            name="Unverified Helpline",
            number="108",
            is_verified_authority=False,
        )
        with pytest.raises(ValidationError, match="is not verified"):
            EmergencyResponse(
                response_text="Emergency condition indicated.",
                language=SupportedLanguage.EN,
                emergency_contacts=[unverified_contact],
            )

    def test_emergency_response_rejects_citations(self) -> None:
        """EmergencyResponse must reject any attached citations or retrieved evidence."""
        citation = SourceCitation(
            document_title="IPHS Guidelines",
            is_official_document=True,
            is_verified=True,
            verification_source="NHSRC",
        )
        with pytest.raises(ValidationError, match="must not contain retrieved document citations"):
            EmergencyResponse(
                response_text="Emergency condition indicated.",
                language=SupportedLanguage.EN,
                citations=[citation],
            )

        # Empty citations list is accepted
        resp = EmergencyResponse(
            response_text="Emergency condition indicated.",
            language=SupportedLanguage.EN,
            citations=[],
        )
        assert resp.citations == []

    def test_emergency_response_rejects_contact_missing_verification_metadata(self) -> None:
        """EmergencyResponse must reject any contact where verification_basis is empty or missing."""
        payload = {
            "response_text": "Emergency condition indicated.",
            "language": SupportedLanguage.EN,
            "emergency_contacts": [
                {
                    "name": "Ambulance",
                    "number": "108",
                    "is_verified_authority": True,
                }
            ],
        }
        with pytest.raises(ValidationError, match="must specify an explicit 'verification_basis'"):
            EmergencyResponse.model_validate(payload)

    def test_abstention_response_default_helpline_is_none(self) -> None:
        """AbstentionResponse must not default to any unverified phone numbers."""
        resp = AbstentionResponse(
            response_text="I do not have verified official information.",
            language=SupportedLanguage.EN,
            abstention_reason="Insufficient evidence.",
        )
        assert resp.suggested_helpline is None

    def test_abstention_response_structure(self) -> None:
        """AbstentionResponse models safe refusal when evidence is absent."""
        resp = AbstentionResponse(
            response_text="I do not have verified official government information regarding this specific question.",
            language=SupportedLanguage.HI,
            abstention_reason="Query asks for clinical medicine dosage which is strictly prohibited.",
            suggested_helpline="104",
        )
        assert resp.category == ResponseCategory.ABSTENTION
        assert resp.is_emergency is False
        assert resp.is_grounded is False
        assert (
            resp.abstention_reason
            == "Query asks for clinical medicine dosage which is strictly prohibited."
        )
        assert resp.suggested_helpline == "104"

    def test_polymorphic_arogya_response_parsing(self) -> None:
        """ArogyaResponse discriminated union must deserialize into exact response subtypes."""
        adapter: TypeAdapter[ArogyaResponse] = TypeAdapter(ArogyaResponse)  # type: ignore[arg-type]

        # 1. Deserialize Navigation payload
        nav_payload = {
            "category": "normal",
            "response_text": "Grounded scheme details.",
            "language": "mr",
            "is_emergency": False,
            "is_grounded": True,
            "citations": [],
        }
        nav_obj = adapter.validate_python(nav_payload)
        assert isinstance(nav_obj, NavigationResponse)
        assert nav_obj.category == ResponseCategory.NORMAL

        # 2. Deserialize Emergency payload
        emerg_payload = {
            "category": "emergency",
            "response_text": "Emergency assistance is needed.",
            "language": "hi",
            "is_emergency": True,
            "is_grounded": False,
            "emergency_contacts": [
                {
                    "name": "Ambulance",
                    "number": "108",
                    "is_verified_authority": True,
                    "verification_basis": "National Health Mission Maharashtra Directory",
                }
            ],
        }
        emerg_obj = adapter.validate_python(emerg_payload)
        assert isinstance(emerg_obj, EmergencyResponse)
        assert emerg_obj.is_emergency is True

        # 3. Deserialize Abstention payload
        abst_payload = {
            "category": "abstention",
            "response_text": "Cannot answer from verified documents.",
            "language": "en",
            "is_emergency": False,
            "is_grounded": False,
            "abstention_reason": "Insufficient verified document corpus.",
            "suggested_helpline": "104",
        }
        abst_obj = adapter.validate_python(abst_payload)
        assert isinstance(abst_obj, AbstentionResponse)
        assert abst_obj.abstention_reason == "Insufficient verified document corpus."
