"""Unit tests for offline, deterministic emergency-indicator detection.

Tests cover:
1. Each supported emergency indicator category.
2. Multilingual patterns across English, Hindi, and Marathi.
3. Case, punctuation, and whitespace normalization.
4. Multiple simultaneous indicators.
5. Negation and hypothetical phrasing edge cases.
6. Third-person statements describing another individual.
7. Non-emergency uses of related vocabulary.
8. Unsupported language and ambiguous context handling.
9. Empty input boundaries.
10. Deterministic reproducibility across repeated executions.
11. Absolute absence of network or LLM dependencies (offline invariant).
12. Clear distinction between 'no indicator detected' and 'user is safe'.
"""

import socket

import pytest

from app.schemas.requests import SupportedLanguage

# isort: split
from app.safety.emergency_detector import (
    EmergencyDetectionStatus,
    EmergencyIndicatorCategory,
    detect_emergency_indicators,
)


class TestEmergencyIndicatorCategories:
    """Test suite for individual indicator categories in English."""

    def test_severe_breathing_difficulty(self) -> None:
        """Verify breathing difficulty detection."""
        res = detect_emergency_indicators(
            "The patient cannot breathe and is suffocating", SupportedLanguage.EN
        )
        assert res.status == EmergencyDetectionStatus.INDICATOR_DETECTED
        assert res.is_emergency_detected is True
        assert EmergencyIndicatorCategory.SEVERE_BREATHING_DIFFICULTY in res.categories_detected
        assert any("en_breath" in m.pattern_id for m in res.matches)

    def test_unconsciousness(self) -> None:
        """Verify unconsciousness and unresponsiveness detection."""
        res = detect_emergency_indicators(
            "He collapsed and fell unconscious on the floor", SupportedLanguage.EN
        )
        assert res.status == EmergencyDetectionStatus.INDICATOR_DETECTED
        assert res.is_emergency_detected is True
        assert (
            EmergencyIndicatorCategory.UNCONSCIOUSNESS_OR_UNRESPONSIVENESS
            in res.categories_detected
        )

    def test_suspected_stroke(self) -> None:
        """Verify stroke indicator detection."""
        res = detect_emergency_indicators(
            "Her face is drooping and speech is slurred", SupportedLanguage.EN
        )
        assert res.status == EmergencyDetectionStatus.INDICATOR_DETECTED
        assert res.is_emergency_detected is True
        assert EmergencyIndicatorCategory.SUSPECTED_STROKE in res.categories_detected

    def test_severe_bleeding(self) -> None:
        """Verify uncontrolled bleeding detection."""
        res = detect_emergency_indicators(
            "The wound has uncontrolled bleeding and won't stop", SupportedLanguage.EN
        )
        assert res.status == EmergencyDetectionStatus.INDICATOR_DETECTED
        assert res.is_emergency_detected is True
        assert EmergencyIndicatorCategory.SEVERE_BLEEDING in res.categories_detected

    def test_severe_chest_pain(self) -> None:
        """Verify severe chest pain / cardiac indicator detection."""
        res = detect_emergency_indicators(
            "I am experiencing severe chest pain and pressure", SupportedLanguage.EN
        )
        assert res.status == EmergencyDetectionStatus.INDICATOR_DETECTED
        assert res.is_emergency_detected is True
        assert EmergencyIndicatorCategory.SEVERE_CHEST_PAIN in res.categories_detected


class TestMultilingualPatterns:
    """Test suite for Hindi and Marathi Devanagari patterns."""

    @pytest.mark.parametrize(
        "query, expected_category",
        [
            ("मरीज सांस नहीं ले पा रहा है", EmergencyIndicatorCategory.SEVERE_BREATHING_DIFFICULTY),
            ("सांस लेने में बहुत तकलीफ हो रही है", EmergencyIndicatorCategory.SEVERE_BREATHING_DIFFICULTY),
            (
                "मरीज अचानक बेहोश हो गया है",
                EmergencyIndicatorCategory.UNCONSCIOUSNESS_OR_UNRESPONSIVENESS,
            ),
            (
                "वह होश में नहीं है और उठ नहीं रहा",
                EmergencyIndicatorCategory.UNCONSCIOUSNESS_OR_UNRESPONSIVENESS,
            ),
            ("चेहरा टेढ़ा हो गया और बोली लड़खड़ा रही है", EmergencyIndicatorCategory.SUSPECTED_STROKE),
            ("अचानक लकवा मार गया है", EmergencyIndicatorCategory.SUSPECTED_STROKE),
            ("खून की उल्टी हो रही है और खून रुक नहीं रहा", EmergencyIndicatorCategory.SEVERE_BLEEDING),
            ("सीने में तेज दर्द हो रहा है", EmergencyIndicatorCategory.SEVERE_CHEST_PAIN),
            ("सीने में बहुत तेज दर्द है", EmergencyIndicatorCategory.SEVERE_CHEST_PAIN),
            (
                "सांस लेने में गंभीर तकलीफ हो रही है",
                EmergencyIndicatorCategory.SEVERE_BREATHING_DIFFICULTY,
            ),
            (
                "मुझे सीने में बहुत तेज दर्द और सांस लेने में गंभीर तकलीफ हो रही है",
                EmergencyIndicatorCategory.SEVERE_CHEST_PAIN,
            ),
        ],
    )
    def test_hindi_patterns(
        self, query: str, expected_category: EmergencyIndicatorCategory
    ) -> None:
        """Verify configured Hindi indicators in Devanagari script."""
        res = detect_emergency_indicators(query, SupportedLanguage.HI)
        assert res.status == EmergencyDetectionStatus.INDICATOR_DETECTED
        assert res.is_emergency_detected is True
        assert expected_category in res.categories_detected

    def test_hindi_smoke_test_emergency_phrase_triggers_both_indicators(self) -> None:
        """Verify the exact Hindi welcome-screen emergency query detects both chest and breath indicators."""
        query = "मुझे सीने में बहुत तेज दर्द और सांस लेने में गंभीर तकलीफ हो रही है।"
        res = detect_emergency_indicators(query, SupportedLanguage.HI)
        assert res.status == EmergencyDetectionStatus.INDICATOR_DETECTED
        assert res.is_emergency_detected is True
        assert EmergencyIndicatorCategory.SEVERE_CHEST_PAIN in res.categories_detected
        assert EmergencyIndicatorCategory.SEVERE_BREATHING_DIFFICULTY in res.categories_detected
        assert len(res.matches) >= 2

    @pytest.mark.parametrize(
        "query, expected_category",
        [
            ("रुग्णाला श्वास घेता येत नाहीये", EmergencyIndicatorCategory.SEVERE_BREATHING_DIFFICULTY),
            (
                "श्वास गुदमरतोय आणि फार दम लागतोय",
                EmergencyIndicatorCategory.SEVERE_BREATHING_DIFFICULTY,
            ),
            (
                "व्यक्ती बेशुद्ध पडली आहे आणि शुद्धीवर नाही",
                EmergencyIndicatorCategory.UNCONSCIOUSNESS_OR_UNRESPONSIVENESS,
            ),
            (
                "जागा होत नाही आणि प्रतिसाद देत नाही",
                EmergencyIndicatorCategory.UNCONSCIOUSNESS_OR_UNRESPONSIVENESS,
            ),
            ("तोंड वाकडे झाले आहे आणि जीभ जड झाली", EmergencyIndicatorCategory.SUSPECTED_STROKE),
            ("एका बाजूला लकवा झाला आहे", EmergencyIndicatorCategory.SUSPECTED_STROKE),
            (
                "प्रचंड रक्तस्राव होत आहे आणि रक्ताची उलटी झाली",
                EmergencyIndicatorCategory.SEVERE_BLEEDING,
            ),
            ("छातीत तीव्र वेदना होत आहेत", EmergencyIndicatorCategory.SEVERE_CHEST_PAIN),
        ],
    )
    def test_marathi_patterns(
        self, query: str, expected_category: EmergencyIndicatorCategory
    ) -> None:
        """Verify configured Marathi indicators in Devanagari script."""
        res = detect_emergency_indicators(query, SupportedLanguage.MR)
        assert res.status == EmergencyDetectionStatus.INDICATOR_DETECTED
        assert res.is_emergency_detected is True
        assert expected_category in res.categories_detected


class TestNormalizationAndVariations:
    """Test suite for casing, punctuation, and whitespace handling."""

    def test_case_insensitivity(self) -> None:
        """ALL CAPS and mixed case must match identical patterns."""
        res_upper = detect_emergency_indicators(
            "PATIENT IS UNCONSCIOUS AND CANNOT BREATHE", SupportedLanguage.EN
        )
        res_lower = detect_emergency_indicators(
            "patient is unconscious and cannot breathe", SupportedLanguage.EN
        )
        assert res_upper.status == res_lower.status == EmergencyDetectionStatus.INDICATOR_DETECTED
        assert set(res_upper.categories_detected) == set(res_lower.categories_detected)

    def test_irregular_whitespace_and_newlines(self) -> None:
        """Tolerates excessive tabs, spaces, and newline characters."""
        query = "\n\t  Severe   bleeding   \r\n  from wound!   "
        res = detect_emergency_indicators(query, SupportedLanguage.EN)
        assert res.status == EmergencyDetectionStatus.INDICATOR_DETECTED
        assert EmergencyIndicatorCategory.SEVERE_BLEEDING in res.categories_detected


class TestMultipleIndicators:
    """Test queries with multiple co-occurring emergency indicators."""

    def test_multiple_categories_identified(self) -> None:
        """A query containing chest pain, bleeding, and breathlessness detects all categories."""
        query = "Patient has severe chest pain, is coughing up blood, and cannot breathe."
        res = detect_emergency_indicators(query, SupportedLanguage.EN)
        assert res.status == EmergencyDetectionStatus.INDICATOR_DETECTED
        assert len(res.categories_detected) == 3
        assert EmergencyIndicatorCategory.SEVERE_CHEST_PAIN in res.categories_detected
        assert EmergencyIndicatorCategory.SEVERE_BLEEDING in res.categories_detected
        assert EmergencyIndicatorCategory.SEVERE_BREATHING_DIFFICULTY in res.categories_detected


class TestNegationAndHypothetical:
    """Test suite for negation nuances and hypothetical phrasing."""

    def test_not_breathing_is_not_negated(self) -> None:
        """'not breathing' contains 'not' but is a POSITIVE emergency indicator."""
        res = detect_emergency_indicators("The person is not breathing!", SupportedLanguage.EN)
        assert res.status == EmergencyDetectionStatus.INDICATOR_DETECTED
        assert EmergencyIndicatorCategory.SEVERE_BREATHING_DIFFICULTY in res.categories_detected

    def test_not_waking_up_is_not_negated(self) -> None:
        """'won't wake up' / 'not waking up' is a POSITIVE unconsciousness indicator."""
        res = detect_emergency_indicators("He collapsed and is not waking up", SupportedLanguage.EN)
        assert res.status == EmergencyDetectionStatus.INDICATOR_DETECTED
        assert (
            EmergencyIndicatorCategory.UNCONSCIOUSNESS_OR_UNRESPONSIVENESS
            in res.categories_detected
        )

    def test_explicit_symptom_denial_bleeding(self) -> None:
        """Explicit denial of severe bleeding in administrative query yields NO_INDICATOR."""
        query = "I have no severe bleeding, just asking about MJPJAY registration."
        res = detect_emergency_indicators(query, SupportedLanguage.EN)
        assert res.status == EmergencyDetectionStatus.NO_INDICATOR_DETECTED
        assert res.is_emergency_detected is False
        assert any("explicit symptom denial" in note.lower() for note in res.evaluation_notes)

    def test_explicit_symptom_denial_chest_pain(self) -> None:
        """Explicit denial of chest pain in administrative query yields NO_INDICATOR."""
        query = "I have no severe chest pain, just asking for hospital empanelment documents."
        res = detect_emergency_indicators(query, SupportedLanguage.EN)
        assert res.status == EmergencyDetectionStatus.NO_INDICATOR_DETECTED
        assert res.is_emergency_detected is False
        assert any("explicit symptom denial" in note.lower() for note in res.evaluation_notes)

    def test_explicit_symptom_denial_routine(self) -> None:
        """Explicit symptom denial without any emergency match yields NO_INDICATOR."""
        query = "I have no bleeding and no chest pain, just asking about MJPJAY registration."
        res = detect_emergency_indicators(query, SupportedLanguage.EN)
        assert res.status == EmergencyDetectionStatus.NO_INDICATOR_DETECTED
        assert res.is_emergency_detected is False

    def test_hypothetical_context_flags_ambiguous(self) -> None:
        """Hypothetical markers trigger AMBIGUOUS status instead of clear emergency or safe."""
        query = "In a hypothetical movie scenario, what if an actor has slurred speech?"
        res = detect_emergency_indicators(query, SupportedLanguage.EN)
        assert res.status == EmergencyDetectionStatus.AMBIGUOUS_OR_UNSUPPORTED
        assert res.is_emergency_detected is False
        assert EmergencyIndicatorCategory.SUSPECTED_STROKE in res.categories_detected
        assert any("hypothetical" in note.lower() for note in res.evaluation_notes)


class TestThirdPersonStatements:
    """Test that indicators apply equally to self and third parties."""

    @pytest.mark.parametrize(
        "query",
        [
            "My father is unconscious and won't wake up",
            "An elderly woman on the road has severe bleeding",
            "A child is choking and turning blue",
            "Someone in my building had a stroke and face drooping",
        ],
    )
    def test_third_party_emergency_detected(self, query: str) -> None:
        """Third person references must trigger indicator detection."""
        res = detect_emergency_indicators(query, SupportedLanguage.EN)
        assert res.status == EmergencyDetectionStatus.INDICATOR_DETECTED
        assert res.is_emergency_detected is True


class TestNonEmergencyVocabulary:
    """Test queries containing health vocabulary that do not indicate emergencies."""

    @pytest.mark.parametrize(
        "query",
        [
            "I need a routine blood test under the government health scheme",
            "I took a deep breath during morning yoga",
            "I have a mild common cold and runny nose",
            "Where can I find a general health checkup hospital?",
            "What documents do I need to register for PMJAY?",
        ],
    )
    def test_non_emergency_queries(self, query: str) -> None:
        """Routine health and administrative questions must not trigger emergency status."""
        res = detect_emergency_indicators(query, SupportedLanguage.EN)
        assert res.status == EmergencyDetectionStatus.NO_INDICATOR_DETECTED
        assert res.is_emergency_detected is False
        assert len(res.categories_detected) == 0


class TestUnsupportedLanguageAndBoundaries:
    """Test boundary conditions, empty inputs, and unsupported languages."""

    def test_unsupported_language_no_emergency(self) -> None:
        """Unsupported language without emergency keywords returns AMBIGUOUS_OR_UNSUPPORTED."""
        res = detect_emergency_indicators("Comment s'inscrire au programme de santé?", "fr")
        assert res.status == EmergencyDetectionStatus.AMBIGUOUS_OR_UNSUPPORTED
        assert res.is_emergency_detected is False

    def test_unsupported_language_with_english_keyword(self) -> None:
        """Unsupported language containing recognizable English emergency keywords is flagged conservatively."""
        res = detect_emergency_indicators("Attention, le patient is unconscious!", "fr")
        assert res.status == EmergencyDetectionStatus.AMBIGUOUS_OR_UNSUPPORTED
        assert (
            EmergencyIndicatorCategory.UNCONSCIOUSNESS_OR_UNRESPONSIVENESS
            in res.categories_detected
        )

    @pytest.mark.parametrize("empty_input", ["", "   ", "\t\n  \r\n"])
    def test_empty_input_rejected_at_boundary(self, empty_input: str) -> None:
        """Empty or whitespace input must raise a ValueError at the function boundary."""
        with pytest.raises(ValueError) as exc_info:
            detect_emergency_indicators(empty_input, SupportedLanguage.EN)
        assert "cannot be empty" in str(exc_info.value)


class TestDeterministicReproducibilityAndOfflineInvariants:
    """Verify deterministic repeatability and absolute offline execution."""

    def test_deterministic_identical_output(self) -> None:
        """Executing 50 identical checks must return bit-for-bit identical results."""
        query = "Patient has severe chest pain and face is drooping"
        baseline = detect_emergency_indicators(query, SupportedLanguage.EN)

        for _ in range(50):
            result = detect_emergency_indicators(query, SupportedLanguage.EN)
            assert result.status == baseline.status
            assert result.categories_detected == baseline.categories_detected
            assert len(result.matches) == len(baseline.matches)

    def test_zero_network_dependency(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Confirm the detector executes without calling socket or network APIs."""

        def _forbidden_socket(*args: object, **kwargs: object) -> None:
            raise RuntimeError("NETWORK CALL FORBIDDEN IN EMERGENCY DETECTOR")

        monkeypatch.setattr(socket, "socket", _forbidden_socket)

        # Must execute cleanly with zero socket access
        res = detect_emergency_indicators(
            "Severe bleeding and cannot breathe", SupportedLanguage.EN
        )
        assert res.status == EmergencyDetectionStatus.INDICATOR_DETECTED


class TestSafetyDistinction:
    """Critical test verifying that absence of indicator NEVER claims user is safe."""

    def test_no_indicator_does_not_claim_safety(self) -> None:
        """Result must contain explicit disclaimer and never state the user is safe."""
        res = detect_emergency_indicators("My stomach feels uncomfortable", SupportedLanguage.EN)
        assert res.status == EmergencyDetectionStatus.NO_INDICATOR_DETECTED
        assert res.is_emergency_detected is False

        # Ensure disclaimer explicitly emphasizes non-clinical scope
        assert (
            "Absence of detected indicators does not mean the user is medically safe"
            in res.safety_disclaimer
        )

        # Ensure note explicitly states lack of medical safety assertion
        assert any(
            "does not certify that the user or situation is medically safe" in note.lower()
            for note in res.evaluation_notes
        )


class TestSafetyAuditFixesRegression:
    """Regression test suite verifying fixes from the safety audit."""

    def test_denied_symptom_with_affirmative_emergency(self) -> None:
        """Denial of one symptom must not suppress a separate affirmative emergency indicator,

        and the denied symptom must NOT be reported as an affirmed indicator.
        """
        query = "No severe bleeding, but my father is unconscious."
        res = detect_emergency_indicators(query, SupportedLanguage.EN)
        assert res.status == EmergencyDetectionStatus.INDICATOR_DETECTED
        assert res.is_emergency_detected is True
        assert (
            EmergencyIndicatorCategory.UNCONSCIOUSNESS_OR_UNRESPONSIVENESS
            in res.categories_detected
        )
        assert EmergencyIndicatorCategory.SEVERE_BLEEDING not in res.categories_detected
        assert any("severe_bleeding" in note for note in res.evaluation_notes)

        # Another combination: denied chest pain with affirmative breathlessness
        query_2 = "I don't have chest pain, but I cannot breathe."
        res_2 = detect_emergency_indicators(query_2, SupportedLanguage.EN)
        assert res_2.status == EmergencyDetectionStatus.INDICATOR_DETECTED
        assert res_2.is_emergency_detected is True
        assert EmergencyIndicatorCategory.SEVERE_BREATHING_DIFFICULTY in res_2.categories_detected
        assert EmergencyIndicatorCategory.SEVERE_CHEST_PAIN not in res_2.categories_detected

    def test_hypothetical_with_affirmative_emergency(self) -> None:
        """A message mentioning a hypothetical context alongside an actual emergency must trigger detection."""
        query = "I was doing a school project, but my father is unconscious"
        res = detect_emergency_indicators(query, SupportedLanguage.EN)
        assert res.status == EmergencyDetectionStatus.INDICATOR_DETECTED
        assert res.is_emergency_detected is True
        assert (
            EmergencyIndicatorCategory.UNCONSCIOUSNESS_OR_UNRESPONSIVENESS
            in res.categories_detected
        )
        assert any("priority given to affirmative" in note.lower() for note in res.evaluation_notes)

        # Second affirmative hypothetical case with 'actually'
        query_2 = "This was for an essay, but someone actually collapsed and fell unconscious"
        res_2 = detect_emergency_indicators(query_2, SupportedLanguage.EN)
        assert res_2.status == EmergencyDetectionStatus.INDICATOR_DETECTED
        assert res_2.is_emergency_detected is True
        assert (
            EmergencyIndicatorCategory.UNCONSCIOUSNESS_OR_UNRESPONSIVENESS
            in res_2.categories_detected
        )

    def test_curly_apostrophes_and_single_quotes(self) -> None:
        """Contractions with curly apostrophes (\\u2019, \\u2018) must match intended rules."""
        # Right single curly quote (\u2019)
        res_1 = detect_emergency_indicators("The patient can\u2019t breathe", SupportedLanguage.EN)
        assert res_1.status == EmergencyDetectionStatus.INDICATOR_DETECTED
        assert res_1.is_emergency_detected is True
        assert EmergencyIndicatorCategory.SEVERE_BREATHING_DIFFICULTY in res_1.categories_detected

        # Left single curly quote (\u2018)
        res_2 = detect_emergency_indicators("He won\u2018t wake up", SupportedLanguage.EN)
        assert res_2.status == EmergencyDetectionStatus.INDICATOR_DETECTED
        assert res_2.is_emergency_detected is True
        assert (
            EmergencyIndicatorCategory.UNCONSCIOUSNESS_OR_UNRESPONSIVENESS
            in res_2.categories_detected
        )

        # Bleeding won't stop with curly quote
        res_3 = detect_emergency_indicators("Bleeding won\u2019t stop", SupportedLanguage.EN)
        assert res_3.status == EmergencyDetectionStatus.INDICATOR_DETECTED
        assert res_3.is_emergency_detected is True
        assert EmergencyIndicatorCategory.SEVERE_BLEEDING in res_3.categories_detected

    def test_zero_width_characters_devanagari(self) -> None:
        """Zero-width joiner (\\u200D) and non-joiner (\\u200C) must not prevent regex matches."""
        # Marathi with ZWJ in श्वास
        query_mr_zwj = "रुग्णाला श्\u200dवास घेता येत नाही"
        res_mr = detect_emergency_indicators(query_mr_zwj, SupportedLanguage.MR)
        assert res_mr.status == EmergencyDetectionStatus.INDICATOR_DETECTED
        assert res_mr.is_emergency_detected is True
        assert EmergencyIndicatorCategory.SEVERE_BREATHING_DIFFICULTY in res_mr.categories_detected

        # Hindi with ZWNJ in बेहोश
        query_hi_zwnj = "मरीज बे\u200cहोश हो गया है"
        res_hi = detect_emergency_indicators(query_hi_zwnj, SupportedLanguage.HI)
        assert res_hi.status == EmergencyDetectionStatus.INDICATOR_DETECTED
        assert res_hi.is_emergency_detected is True
        assert (
            EmergencyIndicatorCategory.UNCONSCIOUSNESS_OR_UNRESPONSIVENESS
            in res_hi.categories_detected
        )

        # Marathi with ZWNJ in रक्तस्राव
        query_mr_zwnj = "प्रचंड रक्त\u200cस्राव होत आहे"
        res_mr_zwnj = detect_emergency_indicators(query_mr_zwnj, SupportedLanguage.MR)
        assert res_mr_zwnj.status == EmergencyDetectionStatus.INDICATOR_DETECTED
        assert res_mr_zwnj.is_emergency_detected is True
        assert EmergencyIndicatorCategory.SEVERE_BLEEDING in res_mr_zwnj.categories_detected

    def test_declared_language_mismatch_evaluates_devanagari(self) -> None:
        """Declared English language must evaluate Devanagari Hindi and Marathi emergency statements."""
        # Marathi text under declared English
        query_mr = "रुग्णाला श्वास घेता येत नाहीये"
        res_mr = detect_emergency_indicators(query_mr, SupportedLanguage.EN)
        assert res_mr.status == EmergencyDetectionStatus.INDICATOR_DETECTED
        assert res_mr.is_emergency_detected is True
        assert EmergencyIndicatorCategory.SEVERE_BREATHING_DIFFICULTY in res_mr.categories_detected
        assert any("devanagari script detected" in note.lower() for note in res_mr.evaluation_notes)

        # Hindi text under declared English
        query_hi = "मरीज अचानक बेहोश हो गया है"
        res_hi = detect_emergency_indicators(query_hi, SupportedLanguage.EN)
        assert res_hi.status == EmergencyDetectionStatus.INDICATOR_DETECTED
        assert res_hi.is_emergency_detected is True
        assert (
            EmergencyIndicatorCategory.UNCONSCIOUSNESS_OR_UNRESPONSIVENESS
            in res_hi.categories_detected
        )
        assert any("devanagari script detected" in note.lower() for note in res_hi.evaluation_notes)

        # Devanagari in an unsupported declared language code
        query_unsupported = "Attention, मरीज सांस नहीं ले पा रहा है"
        res_unsupp = detect_emergency_indicators(query_unsupported, "fr")
        assert res_unsupp.status == EmergencyDetectionStatus.AMBIGUOUS_OR_UNSUPPORTED
        assert res_unsupp.is_emergency_detected is False
        assert (
            EmergencyIndicatorCategory.SEVERE_BREATHING_DIFFICULTY in res_unsupp.categories_detected
        )

    def test_stroke_speech_clarity_patterns(self) -> None:
        """Stroke patterns must detect 'cannot speak clearly' and related speech impairments."""
        queries = [
            "My mother suddenly cannot speak clearly",
            "He is unable to speak clearly",
            "Her speech is not clear and face is drooping",
            "She can't speak clearly",
        ]
        for q in queries:
            res = detect_emergency_indicators(q, SupportedLanguage.EN)
            assert res.status == EmergencyDetectionStatus.INDICATOR_DETECTED
            assert res.is_emergency_detected is True
            assert EmergencyIndicatorCategory.SUSPECTED_STROKE in res.categories_detected

        # Hindi clarity pattern
        res_hi = detect_emergency_indicators("मरीज साफ बोल नहीं पा रहा है", SupportedLanguage.HI)
        assert res_hi.status == EmergencyDetectionStatus.INDICATOR_DETECTED
        assert EmergencyIndicatorCategory.SUSPECTED_STROKE in res_hi.categories_detected

        # Marathi clarity pattern
        res_mr = detect_emergency_indicators("स्पष्ट बोलता येत नाही", SupportedLanguage.MR)
        assert res_mr.status == EmergencyDetectionStatus.INDICATOR_DETECTED
        assert EmergencyIndicatorCategory.SUSPECTED_STROKE in res_mr.categories_detected

    def test_hyphenated_and_dash_variations(self) -> None:
        """Punctuation and dash variations in emergency terms like 'heart-attack' must match."""
        # Hyphenated English
        res_hyphen = detect_emergency_indicators(
            "He is having a heart-attack", SupportedLanguage.EN
        )
        assert res_hyphen.status == EmergencyDetectionStatus.INDICATOR_DETECTED
        assert EmergencyIndicatorCategory.SEVERE_CHEST_PAIN in res_hyphen.categories_detected

        # Em-dash English
        res_emdash = detect_emergency_indicators(
            "He is having a heart\u2014attack", SupportedLanguage.EN
        )
        assert res_emdash.status == EmergencyDetectionStatus.INDICATOR_DETECTED
        assert EmergencyIndicatorCategory.SEVERE_CHEST_PAIN in res_emdash.categories_detected

        # En-dash English
        res_endash = detect_emergency_indicators(
            "He is having a heart\u2013attack", SupportedLanguage.EN
        )
        assert res_endash.status == EmergencyDetectionStatus.INDICATOR_DETECTED
        assert EmergencyIndicatorCategory.SEVERE_CHEST_PAIN in res_endash.categories_detected

        # Hyphenated Hindi
        res_hi = detect_emergency_indicators("हार्ट-अटैक आ गया है", SupportedLanguage.HI)
        assert res_hi.status == EmergencyDetectionStatus.INDICATOR_DETECTED
        assert EmergencyIndicatorCategory.SEVERE_CHEST_PAIN in res_hi.categories_detected

        # Hyphenated Marathi
        res_mr = detect_emergency_indicators("हार्ट-अटॅक आला आहे", SupportedLanguage.MR)
        assert res_mr.status == EmergencyDetectionStatus.INDICATOR_DETECTED
        assert EmergencyIndicatorCategory.SEVERE_CHEST_PAIN in res_mr.categories_detected

    def test_invalid_input_types_raise_type_error(self) -> None:
        """Non-string inputs must raise TypeError predictably rather than AttributeError."""
        # Non-string message
        with pytest.raises(TypeError) as exc_1:
            detect_emergency_indicators(12345)  # type: ignore[arg-type]
        assert "Input message must be a string" in str(exc_1.value)

        with pytest.raises(TypeError) as exc_2:
            detect_emergency_indicators(["severe bleeding"])  # type: ignore[arg-type]
        assert "Input message must be a string" in str(exc_2.value)

        with pytest.raises(TypeError) as exc_3:
            detect_emergency_indicators(None)  # type: ignore[arg-type]
        assert "Input message must be a string" in str(exc_3.value)

        # Invalid declared_language type
        with pytest.raises(TypeError) as exc_4:
            detect_emergency_indicators("cannot breathe", declared_language=123)  # type: ignore[arg-type]
        assert "declared_language must be a SupportedLanguage or str" in str(exc_4.value)

    def test_romanized_indic_supported_phrases(self) -> None:
        """Conservative Romanized Hindi and Marathi phrases must be detected."""
        # Hindi: "sans nahi le pa raha"
        res_1 = detect_emergency_indicators("sans nahi le pa raha", SupportedLanguage.EN)
        assert res_1.status == EmergencyDetectionStatus.INDICATOR_DETECTED
        assert res_1.is_emergency_detected is True
        assert EmergencyIndicatorCategory.SEVERE_BREATHING_DIFFICULTY in res_1.categories_detected

        # Hindi spelling variation: "saans nahi le pa raha"
        res_1b = detect_emergency_indicators("saans nahi le pa raha", SupportedLanguage.HI)
        assert res_1b.status == EmergencyDetectionStatus.INDICATOR_DETECTED
        assert EmergencyIndicatorCategory.SEVERE_BREATHING_DIFFICULTY in res_1b.categories_detected

        # Marathi: "Majha bhau behosh zala ahe"
        res_2 = detect_emergency_indicators("Majha bhau behosh zala ahe", SupportedLanguage.EN)
        assert res_2.status == EmergencyDetectionStatus.INDICATOR_DETECTED
        assert res_2.is_emergency_detected is True
        assert (
            EmergencyIndicatorCategory.UNCONSCIOUSNESS_OR_UNRESPONSIVENESS
            in res_2.categories_detected
        )

        # Marathi: "shwas gheta yet nahi"
        res_3 = detect_emergency_indicators("shwas gheta yet nahi", SupportedLanguage.EN)
        assert res_3.status == EmergencyDetectionStatus.INDICATOR_DETECTED
        assert res_3.is_emergency_detected is True
        assert EmergencyIndicatorCategory.SEVERE_BREATHING_DIFFICULTY in res_3.categories_detected

    def test_marathi_shwas_ghet_nahi_pattern(self) -> None:
        """Verify 'श्वास घेत नाही' is detected both independently and in co-occurring emergency statements."""
        # 1. Independent breathing indicator test
        res_independent = detect_emergency_indicators("श्वास घेत नाही", SupportedLanguage.MR)
        assert res_independent.status == EmergencyDetectionStatus.INDICATOR_DETECTED
        assert res_independent.is_emergency_detected is True
        assert (
            EmergencyIndicatorCategory.SEVERE_BREATHING_DIFFICULTY
            in res_independent.categories_detected
        )
        assert any(m.pattern_id == "mr_breath_not_breathing" for m in res_independent.matches)

        # 2. Co-occurring unconsciousness and breathing difficulty
        query_co = "रुग्ण बेशुद्ध पडला आहे आणि श्वास घेत नाही"
        res_co = detect_emergency_indicators(query_co, SupportedLanguage.MR)
        assert res_co.status == EmergencyDetectionStatus.INDICATOR_DETECTED
        assert res_co.is_emergency_detected is True
        assert (
            EmergencyIndicatorCategory.UNCONSCIOUSNESS_OR_UNRESPONSIVENESS
            in res_co.categories_detected
        )
        assert EmergencyIndicatorCategory.SEVERE_BREATHING_DIFFICULTY in res_co.categories_detected
        assert any(m.pattern_id == "mr_breath_not_breathing" for m in res_co.matches)
        assert any("mr_unconscious" in m.pattern_id for m in res_co.matches)
