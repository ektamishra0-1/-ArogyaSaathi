"""Deterministic, offline emergency-indicator detection for ArogyaSaathi.

EDUCATIONAL PROTOTYPE NOTICE:
This module is an educational healthcare-navigation rule set, NOT a clinically
validated medical triage or diagnostic system.

SAFETY INVARIANTS:
1. Zero Network / Zero LLM: Operates 100% offline using deterministic rule matching.
2. Non-Diagnostic: Never diagnoses any condition, estimates prognosis, or prescribes
   treatment.
3. No Proof of Safety: The absence of a detected indicator strictly means
   "no configured indicator detected". It NEVER proves, certifies, or implies
   that a user or patient is medically safe.
4. Conservative Triage: In cases of ambiguity or conflicting signals, prefers
   escalation or ambiguous flags rather than falsely reassuring the user.
5. Structured Metadata Only: Does not generate free-form clinical advice or invent
   unverified facilities, phone numbers, or opening hours.
6. Transliteration Limitations: Romanized transliterations (Hinglish/Maranglish)
   exhibit vast spelling variations. Only conservative, high-confidence deterministic
   patterns are evaluated. Absence of a match must NEVER be treated as proof of safety.
7. Temporal Scope Limitation: The detector operates offline via pattern matching
   and cannot reliably distinguish historical or resolved symptoms (e.g., "he was
   unconscious yesterday but is awake now") from current acute emergencies.
   A detected indicator signals pattern presence only and does NOT certify or confirm
   that an emergency is currently ongoing. Broad temporal negation is intentionally
   not implemented to prevent dangerously suppressing affirmative emergency reports.
"""

import re
import unicodedata
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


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


class EmergencyIndicatorCategory(StrEnum):
    """Predefined categories of high-risk emergency indicators."""

    SEVERE_BREATHING_DIFFICULTY = "severe_breathing_difficulty"
    UNCONSCIOUSNESS_OR_UNRESPONSIVENESS = "unconsciousness_or_unresponsiveness"
    SUSPECTED_STROKE = "suspected_stroke"
    SEVERE_BLEEDING = "severe_bleeding"
    SEVERE_CHEST_PAIN = "severe_chest_pain"


class EmergencyDetectionStatus(StrEnum):
    """Status resulting from deterministic emergency indicator evaluation.

    CRITICAL SAFETY DISTINCTION:
    'NO_INDICATOR_DETECTED' indicates solely that the configured rule set did not
    match any defined patterns. It must NEVER be presented to users as an assessment
    that they are safe or out of danger.
    """

    INDICATOR_DETECTED = "indicator_detected"
    NO_INDICATOR_DETECTED = "no_indicator_detected"
    AMBIGUOUS_OR_UNSUPPORTED = "ambiguous_or_unsupported"


class EmergencyRuleMatch(BaseModel):
    """Detailed record of a single rule pattern match."""

    model_config = ConfigDict(extra="forbid")

    category: EmergencyIndicatorCategory
    matched_term: str = Field(..., description="Substring that triggered the match.")
    pattern_id: str = Field(..., description="Unique identifier of the rule pattern.")
    language: SupportedLanguage | str = Field(
        ..., description="Language under which the pattern was evaluated."
    )


class EmergencyDetectionResult(BaseModel):
    """Typed evaluation result produced by the offline emergency detector."""

    model_config = ConfigDict(extra="forbid")

    status: EmergencyDetectionStatus
    is_emergency_detected: bool = Field(
        ...,
        description="True if one or more high-risk indicators were detected unambiguously.",
    )
    categories_detected: list[EmergencyIndicatorCategory] = Field(
        default_factory=list,
        description="Distinct indicator categories triggered by the query.",
    )
    matches: list[EmergencyRuleMatch] = Field(
        default_factory=list,
        description="List of specific pattern matches with identifiers.",
    )
    declared_language: SupportedLanguage | str = Field(
        ...,
        description="Declared language code for the query.",
    )
    evaluation_notes: list[str] = Field(
        default_factory=list,
        description="Explanatory diagnostic notes regarding rule firing, negation, or ambiguity.",
    )
    safety_disclaimer: str = Field(
        default=(
            "Educational prototype rule check only. Not clinical triage or medical advice. "
            "Absence of detected indicators does not mean the user is medically safe."
        ),
        description="Permanent non-clinical safety disclaimer.",
    )


# ---------------------------------------------------------------------------
# Predefined Deterministic Indicator Patterns
# Supported Languages: English (en), Hindi (hi), Marathi (mr)
# Includes conservative Romanized Indic transliterations
# ---------------------------------------------------------------------------

_EMERGENCY_RULES: dict[
    EmergencyIndicatorCategory,
    dict[SupportedLanguage, list[tuple[str, str]]],
] = {
    EmergencyIndicatorCategory.SEVERE_BREATHING_DIFFICULTY: {
        SupportedLanguage.EN: [
            (r"\bcan(?:not|'?t)\s+breathe\b", "en_breath_cannot_breathe"),
            (r"\bcant\s+breathe\b", "en_breath_cant_breathe"),
            (r"\bunable\s+to\s+breathe\b", "en_breath_unable_to_breathe"),
            (r"\bnot\s+breathing\b", "en_breath_not_breathing"),
            (r"\bstruggling\s+to\s+breathe\b", "en_breath_struggling_to_breathe"),
            (r"\bgasping\s+for\s+(?:air|breath)\b", "en_breath_gasping"),
            (r"\bchoking\b", "en_breath_choking"),
            (r"\bsuffocating\b", "en_breath_suffocating"),
            (r"\bsevere\s+shortness[-\s]+of[-\s]+breath\b", "en_breath_severe_shortness"),
            (r"\bshortness[-\s]+of[-\s]+breath\b", "en_breath_shortness_of_breath"),
            (r"\bextreme\s+difficulty\s+breathing\b", "en_breath_extreme_difficulty"),
            (r"\b(?:trouble|difficulty)\s+breathing\b", "en_breath_trouble_breathing"),
            (r"\bhard\s+to\s+breathe\b", "en_breath_hard_to_breathe"),
            (r"\bbreathless(?:ness)?\b", "en_breath_breathlessness"),
            (r"\banaphylaxis\b", "en_breath_anaphylaxis"),
            (r"\bsevere\s+allergic\s+reaction\b", "en_breath_severe_allergy"),
            (r"\bthroat\s+(?:is\s+)?closing\b", "en_breath_throat_closing"),
            (r"\b(?:throat\s+swelling|swelling\s+in\s+(?:the\s+)?throat)\b", "en_breath_throat_swelling"),
            (r"\b(?:lips|face)\s+turning\s+blue\b", "en_breath_cyanosis"),
        ],
        SupportedLanguage.HI: [
            (r"सांस\s+नहीं\s+ले\s+पा\s*(?:रहा|रही|रहे)", "hi_breath_cannot_breathe"),
            (r"सांस\s+(?:नहीं\s+आ\s*रही|रुक\s+रही|बंद\s+हो\s+गई)", "hi_breath_stopped"),
            (
                r"सांस\s+लेने\s+में\s+(?:बहुत|भारी|अत्यधिक|गंभीर)\s+(?:तकलीफ|कठिनाई)",
                "hi_breath_severe_difficulty",
            ),
            (r"दम\s+घुट\s+रहा", "hi_breath_suffocating"),
            (r"गला\s+घुट\s+रहा", "hi_breath_choking"),
            (r"सांस\s+फूल\s+रही\s+है", "hi_breath_acute_dyspnea"),
            (r"(?:होंठ|चेहरा)\s+नील[ाे]\s+पड़\s+रह[ाे]", "hi_breath_cyanosis"),
            # Conservative Romanized Hindi patterns
            (
                r"\bsa?ans\s+nah(?:i|ee|y)\s+le\s+pa\s*(?:raha|rahi|rahe)\b",
                "hi_roman_breath_cannot_breathe",
            ),
            (
                r"\bsa?ans\s+(?:nah(?:i|ee|y)\s+aa\s+rahi|ruk\s+rahi|band\s+ho\s+gayi)\b",
                "hi_roman_breath_stopped",
            ),
            (r"\bdam\s+ghu?t\s+raha\b", "hi_roman_breath_dam_ghut_raha"),
        ],
        SupportedLanguage.MR: [
            (r"श्वास\s+घेता\s+येत\s+नाही", "mr_breath_cannot_breathe"),
            (r"श्वास\s+(?:थांबला|बंद\s+झाला)", "mr_breath_stopped"),
            (r"श्वास\s+घेत\s+नाही", "mr_breath_not_breathing"),
            (r"श्वास\s+गुदमर(?:तोय|तो|णे)", "mr_breath_suffocating"),
            (r"श्वास\s+कोंड(?:ला|तोय)", "mr_breath_choking"),
            (r"श्वास\s+घेण्यास\s+(?:प्रचंड|तीव्र)\s+त्रास", "mr_breath_severe_difficulty"),
            (r"(?:फार\s+)?दम\s+लागतो(?:य)?", "mr_breath_acute_breathlessness"),
            (r"(?:ओठ|चेहरा)\s+निळ[ाे]\s+पडल[ाे]", "mr_breath_cyanosis"),
            # Conservative Romanized Marathi patterns
            (r"\bsh?wa+s\s+gheta\s+ye(?:t|ta)\s+nah(?:i|ee|y)\b", "mr_roman_breath_cannot_breathe"),
            (r"\bsh?wa+s\s+(?:gudmar|kondla)\b", "mr_roman_breath_suffocating"),
            (r"\bsh?wa+s\s+thambla\b", "mr_roman_breath_stopped"),
        ],
    },
    EmergencyIndicatorCategory.UNCONSCIOUSNESS_OR_UNRESPONSIVENESS: {
        SupportedLanguage.EN: [
            (r"\bunconscious\b", "en_unconscious_direct"),
            (r"\bunresponsive\b", "en_unresponsive_direct"),
            (r"\blost\s+consciousness\b", "en_unconscious_lost"),
            (r"\bfell\s+unconscious\b", "en_unconscious_fell"),
            (r"\bpassed[-\s]+out\b", "en_unconscious_passed_out"),
            (
                r"\b(?:can(?:not|'?t)|unable\s+to|won'?t)\s+wake\s*(?:up|him|her|them)?\b",
                "en_unconscious_cannot_wake",
            ),
            (r"\bnot\s+waking[-\s]*(?:up)?\b", "en_unconscious_not_waking"),
            (r"\bcollapsed\s+and\s+not\s+(?:moving|breathing)\b", "en_unconscious_collapsed"),
            (r"\bnot\s+reacting\s+or\s+moving\b", "en_unconscious_no_reaction"),
        ],
        SupportedLanguage.HI: [
            (r"बेहोश", "hi_unconscious_direct"),
            (r"बेहोशी", "hi_unconscious_state"),
            (r"बेसुध", "hi_unconscious_besudh"),
            (r"होश\s+में\s+नहीं", "hi_unconscious_no_hosh"),
            (r"होश\s+खो\s+बैठ[ाेी]", "hi_unconscious_lost_hosh"),
            (r"(?:उठ|जगा)\s+नहीं\s+(?:रहा|रही|रहे|पा\s*रहे)", "hi_unconscious_cannot_wake"),
            (r"कोई\s+प्रतिक्रिया\s+नहीं\s+दे\s+रहा", "hi_unconscious_unresponsive"),
            (r"गिर\s+पड़[ाे]\s+और\s+हिल\s+नहीं\s+रहा", "hi_unconscious_collapsed"),
            # Conservative Romanized Hindi patterns
            (r"\bbehosh\s+(?:ho\s+ga[y|i]a?|pada\s+hai|hai)\b", "hi_roman_unconscious_behosh"),
            (r"\bhosh\s+me(?:in)?\s+nah(?:i|ee|y)\b", "hi_roman_unconscious_no_hosh"),
        ],
        SupportedLanguage.MR: [
            (r"बेशुद्ध", "mr_unconscious_direct"),
            (r"बेशुद्धावस्था", "mr_unconscious_state"),
            (r"शुद्ध(?:ीवर)?\s+नाही", "mr_unconscious_no_shuddh"),
            (r"शुद्ध\s+हरपली", "mr_unconscious_lost_shuddh"),
            (r"(?:जागा|जागी|उठत)\s+(?:होत\s+)?नाही(?:ये)?", "mr_unconscious_cannot_wake"),
            (r"प्रतिसाद\s+देत\s+नाही", "mr_unconscious_unresponsive"),
            (r"हालचाल\s+करत\s+नाही", "mr_unconscious_not_moving"),
            (r"डोळे\s+उघडत\s+नाही", "mr_unconscious_eyes_closed"),
            # Conservative Romanized Marathi patterns
            (
                r"\b(?:majha|majhi)?\s*(?:bhau\s+)?behosh\s+(?:zala|jhala|zali|jhali)(?:\s+ahe|\s+aahe)?\b",
                "mr_roman_unconscious_behosh_zala",
            ),
            (r"\bbeshuddh\b", "mr_roman_unconscious_beshuddh"),
            (r"\bshuddh(?:i|ee)?(?:var)?\s+nah(?:i|ee|y)\b", "mr_roman_unconscious_no_shuddh"),
        ],
    },
    EmergencyIndicatorCategory.SUSPECTED_STROKE: {
        SupportedLanguage.EN: [
            (r"\b(?:suspected\s+)?stroke\b", "en_stroke_direct"),
            (r"\bface\s+(?:is\s+)?drooping\b", "en_stroke_face_droop"),
            (r"\bfacial\s+droop(?:ing)?\b", "en_stroke_facial_droop"),
            (
                r"\bone[-\s]+side\s+of\s+(?:the\s+)?face\s+(?:is\s+)?droop",
                "en_stroke_half_face_droop",
            ),
            (r"\bslurred\s+speech\b", "en_stroke_slurred_speech"),
            (r"\bslurring\s+(?:his|her|their|words)\b", "en_stroke_slurring_words"),
            (r"\bsudden\s+inability\s+to\s+speak\b", "en_stroke_loss_speech"),
            (
                r"\b(?:cannot|can'?t|unable\s+to)\s+speak\s+clearly\b",
                "en_stroke_cannot_speak_clearly",
            ),
            (r"\bnot\s+able\s+to\s+speak\s+clearly\b", "en_stroke_not_able_to_speak_clearly"),
            (r"\bspeech\s+is\s+not\s+clear\b", "en_stroke_speech_not_clear"),
            (r"\b(?:cannot|can'?t|unable\s+to)\s+speak\b", "en_stroke_unable_to_speak"),
            (r"\barm\s+weakness\b", "en_stroke_arm_weakness"),
            (
                r"\bone[-\s]+side\s+of\s+body\s+(?:is\s+)?(?:weak|numb|paralyzed)\b",
                "en_stroke_hemiparesis",
            ),
            (r"\bsudden\s+paralysis\b", "en_stroke_paralysis"),
        ],
        SupportedLanguage.HI: [
            (r"लकवा", "hi_stroke_lakwa"),
            (r"फालिज", "hi_stroke_falij"),
            (r"पक्षाघात", "hi_stroke_pakshaghat"),
            (r"स्ट्रोक", "hi_stroke_direct"),
            (r"(?:चेहरा|मुंह)\s+टेढ़ा\s+हो\s+गया", "hi_stroke_face_crooked"),
            (r"(?:बोली|आवाज|जुबान|जबान)\s+लड़खड़ा\s+रही", "hi_stroke_slurred_speech"),
            (r"अचानक\s+बोलना\s+बंद\s+हो\s+गया", "hi_stroke_loss_speech"),
            (
                r"(?:साफ|स्पष्ट)\s+(?:बोल\s+नहीं\s+पा\s*(?:रहा|रही|रहे)|नहीं\s+बोल\s+पा\s*(?:रहा|रही|रहे))",
                "hi_stroke_cannot_speak_clearly",
            ),
            (r"बोलने\s+में\s+(?:असमर्थ|कठिनाई)", "hi_stroke_unable_to_speak"),
            (r"एक\s+तरफ\s+का\s+(?:अंग|शरीर|हाथ)\s+(?:सुन्न|कमजोर)", "hi_stroke_hemiparesis"),
            # Conservative Romanized Hindi patterns
            (r"\bchehra\s+tedha\b", "hi_roman_stroke_chehra_tedha"),
            (r"\bbol\s+nah(?:i|ee|y)\s+pa\s*(?:raha|rahi|rahe)\b", "hi_roman_stroke_cannot_speak"),
        ],
        SupportedLanguage.MR: [
            (r"पक्षाघात", "mr_stroke_pakshaghat"),
            (r"लकवा", "mr_stroke_lakwa"),
            (r"स्ट्रोक", "mr_stroke_direct"),
            (r"(?:तोंड|चेहरा)\s+वाकड[ाे]\s+झाल[ाे]", "mr_stroke_face_crooked"),
            (r"जीभ\s+जड\s+झाली", "mr_stroke_heavy_tongue"),
            (r"उच्चार\s+अस्पष्ट\s+होत", "mr_stroke_slurred_speech"),
            (r"स्पष्ट\s+बोलता\s+येत\s+नाही", "mr_stroke_cannot_speak_clearly"),
            (r"बोलता\s+येत\s+नाही(?:ये)?", "mr_stroke_unable_to_speak"),
            (
                r"एका\s+बाजू(?:चा|ला)?\s+(?:हात\s+पाय\s+काम\s+करत\s+नाही|लकवा|बधिरता)",
                "mr_stroke_hemiparesis",
            ),
            # Conservative Romanized Marathi patterns
            (r"\btond\s+va?k[a|d]e?\s+zale\b", "mr_roman_stroke_tond_vakde"),
        ],
    },
    EmergencyIndicatorCategory.SEVERE_BLEEDING: {
        SupportedLanguage.EN: [
            (r"\bsevere\s+bleeding\b", "en_bleed_severe"),
            (r"\bheavy\s+bleeding\b", "en_bleed_heavy"),
            (r"\bbleeding\s+heavily\b", "en_bleed_heavily"),
            (r"\bbleeding\s+profusely\b", "en_bleed_profusely"),
            (r"\buncontrolled\s+bleeding\b", "en_bleed_uncontrolled"),
            (r"\bblood\s+(?:spurting|gushing)\b", "en_bleed_spurting"),
            (r"\bbleeding\s+won'?t\s+stop\b", "en_bleed_wont_stop"),
            (r"\bvomiting\s+blood\b", "en_bleed_vomit_blood"),
            (r"\bthrowing\s+up\s+blood\b", "en_bleed_throwup_blood"),
            (r"\bcoughing\s+(?:up\s+)?blood\b", "en_bleed_cough_blood"),
        ],
        SupportedLanguage.HI: [
            (r"(?:बहुत\s+ज्यादा|तेजी\s+से|भारी)\s+खून\s+बह\s+रहा", "hi_bleed_heavy"),
            (r"खून\s+रुक\s+नहीं\s+रहा", "hi_bleed_wont_stop"),
            (r"खून\s+की\s+उल्टी", "hi_bleed_vomit_blood"),
            (r"उल्टी\s+में\s+खून", "hi_bleed_vomit_in_blood"),
            (r"खांसी\s+में\s+खून", "hi_bleed_cough_blood"),
            (r"खांसने\s+पर\s+खून", "hi_bleed_coughing_blood"),
            (r"रक्तस्राव\s+रुक\s+नहीं\s+रहा", "hi_bleed_severe_raktsrav"),
            # Conservative Romanized Hindi patterns
            (r"\b(?:bahut|jyada|zyada)?\s*khoon\s+beh\s+raha\b", "hi_roman_bleed_heavy"),
            (r"\bkhoon\s+ki\s+ulti\b", "hi_roman_bleed_vomit_blood"),
        ],
        SupportedLanguage.MR: [
            (r"(?:प्रचंड|मोठ्या\s+प्रमाणात)\s+रक्तस्राव", "mr_bleed_severe_raktsrav"),
            (r"रक्त\s+थांबत\s+नाही(?:ये)?", "mr_bleed_wont_stop"),
            (r"रक्ताची\s+उलटी", "mr_bleed_vomit_blood"),
            (r"उलटीतून\s+रक्त", "mr_bleed_blood_in_vomit"),
            (r"खोकल्यातून\s+रक्त", "mr_bleed_cough_blood"),
            (r"खोकताना\s+रक्त\s+पड(?:णे|त)", "mr_bleed_coughing_blood"),
            # Conservative Romanized Marathi patterns
            (r"\braktach?i\s+ulti\b", "mr_roman_bleed_vomit_blood"),
        ],
    },
    EmergencyIndicatorCategory.SEVERE_CHEST_PAIN: {
        SupportedLanguage.EN: [
            (r"\bsevere\s+chest\s+pain\b", "en_chest_severe_pain"),
            (r"\bcrushing\s+chest\s+pain\b", "en_chest_crushing_pain"),
            (r"\bheavy\s+chest\s+pressure\b", "en_chest_heavy_pressure"),
            (r"\bheart[-\s]+attack\b", "en_chest_heart_attack"),
            (r"\b(?:pain|ache|aching|hurting)\s+in\s+(?:my\s+|the\s+)?chest\b", "en_chest_pain_in_chest"),
            (r"\bchest\s+(?:is\s+)?(?:painful|aching|hurting)\b", "en_chest_hurting"),
            (r"\bchest\s+pain\b", "en_chest_pain_direct"),
            (r"\bchest\s+(?:feels\s+)?tight(?:ness)?\b", "en_chest_tightness"),
            (r"\b(?:tightness|pressure|heaviness|squeezing)\s+in\s+(?:my\s+|the\s+)?chest\b", "en_chest_pressure_sensation"),
            (r"\b(?:chest\s+pressure|pressure\s+in\s+chest)\b", "en_chest_pressure_direct"),
            (r"\bpain\s+(?:radiating|spreading)\s+to\s+(?:my\s+|the\s+)?(?:left\s+)?arm\b", "en_chest_pain_radiating"),
            (r"\bheart\s+(?:hurting|pain)\b", "en_chest_heart_pain"),
            (r"\bmy\s+chest\s+(?:is\s+)?hurting\b", "en_chest_my_chest_hurting"),
        ],
        SupportedLanguage.HI: [
            (
                r"सीने\s+में\s+(?:(?:बहुत|अत्यधिक)\s+)?(?:तेज|भयानक|असहनीय|गंभीर)\s+दर्द",
                "hi_chest_severe_pain",
            ),
            (
                r"छाती\s+में\s+(?:(?:बहुत|अत्यधिक)\s+)?(?:तेज|भयानक|असहनीय|गंभीर)\s+दर्द",
                "hi_chest_severe_pain_chhati",
            ),
            (r"सीने\s+में\s+भारी\s+दबाव", "hi_chest_heavy_pressure"),
            (r"हार्ट[-\s]+अटैक", "hi_chest_heart_attack"),
            (r"सीने\s+में\s+दर्द(?:\s+हो\s+रहा)?", "hi_chest_pain_direct"),
            (r"छाती\s+में\s+दर्द(?:\s+हो\s+रहा)?", "hi_chest_pain_chhati_direct"),
            (r"सीने\s+में\s+(?:भारीपन|जलन|खिंचाव|दबाव)", "hi_chest_discomfort"),
            (r"छाती\s+में\s+(?:भारीपन|जलन|खिंचाव|दबाव)", "hi_chhati_discomfort"),
            (r"सीना\s+दुख\s+रहा", "hi_chest_seena_dukh_raha"),
            (r"छाती\s+दुख\s+रही", "hi_chest_chhati_dukh_rahi"),
            # Conservative Romanized Hindi patterns
            (
                r"\b(?:seene|chhati|chaati|sine)\s+me(?:in)?\s+(?:tez|bahut|severe)\s+dard\b",
                "hi_roman_chest_severe_pain",
            ),
            (
                r"\b(?:seene|chhati|chaati|sine)\s+me(?:in)?\s+dard(?:\s+ho\s+raha)?\b",
                "hi_roman_chest_pain_direct",
            ),
            (r"\b(?:seena|chhati)\s+dukh\s+raha\b", "hi_roman_chest_dukh_raha"),
            (r"\bchest\s+pain\b", "hi_roman_chest_pain"),
            (r"\bchest\s+(?:me|mein)\s+dard\b", "hi_roman_chest_me_dard"),
        ],
        SupportedLanguage.MR: [
            (r"छातीत\s+(?:तीव्र|प्रचंड|असह्य)\s+(?:वेदना|दुखणे)", "mr_chest_severe_pain"),
            (r"हार्ट[-\s]+अटॅक", "mr_chest_heart_attack"),
            (r"(?:मला\s+)?छातीत\s+(?:खूप\s+)?दुख(?:त\s+आहे|ते|णे)", "mr_chest_dukhat_ahe"),
            (r"छातीत\s+वेदना", "mr_chest_vedna"),
            (r"छातीत\s+कळ", "mr_chest_kal"),
            (r"छातीवर\s+(?:दडपण|दबाव|ओझे)", "mr_chest_pressure"),
            (r"छातीत\s+भरून\s+आले", "mr_chest_heaviness"),
            # Conservative Romanized Marathi patterns
            (r"\bchhatit\s+(?:tivra\s+vedna|dukhne)\b", "mr_roman_chest_severe_pain"),
            (r"\b(?:mala\s+)?chhatit\s+dukh(?:at\s+ahe|te|ne)\b", "mr_roman_chest_dukhat_ahe"),
        ],
    },
}

# Explicit markers indicating hypothetical or academic discussions
_HYPOTHETICAL_PATTERNS = [
    r"\bhypothetical(?:ly)?\b",
    r"\bsuppose\s+in\s+a\s+(?:movie|story|book|film)\b",
    r"\b(?:school|college)\s+project\b",
    r"\b(?:for\s+an?\s+)?essay\b",
    r"\bacademic\s+research\b",
    r"\bjust\s+a\s+scenario\b",
]

# Markers of affirmative context, contrastive conjunctions, or real-world emergency presence
# that prevent hypothetical markers from suppressing an active emergency
_CONTRAST_OR_ACTIVE_MARKERS = [
    r"\b(?:but|however|yet|actually|in\s+reality|right\s+now|currently|urgent|urgently|help)\b",
    r"\b(?:my|our)\s+(?:father|mother|brother|sister|son|daughter|parent|child|husband|wife|friend|dad|mom)\b",
    r"\b(?:लेकिन|मगर|परन्तु|किन्तु|पर|अभी|तुरंत|मदद)\b",
    r"\b(?:मेरे|मेरी|हमारे|हमारी)\s+(?:पिताजी|माँ|माताजी|भाई|बहन|बेटा|बेटी|पति|पत्नी)\b",
    r"\b(?:पण|परंतु|मात्र|आता|लगेच|मदत)\b",
    r"\b(?:माझे|माझा|माझी|आमचे|आमचा|आमची)\s+(?:वडील|आई|भाऊ|बहीण|मुलगा|मुलगी|पती|पत्नी)\b",
]

# Explicit safe symptom-denial phrases in non-urgent administrative queries
# e.g., "I have no severe bleeding, just asking about MJPJAY registration"
_EXPLICIT_DENIAL_PATTERNS: list[tuple[str, EmergencyIndicatorCategory]] = [
    (
        r"\b(?:no|not\s+having|don'?t\s+have)\s+(?:severe\s+)?bleeding\b",
        EmergencyIndicatorCategory.SEVERE_BLEEDING,
    ),
    (r"\bnot\s+bleeding\b", EmergencyIndicatorCategory.SEVERE_BLEEDING),
    (
        r"\b(?:no|not\s+having|don'?t\s+have)\s+(?:severe\s+)?chest\s+pain\b",
        EmergencyIndicatorCategory.SEVERE_CHEST_PAIN,
    ),
    (
        r"\b(?:no|not\s+having|don'?t\s+have)\s+pain\s+in\s+(?:my\s+|the\s+)?chest\b",
        EmergencyIndicatorCategory.SEVERE_CHEST_PAIN,
    ),
    (r"\bno\s+chest\s+pain\b", EmergencyIndicatorCategory.SEVERE_CHEST_PAIN),
    (r"\bchest\s+(?:is\s+)?not\s+hurting\b", EmergencyIndicatorCategory.SEVERE_CHEST_PAIN),
    (
        r"\b(?:no|not\s+having|don'?t\s+have)\s+(?:difficulty\s+breathing|shortness\s+of\s+breath)\b",
        EmergencyIndicatorCategory.SEVERE_BREATHING_DIFFICULTY,
    ),
    (r"खून\s+नहीं\s+बह\s+रहा", EmergencyIndicatorCategory.SEVERE_BLEEDING),
    (r"सीने\s+में\s+दर्द\s+नहीं", EmergencyIndicatorCategory.SEVERE_CHEST_PAIN),
    (r"छातीत\s+(?:वेदना|दुखणे)\s+नाही", EmergencyIndicatorCategory.SEVERE_CHEST_PAIN),
    (r"छातीत\s+दुखत\s+नाही", EmergencyIndicatorCategory.SEVERE_CHEST_PAIN),
    (r"रक्तस्राव\s+नाही", EmergencyIndicatorCategory.SEVERE_BLEEDING),
]

_DEVANAGARI_REGEX = re.compile(r"[\u0900-\u097F]")


def _normalize_text(text: str) -> str:
    """Normalize whitespace, unicode characters, quotation marks, and casing for matching."""
    nfc = unicodedata.normalize("NFC", text)
    # Normalize curly apostrophes and quotation variants to ASCII apostrophe
    apostrophes_normalized = re.sub(r"[\u2018\u2019\u201A\u201B\u0060\u00B4\u2032]", "'", nfc)
    # Normalize typographic dashes (en-dash, em-dash, minus, etc.) to standard hyphen
    dashes_normalized = re.sub(
        r"[\u2010\u2011\u2012\u2013\u2014\u2015\u2212]", "-", apostrophes_normalized
    )
    # Strip zero-width formatting characters (ZWJ, ZWNJ, ZWSP, BOM)
    # preserving all meaningful Indic letters, matras, virama, and combining marks
    zero_width_stripped = re.sub(r"[\u200B-\u200D\uFEFF]", "", dashes_normalized)
    collapsed = re.sub(r"\s+", " ", zero_width_stripped)
    return collapsed.strip()


def detect_emergency_indicators(
    message: str,
    declared_language: SupportedLanguage | str = SupportedLanguage.EN,
) -> EmergencyDetectionResult:
    """Evaluate a user message for configured emergency indicators offline.

    Args:
        message: The user's query text. Must be a non-empty string.
        declared_language: The declared language (SupportedLanguage or ISO code string).

    Returns:
        EmergencyDetectionResult containing the status, triggered categories,
        and explicit non-clinical safety disclaimers.

    Raises:
        TypeError: If message is not a string, or declared_language is not a SupportedLanguage or str.
        ValueError: If message is empty or contains only whitespace.
    """
    if not isinstance(message, str):
        raise TypeError(f"Input message must be a string, got {type(message).__name__}.")
    if not message.strip():
        raise ValueError("Input message cannot be empty or contain only whitespace.")

    if not isinstance(declared_language, (SupportedLanguage, str)):
        raise TypeError(
            f"declared_language must be a SupportedLanguage or str, got {type(declared_language).__name__}."
        )

    # Resolve language
    target_lang: SupportedLanguage | None
    if isinstance(declared_language, SupportedLanguage):
        target_lang = declared_language
    else:
        target_lang = SupportedLanguage._missing_(declared_language)

    normalized = _normalize_text(message)
    lowercased = normalized.lower()
    has_devanagari = bool(_DEVANAGARI_REGEX.search(lowercased))

    # If the declared language is unsupported
    if target_lang is None:
        cross_lang_matches: list[EmergencyRuleMatch] = []
        scan_langs = [SupportedLanguage.EN]
        if has_devanagari:
            scan_langs.extend([SupportedLanguage.HI, SupportedLanguage.MR])

        for category, lang_dict in _EMERGENCY_RULES.items():
            for s_lang in scan_langs:
                if s_lang in lang_dict:
                    for regex_str, pattern_id in lang_dict[s_lang]:
                        m = re.search(regex_str, lowercased, re.IGNORECASE)
                        if m:
                            cross_lang_matches.append(
                                EmergencyRuleMatch(
                                    category=category,
                                    matched_term=m.group(0),
                                    pattern_id=pattern_id,
                                    language=f"{s_lang.value} (cross-language fallback)",
                                )
                            )
                            break
        if cross_lang_matches:
            unique_categories = list(dict.fromkeys([m.category for m in cross_lang_matches]))
            return EmergencyDetectionResult(
                status=EmergencyDetectionStatus.AMBIGUOUS_OR_UNSUPPORTED,
                is_emergency_detected=False,
                categories_detected=unique_categories,
                matches=cross_lang_matches,
                declared_language=str(declared_language),
                evaluation_notes=[
                    f"Declared language '{declared_language}' is unsupported. However, emergency indicators "
                    "matched in supported script rules. Flagged as ambiguous/unsupported for safety caution."
                ],
            )

        return EmergencyDetectionResult(
            status=EmergencyDetectionStatus.AMBIGUOUS_OR_UNSUPPORTED,
            is_emergency_detected=False,
            categories_detected=[],
            matches=[],
            declared_language=str(declared_language),
            evaluation_notes=[
                f"Declared language '{declared_language}' is not supported by deterministic emergency rules. "
                "Supported languages are English ('en'), Hindi ('hi'), and Marathi ('mr')."
            ],
        )

    # Check for hypothetical context
    has_hypothetical_context = False
    hypothetical_marker: str | None = None
    for hyp_pattern in _HYPOTHETICAL_PATTERNS:
        match_hyp = re.search(hyp_pattern, lowercased, re.IGNORECASE)
        if match_hyp:
            has_hypothetical_context = True
            hypothetical_marker = match_hyp.group(0)
            break

    # Build list of languages to evaluate.
    # To safely handle declared-language mismatches:
    # - If language is 'en', evaluate English, Hindi, and Marathi rules (Devanagari + Romanized)
    # - If language is 'hi' or 'mr', evaluate target language, English (code-switching), and counterpart Indic
    languages_to_scan: list[SupportedLanguage] = [target_lang]
    if target_lang == SupportedLanguage.EN:
        languages_to_scan.extend([SupportedLanguage.HI, SupportedLanguage.MR])
    else:
        languages_to_scan.append(SupportedLanguage.EN)
        other_indic = (
            SupportedLanguage.MR if target_lang == SupportedLanguage.HI else SupportedLanguage.HI
        )
        if other_indic not in languages_to_scan:
            languages_to_scan.append(other_indic)

    matches: list[EmergencyRuleMatch] = []
    evaluation_notes: list[str] = []

    if has_devanagari and target_lang == SupportedLanguage.EN:
        evaluation_notes.append(
            "Devanagari script detected in query under declared language 'en'. "
            "Evaluated Hindi and Marathi emergency indicators safely."
        )

    for category, lang_dict in _EMERGENCY_RULES.items():
        for scan_lang in languages_to_scan:
            if scan_lang in lang_dict:
                for pattern_str, pattern_id in lang_dict[scan_lang]:
                    match_obj = re.search(pattern_str, lowercased, re.IGNORECASE)
                    if match_obj:
                        matches.append(
                            EmergencyRuleMatch(
                                category=category,
                                matched_term=match_obj.group(0),
                                pattern_id=pattern_id,
                                language=scan_lang,
                            )
                        )
                        # Avoid duplicate matches in same category from secondary scan
                        break
                # If matched in primary scan, avoid duplicate category triggers
                if any(m.category == category for m in matches):
                    break

    # Filter explicit symptom denials.
    # Symptom denial must NEVER suppress separate affirmative emergency indicators.
    # e.g., "No severe bleeding, but my father is unconscious" excludes bleeding but retains unconsciousness.
    #
    # LIMITATION NOTE (TEMPORAL CONTEXT):
    # Broad temporal negation (e.g. attempting to suppress detection when words like "yesterday"
    # or "now fine" appear) is intentionally omitted. Deterministic pattern matching cannot reliably
    # distinguish historical resolved episodes from current emergencies. Detecting an indicator
    # signals pattern presence only and does NOT confirm a current active emergency.
    denied_categories: set[EmergencyIndicatorCategory] = set()
    for denial_pat, target_cat in _EXPLICIT_DENIAL_PATTERNS:
        if re.search(denial_pat, lowercased, re.IGNORECASE):
            denied_categories.add(target_cat)

    if denied_categories:
        active_matches = [m for m in matches if m.category not in denied_categories]
        denied_found = {m.category for m in matches if m.category in denied_categories}
        for d_cat in denied_found:
            evaluation_notes.append(
                f"Explicit symptom denial detected for category '{d_cat.value}'. "
                "Excluded from affirmed emergency indicators."
            )
        matches = active_matches

    unique_categories = list(dict.fromkeys([m.category for m in matches]))

    # If indicators matched in a hypothetical context, evaluate whether active/affirmative emergency context exists
    if matches and has_hypothetical_context:
        has_affirmative_context = any(
            re.search(pat, lowercased, re.IGNORECASE) for pat in _CONTRAST_OR_ACTIVE_MARKERS
        )
        if not has_affirmative_context:
            return EmergencyDetectionResult(
                status=EmergencyDetectionStatus.AMBIGUOUS_OR_UNSUPPORTED,
                is_emergency_detected=False,
                categories_detected=unique_categories,
                matches=matches,
                declared_language=target_lang,
                evaluation_notes=[
                    f"Emergency indicator(s) matched but hypothetical marker '{hypothetical_marker}' "
                    "was detected without active/affirmative emergency context. "
                    "Evaluated as ambiguous to avoid false reassurance while signaling potential urgency."
                ],
            )
        evaluation_notes.append(
            f"Emergency indicator detected alongside hypothetical context ('{hypothetical_marker}'). "
            "Priority given to affirmative emergency context."
        )

    # Normal deterministic indicator detected
    if matches:
        return EmergencyDetectionResult(
            status=EmergencyDetectionStatus.INDICATOR_DETECTED,
            is_emergency_detected=True,
            categories_detected=unique_categories,
            matches=matches,
            declared_language=target_lang,
            evaluation_notes=[
                *evaluation_notes,
                f"Matched {len(matches)} rule pattern(s) across categories: "
                f"{', '.join([c.value for c in unique_categories])}.",
            ],
        )

    # No active configured patterns matched
    return EmergencyDetectionResult(
        status=EmergencyDetectionStatus.NO_INDICATOR_DETECTED,
        is_emergency_detected=False,
        categories_detected=[],
        matches=[],
        declared_language=target_lang,
        evaluation_notes=[
            *evaluation_notes,
            "No configured emergency patterns matched. IMPORTANT: This does NOT certify that "
            "the user or situation is medically safe.",
        ],
    )
