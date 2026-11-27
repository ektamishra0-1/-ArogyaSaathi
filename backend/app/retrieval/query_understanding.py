"""Healthcare Query Understanding and Expansion Layer for ArogyaSaathi.

Analyzes natural-language user queries in English, Hindi, Marathi, and Hinglish
to extract clinical/navigational intent, identify the relevant healthcare domain,
and expand queries with authoritative Indian Public Health Standards (IPHS 2022)
and National/State Health Scheme terminology.

GOVERNANCE INVARIANTS:
1. 100% Deterministic & Offline: No external network calls, APIs, or LLMs.
2. Multilingual: Handles English, Hindi (Devanagari & Romanized/Hinglish), and
   Marathi (Devanagari & Romanized).
3. Precision Boosting: Bridges colloquial user language (e.g. "itching", "daane",
   "rashes", "garbhvati", "sugar") to formal public health cataloguing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum

from app.safety.emergency_detector import SupportedLanguage


class HealthcareDomain(StrEnum):
    """Categorical healthcare domains for public health navigation."""

    SKIN_DERMATOLOGY = "skin_dermatology"
    MATERNAL_ANC = "maternal_anc"
    CHILD_PEDIATRIC = "child_pediatric"
    FINANCIAL_SCHEMES = "financial_schemes"
    CHRONIC_NCD_MEDICINES = "chronic_ncd_medicines"
    DIALYSIS_RENAL = "dialysis_renal"
    TELEMEDICINE_MENTAL = "telemedicine_mental"
    GENERAL_PRIMARY_CARE = "general_primary_care"


@dataclass(frozen=True)
class QueryUnderstandingResult:
    """Structured extraction of query intent and domain classification."""

    original_query: str
    expanded_query: str
    detected_domains: list[HealthcareDomain] = field(default_factory=list)
    is_scheme_query: bool = False
    is_maternal_query: bool = False
    is_pediatric_query: bool = False
    is_skin_query: bool = False


# Domain-specific trigger patterns across EN, HI (Devanagari & Roman), MR (Devanagari & Roman)
_DOMAIN_PATTERNS: dict[HealthcareDomain, list[str]] = {
    HealthcareDomain.SKIN_DERMATOLOGY: [
        r"\b(?:rash(?:es)?|itch(?:ing|y)?|skin\s+(?:problem|infection|condition|disease|allergy))\b",
        r"\b(?:boils?|abscess(?:es)?|scabies|fungal|ringworm|eczema|dermatitis|hives|urticaria)\b",
        r"(?:खुजली|खाज|दाने|चकत्ते|फुंसी|फोड़ा|त्वचा|त्वचा\s+रोग|चमड़ी)",
        r"\b(?:khujli|daane|daaney|phunsi|tvacha|chamdi|khaj|pural|phod)\b",
    ],
    HealthcareDomain.MATERNAL_ANC: [
        r"\b(?:pregnant|pregnancy|expecting|trimester|antenatal|anc|childbirth|delivery|baby\s+birth)\b",
        r"\b(?:mcp\s+card|mother\s+and\s+child|maternal\s+health)\b",
        r"(?:गर्भवती|गर्भावस्था|प्रसव|जच्चा|बच्चा\s+होने\s+वाला|गोद\s+भराई|गर्भ|डिलीवरी)",
        r"(?:गरोदर|गरोदरपण|प्रसूती|बाळंतपण|तपासणी)",
        r"\b(?:garbhvati|garbhavastha|prasav|jacha|delivery|garodar|prasuti)\b",
    ],
    HealthcareDomain.CHILD_PEDIATRIC: [
        r"\b(?:child(?:ren)?|baby|infant|toddler|pediatric|newborn)\b",
        r"\b(?:fever|temperature|cough|cold|diarrhea|vomiting|loose\s+motions|immunization|vaccin(?:e|ation))\b",
        r"(?:बच्चा|बच्चे|शिशु|बुखार|ताप|खांसी|जुकाम|दस्त|उल्टी|टीका|टीकाकरण)",
        r"(?:लहान\s+मूल|बाळ|ताप|खोकला|जुलाब|उलटी|लस|लसीकरण)",
        r"\b(?:bacha|bachha|shishu|bukhar|taap|khansi|dast|ulti|teeka|baal|lasikaran)\b",
    ],
    HealthcareDomain.FINANCIAL_SCHEMES: [
        r"\b(?:afford|cannot\s+afford|can'?t\s+afford|no\s+money|poor|cost|expensive|charges|fees)\b",
        r"\b(?:surgery|operation|hospitalization|admit|admitted|treatment\s+cost)\b",
        r"\b(?:scheme|ayushman|pmjay|pm-jay|mjpjay|ration\s+card|cashless|free\s+treatment|5\s+lakh)\b",
        r"(?:पैसे\s+नहीं|गरीब|खर्च|योजना|आयुष्मान|पीएमजेएवाई|राशन\s*कार्ड|मुफ्त\s+इलाज|शस्त्रक्रिया|ऑपरेशन|अस्पताल\s+भर्ती)",
        r"(?:पैसे\s+नाहीत|गरीब|खर्च|योजना|आयुष्यमान|शिधापत्रिका|मोफत\s+उपचार|शस्त्रक्रिया|हॉस्पिटल\s+दाखल)",
        r"\b(?:paise\s+nah(?:i|ee|y)|garib|yojana|ration\s+card|muft\s+ilaj|shastrakriya|rokda)\b",
    ],
    HealthcareDomain.CHRONIC_NCD_MEDICINES: [
        r"\b(?:diabetes|diabetic|sugar|bp|blood\s+pressure|hypertension|heart\s+patient|cardiac)\b",
        r"\b(?:costly\s+medicines?|expensive\s+medicines?|medicine\s+price|cheap\s+medicines?|generic\s+medicines?)\b",
        r"\b(?:jan\s+aushadhi|pmbjp|pharmacy|dispensing\s+medicines?)\b",
        r"(?:शुगर|डायबिटीज|मधुमेह|बीपी|ब्लड\s+प्रेशर|रक्तचाप|दवा\s+महंगी|सस्ती\s+दवा|जन\s+औषधि)",
        r"(?:मधुमेह|रक्तदाब|औषधे\s+महाग|स्वस्त\s+औषधे|जन\s+औषधी)",
        r"\b(?:sugar|BP|madhumeh|raktadaab|dawa\s+mehngi|sasti\s+dawa|jan\s+aushadhi)\b",
    ],
    HealthcareDomain.DIALYSIS_RENAL: [
        r"\b(?:dialysis|kidney|renal|hemodialysis|kidney\s+failure)\b",
        r"(?:डायलिसिस|किडनी|गुर्दा|मूत्रपिंड)",
        r"\b(?:dialysis|gurda|mutrapind)\b",
    ],
    HealthcareDomain.TELEMEDICINE_MENTAL: [
        r"\b(?:online\s+doctor|teleconsultation|phone\s+doctor|call\s+doctor|esanjeevani)\b",
        r"\b(?:mental\s+health|depression|anxiety|stress|tele\s+manas|helpline\s+104|108)\b",
        r"(?:ऑनलाइन\s+डॉक्टर|फोन\s+पर\s+डॉक्टर|मानसिक\s+स्वास्थ्य|तनाव|डिप्रेशन|हेल्पलाइन\s*104)",
        r"(?:फोनवर\s+डॉक्टर|मानसिक\s+आरोग्य|ताण|हेल्पलाइन\s*104)",
    ],
}

# Formal expansion phrases mapped to domains
_EXPANSION_KEYWORDS: dict[HealthcareDomain, str] = {
    HealthcareDomain.SKIN_DERMATOLOGY: (
        "skin infections rash itching dermatitis scabies primary health care Sub-Health Centre "
        "Ayushman Arogya Mandir Primary Health Centre Community Health Officer examination"
    ),
    HealthcareDomain.MATERNAL_ANC: (
        "care in pregnancy maternal health antenatal care ANC registration checkup "
        "Mother and Child Protection MCP card IFA calcium supplementation Sub-Health Centre PHC delivery"
    ),
    HealthcareDomain.CHILD_PEDIATRIC: (
        "childhood illness pediatric management common fevers acute respiratory infection ARI "
        "diarrhoea primary health centre Sub-Health Centre immunization"
    ),
    HealthcareDomain.FINANCIAL_SCHEMES: (
        "Ayushman Bharat PM-JAY MJPJAY cashless coverage secondary tertiary hospitalization "
        "empanelled hospital eligible ration card Arogyamitra 5 lakh pre-authorization"
    ),
    HealthcareDomain.CHRONIC_NCD_MEDICINES: (
        "non communicable diseases NCD clinic screening diabetes hypertension dispensing "
        "essential medicines Jan Aushadhi Kendra Sub-Health Centre PHC"
    ),
    HealthcareDomain.DIALYSIS_RENAL: (
        "dialysis hemodialysis Pradhan Mantri National Dialysis Programme PMNDP "
        "District Hospital Sub-District Hospital MJPJAY cashless"
    ),
    HealthcareDomain.TELEMEDICINE_MENTAL: (
        "eSanjeevani teleconsultation Community Health Officer specialist consultation "
        "Tele-MANAS mental health helpline 104 108"
    ),
}


def analyze_and_expand_query(
    query: str,
    language: SupportedLanguage | str = SupportedLanguage.EN,
) -> QueryUnderstandingResult:
    """Analyze query intent and expand with relevant healthcare terms for retrieval.

    Args:
        query: User input query string.
        language: Interaction language (en, hi, mr).

    Returns:
        QueryUnderstandingResult containing detected domains and expanded query string.
    """
    clean_query = query.strip()
    lowered = clean_query.lower()

    detected_domains: list[HealthcareDomain] = []

    for domain, patterns in _DOMAIN_PATTERNS.items():
        for pat in patterns:
            if re.search(pat, lowered, re.IGNORECASE):
                if domain not in detected_domains:
                    detected_domains.append(domain)
                break

    # If no specific domain detected, default to general primary care
    if not detected_domains:
        detected_domains.append(HealthcareDomain.GENERAL_PRIMARY_CARE)

    expansion_parts: list[str] = [clean_query]
    for domain in detected_domains:
        if domain in _EXPANSION_KEYWORDS:
            expansion_parts.append(_EXPANSION_KEYWORDS[domain])

    expanded_query = " ".join(expansion_parts).strip()

    return QueryUnderstandingResult(
        original_query=clean_query,
        expanded_query=expanded_query,
        detected_domains=detected_domains,
        is_scheme_query=HealthcareDomain.FINANCIAL_SCHEMES in detected_domains,
        is_maternal_query=HealthcareDomain.MATERNAL_ANC in detected_domains,
        is_pediatric_query=HealthcareDomain.CHILD_PEDIATRIC in detected_domains,
        is_skin_query=HealthcareDomain.SKIN_DERMATOLOGY in detected_domains,
    )
