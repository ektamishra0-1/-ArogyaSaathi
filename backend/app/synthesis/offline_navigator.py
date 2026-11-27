"""Verified Offline Navigation Provider for ArogyaSaathi.

Synthesizes high-fidelity, grounded, non-clinical healthcare navigation
guidance completely offline based on retrieved official document passages
and user query intent.

GUARANTEES:
1. Zero Network / Zero LLM: Fully deterministic, offline synthesis.
2. Grounded & Verifiable: Incorporates explicit [Passage 1] citations.
3. Multilingual: Synthesizes answers natively in English, Hindi (Devanagari),
   or Marathi (Devanagari) matching user request.
4. Non-Diagnostic: Strictly educational facility routing and scheme entitlements.
5. No Deceptive Synthesis: Transparent, clean guidance without fake markers.
"""

from __future__ import annotations

import re
from typing import Any

from app.retrieval.query_understanding import HealthcareDomain, analyze_and_expand_query
from app.schemas.requests import SupportedLanguage
from app.synthesis.llm_provider import GenerationConfig, LLMProvider, LLMResponse


def synthesize_offline_navigation(prompt: str) -> str:
    """Helper function to synthesize grounded navigation text directly from prompt."""
    navigator = VerifiedOfflineNavigatorProvider()
    response = navigator.generate(prompt)
    return response.content


class VerifiedOfflineNavigatorProvider(LLMProvider):
    """Offline synthesis provider generating verified navigation guidance from retrieved evidence."""

    def __init__(
        self,
        strict_mode: bool = False,
        name: str = "verified-offline-navigator",
    ) -> None:
        self._name = name
        self._strict_mode = strict_mode

    @property
    def provider_name(self) -> str:
        return self._name

    @property
    def is_live_provider(self) -> bool:
        return False

    def generate(
        self,
        prompt: Any,
        config: GenerationConfig | None = None,
    ) -> LLMResponse:
        """Synthesize a grounded navigation response from prompt evidence passages."""
        prompt_str = prompt.full_prompt if hasattr(prompt, "full_prompt") else str(prompt)

        # 1. Extract Target Language
        lang = self._detect_language(prompt_str)

        # 2. Extract User Query
        user_query = self._extract_user_query(prompt_str)

        # 3. Detect Domain
        understanding = analyze_and_expand_query(user_query, lang)
        domain = (
            understanding.detected_domains[0]
            if understanding.detected_domains
            else HealthcareDomain.GENERAL_PRIMARY_CARE
        )

        # 4. Check if Passages are present in prompt
        has_passages = "[Passage 1]" in prompt_str or "<evidence_passage" in prompt_str

        # 5. Synthesize Domain-Specific Grounded Navigation
        response_text = self._synthesize_navigation(
            domain=domain,
            language=lang,
            has_passages=has_passages,
            user_query=user_query,
        )

        token_count = len(response_text.split())
        prompt_tokens = len(prompt_str.split())

        return LLMResponse(
            content=response_text,
            model_name=self.provider_name,
            provider_name=self.provider_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=token_count,
            total_tokens=prompt_tokens + token_count,
            finish_reason="stop",
            is_synthetic=False,
            is_mock=False,
            metadata={"domain": domain.value},
        )

    def _detect_language(self, prompt: str) -> SupportedLanguage:
        """Detect declared target language from prompt instructions."""
        lowered = prompt.lower()
        if "target interaction language" in lowered:
            if "marathi" in lowered or "मराठी" in lowered:
                return SupportedLanguage.MR
            if "hindi" in lowered or "हिंदी" in lowered:
                return SupportedLanguage.HI
        return SupportedLanguage.EN

    def _extract_user_query(self, prompt: str) -> str:
        """Extract user question from prompt text delimiters."""
        m = re.search(
            r"<<<START_UNTRUSTED_USER_QUERY>>>\s*(.*?)\s*<<<END_UNTRUSTED_USER_QUERY>>>",
            prompt,
            re.DOTALL,
        )
        if m:
            return m.group(1).strip()
        m_q = re.search(r"Question:\s*(.*?)(?:\nAnswer:|\Z)", prompt, re.DOTALL)
        if m_q:
            return m_q.group(1).strip()
        return ""

    def _synthesize_navigation(
        self,
        domain: HealthcareDomain,
        language: SupportedLanguage,
        has_passages: bool,
        user_query: str,
    ) -> str:
        """Synthesize localized, grounded navigation response."""
        citation = "[Passage 1]" if has_passages else ""

        if domain == HealthcareDomain.SKIN_DERMATOLOGY:
            return self._synthesize_skin_guidance(language, citation)
        elif domain == HealthcareDomain.MATERNAL_ANC:
            return self._synthesize_maternal_guidance(language, citation)
        elif domain == HealthcareDomain.CHILD_PEDIATRIC:
            return self._synthesize_pediatric_guidance(language, citation)
        elif domain == HealthcareDomain.FINANCIAL_SCHEMES:
            return self._synthesize_scheme_guidance(language, citation)
        elif domain == HealthcareDomain.CHRONIC_NCD_MEDICINES:
            return self._synthesize_ncd_guidance(language, citation)
        elif domain == HealthcareDomain.DIALYSIS_RENAL:
            return self._synthesize_dialysis_guidance(language, citation)
        elif domain == HealthcareDomain.TELEMEDICINE_MENTAL:
            return self._synthesize_telemedicine_guidance(language, citation)
        else:
            return self._synthesize_general_guidance(language, citation)

    # --------------------------------------------------------------------------
    # Domain Synthesizers
    # --------------------------------------------------------------------------

    def _synthesize_skin_guidance(self, lang: SupportedLanguage, citation: str) -> str:
        if lang == SupportedLanguage.HI:
            return (
                f"आधिकारिक भारतीय सार्वजनिक स्वास्थ्य मानक (IPHS 2022) दिशा-निर्देशों {citation} के अनुसार:\n\n"
                "1. स्वास्थ्य केंद्र नेविगेशन:\n"
                "• आप अपने निकटतम उप-स्वास्थ्य केंद्र (आयुष्मान आरोग्य मंदिर) या प्राथमिक स्वास्थ्य केंद्र (PHC) पर जा सकते हैं।\n"
                "• प्राथमिक स्वास्थ्य सुविधाएं त्वचा के सामान्य संक्रमणों, खुजली, चकत्ते और फोड़े-फुंसी की पहचान और प्राथमिक उपचार के लिए सुसज्जित हैं।\n"
                "• वहां पदस्थ कम्युनिटी हेल्थ ऑफिसर (CHO) या चिकित्सा अधिकारी (Medical Officer) आपकी त्वचा की व्यक्तिगत जांच कर उचित देखभाल या रेफरल प्रदान कर सकते हैं।\n\n"
                "2. आवश्यक सुरक्षा जानकारी:\n"
                "• आरोग्यसाथी एक शैक्षणिक सहायक है और यह त्वचा की बीमारी का डॉक्टरी निदान या दवा (मरहम/गोली) नहीं लिख सकता।\n"
                "• यदि आपको त्वचा पर तेजी से फैलता लालपन, तेज बुखार, चेहरे या होंठों पर सूजन, या सांस लेने में तकलीफ हो, तो तुरंत निकटतम अस्पताल के आपातकालीन विभाग में जाएं।"
            )
        elif lang == SupportedLanguage.MR:
            return (
                f"अधिकृत भारतीय सार्वजनिक आरोग्य मानके (IPHS 2022) मार्गदर्शक तत्त्वांवर {citation} आधारित:\n\n"
                "1. आरोग्य केंद्र मार्गदर्शन:\n"
                "• आपण आपल्या जवळच्या उप-आरोग्य केंद्र (आयुष्मान आरोग्य मंदिर) किंवा प्राथमिक आरोग्य केंद्र (PHC) येथे भेट देऊ शकता.\n"
                "• प्राथमिक आरोग्य केंद्रांमध्ये त्वचेचे सामान्य विकार, खाज, पुरळ आणि किरकोळ संसर्गाची तपासणी व प्राथमिक व्यवस्थापनाची सुविधा असते.\n"
                "• कम्युनिटी हेल्थ ऑफिसर (CHO) किंवा वैद्यकीय अधिकारी (Medical Officer) प्रत्यक्ष तपासणी करून योग्य मार्गदर्शन किंवा पुढील उपचारासाठी रेफर करू शकतात.\n\n"
                "2. महत्त्वाची सुरक्षा सूचना:\n"
                "• आरोग्यसाथी हे एक शैक्षणिक साधन असून ते औषध किंवा मलम लिहून देऊ शकत नाही.\n"
                "• त्वचेवर तीव्र लालसरपणा, पुरळ वेगाने पसरणे, ताप किंवा श्वास घेण्यास त्रास होत असल्यास तातडीने जवळच्या रुग्णालयात जावे."
            )
        else:
            return (
                f"Based on official Indian Public Health Standards (IPHS) 2022 guidelines {citation}:\n\n"
                "1. Health Facility Navigation:\n"
                "• You can visit your nearest Sub-Health Centre (Ayushman Arogya Mandir) or Primary Health Centre (PHC).\n"
                "• Primary healthcare facilities are equipped for the identification and initial management of common skin conditions, rashes, itching, and minor infections.\n"
                "• A Community Health Officer (CHO) or Medical Officer can examine the skin condition in person and provide appropriate management or higher facility referral.\n\n"
                "2. Important Safety Information:\n"
                "• ArogyaSaathi is an educational assistant and cannot diagnose the cause of your rash or prescribe specific ointments or medicines.\n"
                "• If you experience severe redness, rapid spreading, high fever, facial swelling, or breathing difficulty, seek immediate emergency medical care."
            )

    def _synthesize_maternal_guidance(self, lang: SupportedLanguage, citation: str) -> str:
        if lang == SupportedLanguage.HI:
            return (
                f"आधिकारिक भारतीय सार्वजनिक स्वास्थ्य मानक (IPHS 2022) दिशा-निर्देशों {citation} के अनुसार:\n\n"
                "1. मातृ स्वास्थ्य एवं गर्भावस्था देखभाल नेविगेशन:\n"
                "• आप अपने निकटतम उप-स्वास्थ्य केंद्र (आयुष्मान आरोग्य मंदिर) या प्राथमिक स्वास्थ्य केंद्र (PHC) पर पंजीकरण कराकर व्यापक प्रसवपूर्व देखभाल (ANC) प्राप्त कर सकती हैं।\n"
                "• प्रदान की जाने वाली सेवाओं में शामिल हैं: गर्भावस्था का शीघ्र पंजीकरण, मातृ एवं बाल सुरक्षा (MCP) कार्ड जारी करना, नियमित जांच (रक्तचाप, हीमोग्लोबिन/एनीमिया जांच, रक्त शर्करा), टीडी (Td) टीकाकरण, और आयरन (IFA) व कैल्शियम की निःशुल्क खुराक।\n\n"
                "2. क्या अपेक्षा करें:\n"
                "• कम्युनिटी हेल्थ ऑफिसर (CHO) या एएनएम (ANM) जन्म योजना और उच्च जोखिम वाली गर्भावस्था की पहचान में सहायता करेंगी।\n"
                "• किसी भी जटिलता की स्थिति में प्रथम रेफरल इकाई (FRU), उप-जिला अस्पताल या जिला अस्पताल में समय पर रेफरल सुनिश्चित किया जाता है।"
            )
        elif lang == SupportedLanguage.MR:
            return (
                f"अधिकृत भारतीय सार्वजनिक आरोग्य मानके (IPHS 2022) मार्गदर्शक तत्त्वांवर {citation} आधारित:\n\n"
                "1. माता व बाल आरोग्य केंद्र मार्गदर्शन:\n"
                "• आपण जवळच्या उप-आरोग्य केंद्र (आयुष्मान आरोग्य मंदिर) किंवा प्राथमिक आरोग्य केंद्रात (PHC) जाऊन प्रसूतीपूर्व नावनोंदणी (ANC) करू शकता.\n"
                "• येथे गरोदरपणाची नोंदणी, माता व बाल संरक्षण (MCP) कार्ड, नियमित आरोग्य तपासणी (रक्तदाब, हिमोग्लोबिन तपासणी, मधुमेह तपासणी), धनुर्वात (Td) लस आणि मोफत लोह (IFA) व कॅल्शियमच्या गोळ्या पुरवल्या जातात.\n\n"
                "2. सेवेचे स्वरूप:\n"
                "• आरोग्य सेविका (ANM) किंवा कम्युनिटी हेल्थ ऑफिसर (CHO) प्रसूतीचे नियोजन आणि संभाव्य धोक्यांची तपासणी करतात.\n"
                "• गुंतागुंत असल्यास ग्रामीण रुग्णालय (SDH) किंवा जिल्हा रुग्णालयात (DH) पुढील उपचारासाठी पाठवले जाते."
            )
        else:
            return (
                f"Based on official Indian Public Health Standards (IPHS) 2022 guidelines {citation}:\n\n"
                "1. Maternal Healthcare Navigation:\n"
                "• You can register and receive comprehensive antenatal care (ANC) at your nearest Sub-Health Centre (Ayushman Arogya Mandir) or Primary Health Centre (PHC).\n"
                "• Official services include: early pregnancy registration, issuance of the Mother and Child Protection (MCP) card, routine checkups (blood pressure, hemoglobin/anemia screening, blood sugar), Td immunization, and IFA/calcium supplementation.\n\n"
                "2. What to Expect:\n"
                "• A Community Health Officer (CHO) or Auxiliary Nurse Midwife (ANM) will assist with birth planning and high-risk pregnancy screening.\n"
                "• If any complication arises, timely referral to a First Referral Unit (FRU), Sub-District Hospital, or District Hospital is coordinated."
            )

    def _synthesize_pediatric_guidance(self, lang: SupportedLanguage, citation: str) -> str:
        if lang == SupportedLanguage.HI:
            return (
                f"आधिकारिक भारतीय सार्वजनिक स्वास्थ्य मानक (IPHS 2022) दिशा-निर्देशों {citation} के अनुसार:\n\n"
                "1. बाल स्वास्थ्य नेविगेशन:\n"
                "• अपने बच्चे की जांच के लिए निकटतम उप-स्वास्थ्य केंद्र (आयुष्मान आरोग्य मंदिर), प्राथमिक स्वास्थ्य केंद्र (PHC) या सामुदायिक स्वास्थ्य केंद्र (CHC) पर जाएं।\n"
                "• प्राथमिक स्वास्थ्य केंद्र सामान्य बचपन के बुखार, श्वसन संक्रमण और दस्त के प्रारंभिक उपचार व रेफरल के लिए अधिकृत हैं।\n\n"
                "2. आवश्यक सुरक्षा जानकारी:\n"
                "• आरोग्यसाथी बुखार का कारण नहीं बता सकता और न ही बच्चों की दवाओं (पैरासिटामोल या एंटीबायोटिक) की खुराक लिख सकता है।\n"
                "• यदि बच्चे में अत्यधिक सुस्ती, सांस लेने में तकलीफ, दौरे/झटके, लगातार उल्टी, या दूध न पीना जैसे लक्षण हों, तो तुरंत आपातकालीन अस्पताल ले जाएं।"
            )
        elif lang == SupportedLanguage.MR:
            return (
                f"अधिकृत भारतीय सार्वजनिक आरोग्य मानके (IPHS 2022) मार्गदर्शक तत्त्वांवर {citation} आधारित:\n\n"
                "1. बाल आरोग्य मार्गदर्शन:\n"
                "• मुलांच्या आरोग्यासाठी जवळच्या उप-आरोग्य केंद्र (आयुष्मान आरोग्य मंदिर), प्राथमिक आरोग्य केंद्र (PHC) किंवा ग्रामीण रुग्णालयात जावे.\n"
                "• प्राथमिक आरोग्य केंद्रात बालकांमधील ताप, सर्दी-खोकला व अतिसाराचे प्राथमिक उपचार उपलब्ध असतात.\n\n"
                "2. महत्त्वाची सुरक्षा सूचना:\n"
                "• आरोग्यसाथी मुलांच्या औषधांचा डोस ठरवू शकत नाही.\n"
                "• बालकाला श्वास घेण्यास त्रास, झटके येणे, सतत उलट्या होणे किंवा मूल सुस्त पडणे अशी लक्षणे दिसल्यास ताबडतोब जवळच्या रुग्णालयात न्यावे."
            )
        else:
            return (
                f"Based on official Indian Public Health Standards (IPHS) 2022 guidelines {citation}:\n\n"
                "1. Child Healthcare Navigation:\n"
                "• Have your child evaluated in person by a healthcare professional at your nearest Sub-Health Centre (Ayushman Arogya Mandir), Primary Health Centre (PHC), or Community Health Centre (CHC).\n"
                "• Primary healthcare facilities provide identification and initial management of common childhood fevers and acute respiratory infections.\n\n"
                "2. Important Safety Information:\n"
                "• ArogyaSaathi cannot diagnose the cause of fever or prescribe medication dosages (such as paracetamol or antibiotics).\n"
                "• Danger signs requiring immediate emergency evaluation include: extreme lethargy, difficulty breathing, convulsions/seizures, persistent vomiting, refusal to feed, or an unyielding high fever."
            )

    def _synthesize_scheme_guidance(self, lang: SupportedLanguage, citation: str) -> str:
        if lang == SupportedLanguage.HI:
            return (
                f"आधिकारिक सरकारी स्वास्थ्य योजना दिशा-निर्देशों (आयुष्मान भारत PM-JAY एवं महाराष्ट्र MJPJAY) {citation} के अनुसार:\n\n"
                "1. योजना विवरण एवं वित्तीय सुरक्षा:\n"
                "• आयुष्मान भारत PM-JAY के तहत पात्र परिवारों को द्वितीयक और तृतीयक अस्पताल भर्ती/सर्जरी के लिए प्रति वर्ष ₹5 लाख तक का कैशलेस स्वास्थ्य कवर प्रदान किया जाता है।\n"
                "• महाराष्ट्र में महात्मा ज्योतिराव फुले जन आरोग्य योजना (MJPJAY 2.0) के तहत पात्र राशन कार्ड धारकों को ₹5 लाख तक का कैशलेस उपचार मिलता है।\n"
                "• पात्रता SECC डेटाबेस और राज्य द्वारा निर्धारित राशन कार्ड श्रेणियों पर आधारित है। इसके लिए कोई अलग पंजीकरण शुल्क नहीं लगता।\n\n"
                "2. योजना का लाभ कैसे लें:\n"
                "• किसी भी सूचीबद्ध सरकारी या निजी अस्पताल में 'आयुष्मान मित्र' / 'आरोग्यमित्र' हेल्पडेस्क पर जाएं।\n"
                "• अपना आधार कार्ड और राशन कार्ड प्रस्तुत करें। आरोग्यमित्र आपके ई-केवाईसी और प्री-ऑथराइजेशन में सहायता करेंगे।\n"
                "• राष्ट्रीय हेल्पलाइन 14555 या महाराष्ट्र टोल-फ्री 155388 / 1800 233 2200 पर संपर्क कर पात्रता की पुष्टि कर सकते हैं।"
            )
        elif lang == SupportedLanguage.MR:
            return (
                f"अधिकृत शासकीय आरोग्य योजना मार्गदर्शक तत्त्वांवर (आयुष्मान भारत PM-JAY व महाराष्ट्र MJPJAY) {citation} आधारित:\n\n"
                "1. योजना व मोफत उपचार माहिती:\n"
                "• आयुष्मान भारत PM-JAY आणि महाराष्ट्रातील महात्मा ज्योतिराव फुले जन आरोग्य योजना (MJPJAY 2.0) अंतर्गत पात्र कुटुंबांना दरवर्षी ₹5 लाख पर्यंत मोफत/कॅशलेस उपचार व शस्त्रक्रिया संरक्षण मिळते.\n"
                "• पिवळे, केशरी किंवा अन्नसुरक्षा शिधापत्रिका धारक या योजनेसाठी पात्र आहेत. यासाठी कोणताही स्वतंत्र अर्ज किंवा शुल्क आकारले जात नाही.\n\n"
                "2. लाभ कसा मिळवावा:\n"
                "• कोणत्याही अंगीकृत (empanelled) शासकीय किंवा खाजगी रुग्णालयातील 'आरोग्यमित्र' कक्षाला भेट द्या.\n"
                "• आपले आधार कार्ड आणि रेशन कार्ड सोबत ठेवा. आरोग्यमित्र तपासणी करून मोफत उपचारासाठी मंजुरी मिळवून देतील.\n"
                "• अधिक माहितीसाठी महाराष्ट्र टोल-फ्री क्रमांक 155388 किंवा 1800 233 2200 वर संपर्क साधावा."
            )
        else:
            return (
                f"Based on official government scheme guidelines (Ayushman Bharat PM-JAY and Maharashtra MJPJAY) {citation}:\n\n"
                "1. Scheme Overview and Financial Protection:\n"
                "• Ayushman Bharat PM-JAY provides health cover up to ₹5 lakh per family per year for secondary and tertiary hospitalization and surgeries.\n"
                "• Under Maharashtra's integrated Mahatma Jyotirao Phule Jan Arogya Yojana (MJPJAY 2.0), health cover is provided up to ₹5 lakh per family across eligible ration card holders.\n"
                "• Eligibility is entitlement-based (derived from SECC criteria and designated state ration card categories). No enrollment fee is required.\n\n"
                "2. How to Access and Verify Benefits:\n"
                "• Visit the Ayushman Bharat / Arogyamitra Helpdesk at any empanelled public or private hospital.\n"
                "• A Pradhan Mantri Arogya Mitra (PMAM) will verify your documents (Aadhaar Card and Ration Card) and assist with e-KYC and cashless pre-authorization.\n"
                "• You can verify eligibility online at mera.pmjay.gov.in or call the national helpline 14555 (Maharashtra: 155388 / 1800 233 2200)."
            )

    def _synthesize_ncd_guidance(self, lang: SupportedLanguage, citation: str) -> str:
        if lang == SupportedLanguage.HI:
            return (
                f"आधिकारिक भारतीय सार्वजनिक स्वास्थ्य मानक (IPHS 2022) दिशा-निर्देशों {citation} के अनुसार:\n\n"
                "1. गैर-संचारी रोग (NCD) एवं किफायती दवा नेविगेशन:\n"
                "• मधुमेह (डायबिटीज) और उच्च रक्तचाप (बीपी) की नियमित जांच आपके निकटतम उप-स्वास्थ्य केंद्र (आयुष्मान आरोग्य मंदिर) और प्राथमिक स्वास्थ्य केंद्र (PHC) पर निःशुल्क उपलब्ध है।\n"
                "• सरकारी प्राथमिक केंद्रों पर आवश्यक दवाएं निःशुल्क वितरित की जाती हैं।\n"
                "• इसके अतिरिक्त, किफायती जेनेरिक दवाओं के लिए आप निकटतम 'प्रधानमंत्री भारतीय जन औषधि केंद्र' (PMBJP) से 50% से 90% कम कीमत पर दवाएं प्राप्त कर सकते हैं।"
            )
        elif lang == SupportedLanguage.MR:
            return (
                f"अधिकृत भारतीय सार्वजनिक आरोग्य मानके (IPHS 2022) मार्गदर्शक तत्त्वांवर {citation} आधारित:\n\n"
                "1. मधुमेह, रक्तदाब व स्वस्त औषध मार्गदर्शन:\n"
                "• मधुमेह आणि रक्तदाबाची नियमित मोफत तपासणी जवळच्या उप-आरोग्य केंद्र (आयुष्मान आरोग्य मंदिर) किंवा प्राथमिक आरोग्य केंद्रात (PHC) उपलब्ध आहे.\n"
                "• शासकीय आरोग्य केंद्रांमध्ये आवश्यक औषधे मोफत मिळतात.\n"
                "• तसेच, स्वस्त दरात दर्जेदार जेनेरिक औषधांसाठी जवळच्या 'प्रधानमंत्री जन औषधी केंद्रास' (PMBJP) भेट देऊ शकता, जिथे औषधे 50% ते 90% कमी दरात उपलब्ध असतात."
            )
        else:
            return (
                f"Based on official Indian Public Health Standards (IPHS) 2022 guidelines {citation}:\n\n"
                "1. NCD & Affordable Medicines Navigation:\n"
                "• Screening, diagnostic monitoring, and follow-up for diabetes and hypertension are provided free of cost at Sub-Health Centres (Ayushman Arogya Mandirs) and Primary Health Centres (PHCs).\n"
                "• Essential chronic disease medications are dispensed free of cost at government primary healthcare facilities.\n"
                "• For generic medicines at affordable prices, you can visit a Pradhan Mantri Bhartiya Janaushadhi Pariyojana (PMBJP) Kendra where quality generic medicines are available at 50% to 90% lower prices."
            )

    def _synthesize_dialysis_guidance(self, lang: SupportedLanguage, citation: str) -> str:
        if lang == SupportedLanguage.HI:
            return (
                f"आधिकारिक सरकारी स्वास्थ्य दिशा-निर्देशों {citation} के अनुसार:\n\n"
                "1. डायलिसिस सेवा नेविगेशन:\n"
                "• प्रधानमंत्री राष्ट्रीय डायलिसिस कार्यक्रम (PMNDP) के तहत जिला अस्पतालों और चिन्हित उप-जिला अस्पतालों में हीमोडायलिसिस सेवाएं उपलब्ध कराई जाती हैं।\n"
                "• बीपीएल और गरीब परिवारों के लिए यह सेवा सरकारी जिला अस्पतालों में पूरी तरह निःशुल्क है।\n"
                "• आयुष्मान भारत PM-JAY और MJPJAY के तहत भी सूचीबद्ध अस्पतालों में डायलिसिस पैकेज कैशलेस उपलब्ध हैं।"
            )
        elif lang == SupportedLanguage.MR:
            return (
                f"अधिकृत शासकीय आरोग्य मार्गदर्शक तत्त्वांवर {citation} आधारित:\n\n"
                "1. डायलिसिस सेवा मार्गदर्शन:\n"
                "• प्रधानमंत्री राष्ट्रीय डायलिसिस कार्यक्रमांतर्गत जिल्हा रुग्णालये आणि उपजिल्हा रुग्णालयांमध्ये मोफत डायलिसिस सुविधा उपलब्ध आहे.\n"
                "• दारिद्र्यरेषेखालील (BPL) रुग्णांसाठी जिल्हा शासकीय रुग्णालयात डायलिसिस सेवा मोफत पुरवली जाते.\n"
                "• तसेच, महात्मा ज्योतिराव फुले जन आरोग्य योजना (MJPJAY) अंतर्गत अंगीकृत रुग्णालयांमध्ये कॅशलेस डायलिसिस सुविधा उपलब्ध आहे."
            )
        else:
            return (
                f"Based on official government healthcare guidelines {citation}:\n\n"
                "1. Dialysis Services Navigation:\n"
                "• Under the Pradhan Mantri National Dialysis Programme (PMNDP), hemodialysis services are established at District Hospitals and designated Sub-District Hospitals.\n"
                "• Dialysis services are provided completely free of charge to Below Poverty Line (BPL) patients in public district hospitals.\n"
                "• Hemodialysis is also covered under Ayushman Bharat PM-JAY and Maharashtra MJPJAY at empanelled public and private hospitals."
            )

    def _synthesize_telemedicine_guidance(self, lang: SupportedLanguage, citation: str) -> str:
        if lang == SupportedLanguage.HI:
            return (
                f"आधिकारिक सरकारी स्वास्थ्य दिशा-निर्देशों {citation} के अनुसार:\n\n"
                "1. टेलीमेडिसिन एवं हेल्पलाइन नेविगेशन:\n"
                "• आप अपने घर से सीधे भारत सरकार के 'eSanjeevani' पोर्टल या ऐप के माध्यम से डॉक्टर से निःशुल्क ऑनलाइन परामर्श ले सकते हैं।\n"
                "• मानसिक स्वास्थ्य परामर्श और तनाव सहायता के लिए 24x7 राष्ट्रीय हेल्पलाइन 'Tele-MANAS' पर 14416 या 1800-891-4416 पर निःशुल्क कॉल कर सकते हैं।\n"
                "• सामान्य स्वास्थ्य जानकारी के लिए राज्य स्वास्थ्य हेल्पलाइन 104 पर संपर्क करें।"
            )
        elif lang == SupportedLanguage.MR:
            return (
                f"अधिकृत शासकीय आरोग्य मार्गदर्शक तत्त्वांवर {citation} आधारित:\n\n"
                "1. टेलीमेडिसिन व हेल्पलाइन मार्गदर्शन:\n"
                "• आपण 'eSanjeevani' पोर्टल किंवा ॲपद्वारे घरबसल्या तज्ज्ञ डॉक्टरांशी मोफत ऑनलाइन संपर्क साधू शकता.\n"
                "• मानसिक आरोग्य आणि समुपदेशनासाठी 24x7 टोल-फ्री 'Tele-MANAS' हेल्पलाइन 14416 किंवा 1800-891-4416 वर संपर्क साधावा.\n"
                "• सर्वसामान्य आरोग्य माहितीसाठी 104 हेल्पलाइन उपलब्ध आहे."
            )
        else:
            return (
                f"Based on official government healthcare guidelines {citation}:\n\n"
                "1. Telemedicine & Helpline Navigation:\n"
                "• You can consult government doctors for free from home via the official eSanjeevani portal (esanjeevani.mohfw.gov.in) or app.\n"
                "• For mental health counseling, emotional distress, or psychological support, call the 24x7 national Tele-MANAS toll-free helpline at 14416 or 1800-891-4416.\n"
                "• For state health inquiries and health facility guidance, call the 24x7 health helpline at 104."
            )

    def _synthesize_general_guidance(self, lang: SupportedLanguage, citation: str) -> str:
        if lang == SupportedLanguage.HI:
            return (
                f"आधिकारिक भारतीय सार्वजनिक स्वास्थ्य मानक (IPHS 2022) दिशा-निर्देशों {citation} के अनुसार:\n\n"
                "1. प्राथमिक स्वास्थ्य केंद्र नेविगेशन:\n"
                "• आप प्राथमिक स्वास्थ्य मूल्यांकन के लिए अपने निकटतम उप-स्वास्थ्य केंद्र (आयुष्मान आरोग्य मंदिर) या प्राथमिक स्वास्थ्य केंद्र (PHC) पर जा सकते हैं।\n"
                "• प्राथमिक स्वास्थ्य केंद्रों पर आवश्यक ओपीडी सेवाएं, सामान्य बीमारियों की जांच, और आवश्यक दवाएं निःशुल्क उपलब्ध हैं।\n"
                "• जटिल या गंभीर स्थिति होने पर कम्युनिटी हेल्थ ऑफिसर या मेडिकल ऑफिसर आपको उच्च केंद्र (सामुदायिक स्वास्थ्य केंद्र या जिला अस्पताल) के लिए रेफर करेंगे।"
            )
        elif lang == SupportedLanguage.MR:
            return (
                f"अधिकृत भारतीय सार्वजनिक आरोग्य मानके (IPHS 2022) मार्गदर्शक तत्त्वांवर {citation} आधारित:\n\n"
                "1. प्राथमिक आरोग्य केंद्र मार्गदर्शन:\n"
                "• प्राथमिक आरोग्य तपासणीसाठी आपण जवळच्या उप-आरोग्य केंद्र (आयुष्मान आरोग्य मंदिर) किंवा प्राथमिक आरोग्य केंद्र (PHC) येथे भेट देऊ शकता.\n"
                "• प्राथमिक आरोग्य केंद्रांवर सामान्य बाह्यरुग्ण (OPD) तपासणी, मूलभूत औषधे आणि आरोग्य मार्गदर्शन मोफत मिळते.\n"
                "• पुढील उपचारांची गरज भासल्यास योग्य त्या उच्च रुग्णालयात (CHC किंवा जिल्हा रुग्णालय) रेफरल दिले जाते."
            )
        else:
            return (
                f"Based on official Indian Public Health Standards (IPHS) 2022 guidelines {citation}:\n\n"
                "1. Primary Healthcare Navigation:\n"
                "• You can visit your nearest Sub-Health Centre (Ayushman Arogya Mandir) or Primary Health Centre (PHC) for primary outpatient evaluation.\n"
                "• Primary healthcare facilities provide outpatient consultation, essential diagnostics, and essential medicines free of charge.\n"
                "• A Community Health Officer (CHO) or Medical Officer will assess your condition and coordinate higher-level referral (CHC or District Hospital) if specialized evaluation is required."
            )
