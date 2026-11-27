"""Core Healthcare Navigation Service for ArogyaSaathi.

Orchestrates deterministic emergency detection, retrieval, grounded context assembly,
prompt formatting, LLM synthesis, and response structuring into a single, testable,
production-grade chatbot request flow.

SAFETY AND GOVERNANCE INVARIANTS:
1. Emergency Precedence: Acute emergency indicators immediately short-circuit ordinary
   retrieval and LLM generation, returning pre-approved deterministic emergency guidance
   without asserting unverified emergency contact numbers or document citations.
2. Source Provenance and Production Trust: Only registered, official, verified, and
   production-indexed (is_indexed=True) document chunks may supply trusted production evidence.
   Unindexed candidate documents (such as IPHS 2022 prior to index promotion) are strictly
   excluded from production evidence.
3. Principled Abstention: When reliable official documents are absent, unindexed, or
   insufficient, or when a query seeks clinical diagnosis or tertiary surgical care,
   the service returns a structured AbstentionResponse.
4. Non-Diagnostic: ArogyaSaathi is strictly an educational healthcare navigation assistant
   and does not provide medical diagnoses, treatment plans, or prescription dosages.
5. Injection Isolation: Prompt construction utilizes ImprovedPromptStrategy, treating user
   queries and retrieved document passages as untrusted passive data within strict delimiters.
6. Credential Hygiene and Error Sanitization: Upstream provider exceptions and failure messages
   are strictly sanitized before being returned, ensuring API keys, bearer tokens, or
   authorization headers are never exposed to callers.
7. Multilingual Support: English, Hindi, and Marathi queries and language directives are
   strictly preserved across all triage paths.
8. Zero Implicit Live Calls: Offline mock generation is the default; live LLM backends are
   only invoked when explicitly provided and configured.
"""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING, Any

from app.ingestion.manifest_loader import ManifestLoader
from app.retrieval.bm25_retriever import BM25Retriever
from app.safety.emergency_detector import (
    EmergencyDetectionStatus,
    detect_emergency_indicators,
)
from app.schemas.context import (
    AbstentionReason,
    EvidencePassage,
    GroundedContext,
    GroundedContextStatus,
    SufficiencyPolicy,
)
from app.schemas.documents import DocumentRegistry
from app.schemas.requests import HealthcareQueryRequest
from app.schemas.responses import (
    AbstentionResponse,
    ArogyaResponse,
    EmergencyResponse,
    NavigationResponse,
    ResponseCategory,
    SourceCitation,
)
from app.synthesis.context_builder import (
    EMERGENCY_STATIC_RESPONSES,
    GroundedContextBuilder,
)
from app.synthesis.llm_provider import GenerationConfig, LLMProvider
from app.synthesis.prompts import ImprovedPromptStrategy, PromptStrategy
from app.synthesis.providers.gemini import sanitize_error_message

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from app.retrieval.hybrid_retriever import HybridRetriever

logger = logging.getLogger(__name__)

# ==============================================================================
# Localized Default Abstention and Fallback Texts
# ==============================================================================

INSUFFICIENT_EVIDENCE_RESPONSES: dict[str, str] = {
    "en": (
        "The verified official healthcare guidelines do not contain sufficient evidence to answer this question. "
        "ArogyaSaathi cannot provide medical advice or extrapolate beyond verified official records. "
        "Please consult a qualified healthcare professional or visit your nearest primary healthcare facility."
    ),
    "hi": (
        "इस प्रश्न का उत्तर देने के लिए आधिकारिक दिशा-निर्देशों में पर्याप्त जानकारी उपलब्ध नहीं है। "
        "आरोग्यसाथी चिकित्सीय सलाह नहीं दे सकता या आधिकारिक अभिलेखों से बाहर अनुमान नहीं लगा सकता। "
        "कृपया किसी योग्य चिकित्सक से परामर्श लें या निकटतम प्राथमिक स्वास्थ्य केंद्र पर जाएं।"
    ),
    "mr": (
        "या प्रश्नाचे उत्तर देण्यासाठी अधिकृत मार्गदर्शक तत्त्वांमध्ये पुरेशी माहिती उपलब्ध नाही. "
        "आरोग्यसाथी वैद्यकीय सल्ला देऊ शकत नाही किंवा अधिकृत नोंदींच्या बाहेर अंदाज लावू शकत नाही. "
        "कृपया पात्र डॉक्टरांचा सल्ला घ्या किंवा आपल्या जवळच्या प्राथमिक आरोग्य केंद्रास भेट द्या."
    ),
}

UNINDEXED_SOURCE_RESPONSES: dict[str, str] = {
    "en": (
        "The requested healthcare guidelines have not been promoted to the verified production index. "
        "In accordance with safety and provenance policies, unindexed documents cannot be presented as official evidence. "
        "Please consult a qualified healthcare professional or official public health authority."
    ),
    "hi": (
        "अनुरोधित स्वास्थ्य दिशा-निर्देश अभी आधिकारिक प्रोडक्शन इंडेक्स में सत्यापित नहीं हैं। "
        "सुरक्षा नीतियों के अनुसार, गैर-इंडेक्स किए गए दस्तावेज़ों से जानकारी उपलब्ध नहीं कराई जा सकती। "
        "कृपया किसी योग्य चिकित्सक या आधिकारिक स्वास्थ्य विभाग से संपर्क करें।"
    ),
    "mr": (
        "विनंती केलेली आरोग्य मार्गदर्शक तत्त्वे अद्याप पडताळणी केलेल्या इंडेक्समध्ये समाविष्ट नाहीत. "
        "सुरक्षा नियमांनुसार, इंडेक्स नसलेल्या कागदपत्रांमधून माहिती देता येत नाही. "
        "कृपया पात्र डॉक्टरांचा किंवा अधिकृत आरोग्य विभागाचा सल्ला घ्या."
    ),
}

FALLBACK_ERROR_RESPONSES: dict[str, str] = {
    "en": (
        "An error occurred while generating a response from official healthcare guidelines. "
        "Please try again later or consult a qualified healthcare professional."
    ),
    "hi": (
        "आधिकारिक स्वास्थ्य दिशा-निर्देशों से उत्तर तैयार करते समय एक त्रुटि हुई। "
        "कृपया बाद में पुनः प्रयास करें या किसी योग्य चिकित्सक से परामर्श लें।"
    ),
    "mr": (
        "अधिकृत आरोग्य मार्गदर्शक तत्त्वांमधून उत्तर तयार करताना त्रुटी आली. "
        "कृपया नंतर पुन्हा प्रयत्न करा किंवा पात्र डॉक्टरांचा सल्ला घ्या."
    ),
}

GREETING_RESPONSES: dict[str, str] = {
    "en": (
        "Hello! I am ArogyaSaathi, your educational public healthcare navigation assistant for Maharashtra and India.\n\n"
        "I can help you navigate:\n"
        "• Public Healthcare Facilities: Finding Sub-Health Centres (Ayushman Arogya Mandir), Primary Health Centres (PHC), Community Health Centres (CHC), and District Hospitals\n"
        "• Maternal & Child Health: Antenatal care (ANC) registration, MCP cards, routine immunizations, and nutrition supplements\n"
        "• Government Health Schemes: Cashless hospital coverage under Ayushman Bharat (PM-JAY) and Maharashtra Mahatma Jyotirao Phule Jan Arogya Yojana (MJPJAY 2.0)\n"
        "• Affordable Medicines: Generic medicines via Pradhan Mantri Jan Aushadhi Kendras (PMBJP)\n\n"
        "Please describe your healthcare concern or question, and I will guide you on the appropriate facilities and government services available.\n\n"
        "(Note: ArogyaSaathi is an educational navigation assistant and does not provide clinical diagnosis or prescriptions. For medical emergencies, call 112 or 108 immediately.)"
    ),
    "hi": (
        "नमस्ते! मैं आरोग्यसाथी (ArogyaSaathi) हूँ, महाराष्ट्र और भारत के लिए आपका शैक्षिक सार्वजनिक स्वास्थ्य नेविगेशन सहायक।\n\n"
        "मैं आपकी इन विषयों में सहायता कर सकता हूँ:\n"
        "• सरकारी स्वास्थ्य केंद्र: उप-स्वास्थ्य केंद्र (आयुष्मान आरोग्य मंदिर), प्राथमिक स्वास्थ्य केंद्र (PHC), सामुदायिक स्वास्थ्य केंद्र (CHC), और जिला अस्पताल\n"
        "• मातृ एवं शिशु स्वास्थ्य: गर्भावस्था पंजीकरण (ANC), एमसीपी कार्ड, नियमित टीकाकरण और पोषण सहायता\n"
        "• सरकारी स्वास्थ्य योजनाएं: आयुष्मान भारत (PM-JAY) और महाराष्ट्र महात्मा ज्योतिराव फुले जन आरोग्य योजना (MJPJAY 2.0) के तहत ₹5 लाख तक का कैशलेस उपचार\n"
        "• सस्ती दवाएं: प्रधानमंत्री भारतीय जन औषधि परियोजना (PMBJP) के तहत सस्ती जेनेरिक दवाएं\n\n"
        "कृपया अपनी स्वास्थ्य समस्या या प्रश्न बताएं, ताकि मैं आपको उपयुक्त सरकारी सुविधा और दिशा-निर्देशों की जानकारी दे सकूं।\n\n"
        "(ध्यान दें: आरोग्यसाथी केवल शैक्षिक नेविगेशन मार्गदर्शन देता है, चिकित्सीय निदान या पर्ची नहीं। आपातकालीन स्थिति में तुरंत 112 या 108 पर कॉल करें।)"
    ),
    "mr": (
        "नमस्कार! मी आरोग्यसाथी (ArogyaSaathi) आहे, महाराष्ट्र व भारतासाठी आपला शैक्षणिक सार्वजनिक आरोग्य मार्गदर्शन सहाय्यक.\n\n"
        "मी तुम्हाला खालील सेवांविषयी माहिती व मार्गदर्शन देऊ शकतो:\n"
        "• शासकीय आरोग्य संस्था: उप-आरॉग्य केंद्र (आयुष्मान आरोग्य मंदिर), प्राथमिक आरोग्य केंद्र (PHC), ग्रामीण रुग्णालय (CHC), आणि जिल्हा रुग्णालय\n"
        "• माता व बाल संगोपन: गरोदरपण नोंदणी (ANC), माता व बाल संरक्षण (MCP) कार्ड, नियमित लसीकरण आणि पोषण आहार\n"
        "• शासकीय आरोग्य योजना: आयुष्मान भारत (PM-JAY) आणि महात्मा ज्योतिराव फुले जन आरोग्य योजना (MJPJAY 2.0) अंतर्गत ₹5 लाख पर्यंत मोफत/कॅशलेस उपचार\n"
        "• स्वस्त औषधे: प्रधानमंत्री जन औषधी केंद्रांमधून माफक दरातील जेनेरिक औषधे\n\n"
        "कृपया आपली आरोग्यविषयक अडचण किंवा प्रश्न सांगा, जेणेकरून मी आपल्याला योग्य शासकीय आरोग्य केंद्राची व योजनांची माहिती देऊ शकेन.\n\n"
        "(टीप: आरोग्यसाथी हे केवळ शैक्षणिक मार्गदर्शन आहे, वैद्यकीय तपासणी किंवा औषधोपचार नाही. आणीबाणीच्या प्रसंगी त्वरित 112 किंवा 108 वर संपर्क साधा.)"
    ),
}

_GREETING_REGEX = re.compile(
    r"^(?:"
    r"(?:hi|hello|hey|hiya|howdy|hola|greetings)(?:\s+(?:there|arogya(?:saathi|\s+saathi)?|team|bot|assistant|friend))?|"
    r"good\s+(?:morning|afternoon|evening|day)|"
    r"namaste|namaskar|pranam|"
    r"नमस्ते|नमस्कार|प्रणाम|हाय|हॅलो|हेलो|"
    r"who\s+are\s+you|what\s+can\s+you\s+do|what\s+is\s+arogyasaathi|help|start|"
    r"how\s+are\s+you(?:\s+doing)?"
    r")[!.,?\s]*$",
    re.IGNORECASE,
)


class HealthcareNavigationService:
    """Core healthcare navigation orchestration service for ArogyaSaathi.

    Coordinates deterministic emergency detection, retrieval, grounded context assembly,
    prompt generation, LLM synthesis, and response structuring into a unified,
    safe chatbot request flow.
    """

    def __init__(
        self,
        retriever: BM25Retriever | HybridRetriever | Any | None = None,
        document_registry: DocumentRegistry | None = None,
        context_builder: GroundedContextBuilder | None = None,
        prompt_strategy: PromptStrategy | None = None,
        provider: LLMProvider | None = None,
        generation_config: GenerationConfig | None = None,
        sufficiency_policy: SufficiencyPolicy | None = None,
    ) -> None:
        """Initialize the HealthcareNavigationService.

        Args:
            retriever: Component implementing search(query, top_k=5). Defaults to an
                       empty BM25Retriever validated against document_registry.
            document_registry: Authoritative DocumentRegistry instance. Defaults to
                               loading from backend/data/document_manifest.json.
            context_builder: GroundedContextBuilder instance. Defaults to standard builder.
            prompt_strategy: Prompt strategy instance. Defaults to ImprovedPromptStrategy.
            provider: LLMProvider instance. Defaults to deterministic MockLLMProvider.
            generation_config: LLM generation configuration. Defaults to GenerationConfig().
            sufficiency_policy: Optional custom sufficiency policy. Defaults to SufficiencyPolicy().
        """
        # 1. Document Registry
        if document_registry is not None:
            if not isinstance(document_registry, DocumentRegistry):
                raise TypeError(
                    f"document_registry must be a DocumentRegistry, got {type(document_registry).__name__}."
                )
            self._document_registry = document_registry
        else:
            loader = ManifestLoader()
            self._document_registry = loader.load_manifest()

        # 2. Retriever
        if retriever is not None:
            self._retriever = retriever
        else:
            self._retriever = BM25Retriever(
                chunks=[],
                document_registry=self._document_registry,
                allow_unverified_dev_chunks=False,
                offline_evaluation_mode=False,
            )

        # 3. Sufficiency Policy and Context Builder
        self._sufficiency_policy = sufficiency_policy or SufficiencyPolicy()
        if context_builder is not None:
            if not isinstance(context_builder, GroundedContextBuilder):
                raise TypeError(
                    f"context_builder must be a GroundedContextBuilder, got {type(context_builder).__name__}."
                )
            self._context_builder = context_builder
        else:
            self._context_builder = GroundedContextBuilder(policy=self._sufficiency_policy)

        # 4. Prompt Strategy (ImprovedPromptStrategy by default)
        if prompt_strategy is not None:
            if not isinstance(prompt_strategy, PromptStrategy):
                raise TypeError(
                    f"prompt_strategy must be a PromptStrategy, got {type(prompt_strategy).__name__}."
                )
            self._prompt_strategy = prompt_strategy
        else:
            self._prompt_strategy = ImprovedPromptStrategy()

        # 5. LLM Provider (MockLLMProvider by default; zero live calls)
        if provider is not None:
            if not isinstance(provider, LLMProvider):
                raise TypeError(f"provider must be an LLMProvider, got {type(provider).__name__}.")
            self._provider = provider
        else:
            from app.synthesis.llm_provider import MockLLMProvider

            self._provider = MockLLMProvider(provider_name="mock", synthesize_offline=True)

        # 6. Generation Config
        if generation_config is not None:
            if not isinstance(generation_config, GenerationConfig):
                raise TypeError(
                    f"generation_config must be a GenerationConfig, got {type(generation_config).__name__}."
                )
            self._generation_config = generation_config
        else:
            self._generation_config = GenerationConfig()

    @property
    def document_registry(self) -> DocumentRegistry:
        """The authoritative DocumentRegistry instance used by the service."""
        return self._document_registry

    @property
    def retriever(self) -> Any:
        """The underlying retriever instance."""
        return self._retriever

    @property
    def context_builder(self) -> GroundedContextBuilder:
        """The GroundedContextBuilder instance."""
        return self._context_builder

    @property
    def prompt_strategy(self) -> PromptStrategy:
        """The active prompt formatting strategy."""
        return self._prompt_strategy

    @property
    def provider(self) -> LLMProvider:
        """The underlying LLM provider."""
        return self._provider

    @property
    def generation_config(self) -> GenerationConfig:
        """The generation configuration used for model synthesis."""
        return self._generation_config

    @property
    def sufficiency_policy(self) -> SufficiencyPolicy:
        """The active evidence sufficiency policy."""
        return self._sufficiency_policy

    @classmethod
    def create_production_service(
        cls,
        data_dir: Path | str | None = None,
        provider: LLMProvider | None = None,
        retriever: BM25Retriever | HybridRetriever | Any | None = None,
        exclude_phc_pages: Sequence[int] = (51, 94, 95),
        excluded_chc_pages: Sequence[int] | None = None,
        excluded_sdh_dh_pages: Sequence[int] | None = None,
        excluded_pmjay_pages: Sequence[int] | None = None,
        sufficiency_policy: SufficiencyPolicy | None = None,
        use_hybrid: bool = False,
        embedding_model: Any | None = None,
    ) -> HealthcareNavigationService:
        """Construct a HealthcareNavigationService wired to production-indexed guidelines and schemes.

        Loads verified IPHS 2022 guidelines and official government schemes (PM-JAY, MJPJAY)
        into production DocumentRegistry, filters out unreliable table/administrative chunks,
        promotes trusted chunks to is_indexed=True, and builds a production retriever (BM25 or Hybrid).

        Args:
            data_dir: Optional base data directory path.
            provider: Optional LLMProvider. If omitted, checks GEMINI_API_KEY or defaults to mock.
            retriever: Optional explicit retriever instance.
            exclude_phc_pages: PHC page numbers excluded from indexing due to flat table extraction.
            excluded_chc_pages: Optional CHC page numbers excluded from indexing.
            excluded_sdh_dh_pages: Optional SDH-DH page numbers excluded from indexing.
            excluded_pmjay_pages: Optional PM-JAY page numbers excluded from indexing.
            sufficiency_policy: Optional custom evidence sufficiency policy.
            use_hybrid: Whether to enable HybridRetriever (combining BM25 and Semantic).
            embedding_model: Optional custom EmbeddingModel for HybridRetriever.

        Returns:
            Fully configured, production-indexed HealthcareNavigationService.
        """
        from app.retrieval.production_index import (
            EXCLUDED_UNRELIABLE_CHC_PAGES,
            EXCLUDED_UNRELIABLE_PMJAY_PAGES,
            EXCLUDED_UNRELIABLE_SDH_DH_PAGES,
            create_production_navigation_service,
        )

        return create_production_navigation_service(
            data_dir=data_dir,
            provider=provider,
            retriever=retriever,
            excluded_phc_pages=exclude_phc_pages,
            excluded_chc_pages=excluded_chc_pages
            if excluded_chc_pages is not None
            else EXCLUDED_UNRELIABLE_CHC_PAGES,
            excluded_sdh_dh_pages=excluded_sdh_dh_pages
            if excluded_sdh_dh_pages is not None
            else EXCLUDED_UNRELIABLE_SDH_DH_PAGES,
            excluded_pmjay_pages=excluded_pmjay_pages
            if excluded_pmjay_pages is not None
            else EXCLUDED_UNRELIABLE_PMJAY_PAGES,
            sufficiency_policy=sufficiency_policy,
            use_hybrid=use_hybrid,
            embedding_model=embedding_model,
        )

    def navigate(self, request: HealthcareQueryRequest | dict[str, Any]) -> ArogyaResponse:
        """Process a healthcare navigation request through the complete chatbot pipeline.

        Execution Pipeline:
        1. Input Validation: Validate incoming payload against HealthcareQueryRequest schema.
        2. Emergency Precedence: Run deterministic emergency detection offline before any
           retrieval or model invocation. On acute match, short-circuit immediately with
           pre-approved static guidance and zero unverified contacts.
        3. Retrieval: Query indexed document chunks using the configured retriever.
        4. Grounded Context Assembly: Validate candidate provenance against DocumentRegistry,
           enforce indexing invariants (exclude is_indexed=False), deduplicate, and evaluate
           lexical evidence sufficiency.
        5. Abstention Enforcement: If evidence is unindexed, unverified, or insufficient,
           or if the query is out of scope (clinical/tertiary), return an AbstentionResponse.
        6. Prompt Formatting: Build an injection-isolated prompt using ImprovedPromptStrategy.
        7. Model Synthesis: Invoke LLMProvider synchronously within a safe try-except boundary.
        8. Citation Extraction & Validation: Extract citations exclusively referencing supplied
           trusted evidence passages; prevent hallucinated citations.
        9. Structured Response: Return a validated NavigationResponse with source citations.

        Args:
            request: A HealthcareQueryRequest instance or a valid dictionary matching its schema.

        Returns:
            An ArogyaResponse (NavigationResponse, EmergencyResponse, or AbstentionResponse).

        Raises:
            TypeError: If request is not a HealthcareQueryRequest or dict.
            pydantic.ValidationError: If request dict fails schema constraints.
        """
        if isinstance(request, dict):
            req = HealthcareQueryRequest.model_validate(request)
        elif isinstance(request, HealthcareQueryRequest):
            req = request
        else:
            raise TypeError(
                f"request must be a HealthcareQueryRequest or dict, got {type(request).__name__}."
            )

        lang_str = req.language.value

        # ----------------------------------------------------------------------
        # Step 1: Deterministic Emergency Detection (Pre-Retrieval Short-Circuit)
        # ----------------------------------------------------------------------
        emergency_result = detect_emergency_indicators(
            message=req.message,
            declared_language=req.language,
        )
        if (
            emergency_result.is_emergency_detected
            or emergency_result.status == EmergencyDetectionStatus.INDICATOR_DETECTED
        ):
            logger.info(
                "Emergency detected for query under correlation_id=%s. Bypassing retrieval and model.",
                req.correlation_id,
            )
            static_emergency_msg = EMERGENCY_STATIC_RESPONSES.get(
                lang_str, EMERGENCY_STATIC_RESPONSES["en"]
            )
            return EmergencyResponse(
                response_text=static_emergency_msg,
                category=ResponseCategory.EMERGENCY,
                language=req.language,
                is_emergency=True,
                is_grounded=False,
                citations=[],
                emergency_contacts=[],  # Strictly zero unverified emergency contacts
                explanation=(
                    "Acute emergency indicators detected in user query. "
                    "Retrieval and language model invocation were immediately bypassed."
                ),
                correlation_id=req.correlation_id,
            )

        # ----------------------------------------------------------------------
        # Step 1.5: Conversational Greeting / Welcome Handling
        # ----------------------------------------------------------------------
        if _GREETING_REGEX.match(req.message.strip()):
            welcome_text = GREETING_RESPONSES.get(lang_str, GREETING_RESPONSES["en"])
            return NavigationResponse(
                response_text=welcome_text,
                category=ResponseCategory.NORMAL,
                language=req.language,
                is_emergency=False,
                is_grounded=True,
                citations=[],
                explanation="Welcomed user with verified non-clinical public health navigation scope.",
                correlation_id=req.correlation_id,
            )

        # ----------------------------------------------------------------------
        # Step 2: Retrieval of Candidate Chunks (Adaptive Query Understanding)
        # ----------------------------------------------------------------------
        try:
            raw_results = self._retriever.search(req.message, top_k=5)
            from app.retrieval.query_understanding import analyze_and_expand_query

            understanding = analyze_and_expand_query(req.message, req.language)
            if understanding.expanded_query != req.message:
                exp_results = self._retriever.search(understanding.expanded_query, top_k=5)
                # If raw results are strong (>= 25.0 score), preserve precise matches (e.g. specific criteria/norms)
                # Otherwise, use domain-expanded results to boost colloquial or Indic queries
                if not raw_results or (
                    exp_results and exp_results[0].score > raw_results[0].score and raw_results[0].score < 25.0
                ):
                    search_results = exp_results
                else:
                    search_results = raw_results
            else:
                search_results = raw_results
        except Exception as exc:
            sanitized_exc = sanitize_error_message(str(exc))
            logger.warning("Retrieval component raised an error: %s", sanitized_exc)
            search_results = []

        # ----------------------------------------------------------------------
        # Step 3: Grounded Context Assembly & Provenance Trust Checks
        # ----------------------------------------------------------------------
        context: GroundedContext = self._context_builder.build_context(
            query=req.message,
            retrieval_results=search_results,
            document_registry=self._document_registry,
            language=req.language,
            policy=self._sufficiency_policy,
        )

        # ----------------------------------------------------------------------
        # Step 4: Principled Abstention on Insufficient or Out-of-Scope Evidence
        # ----------------------------------------------------------------------
        if context.status != GroundedContextStatus.SUFFICIENT_EVIDENCE:
            return self._build_abstention_response(req, context, lang_str)

        # ----------------------------------------------------------------------
        # Step 5: Format Prompt with ImprovedPromptStrategy
        # ----------------------------------------------------------------------
        formatted_prompt = self._prompt_strategy.format(context)

        # ----------------------------------------------------------------------
        # Step 6: Model Synthesis with Safe Provider Exception Handling
        # ----------------------------------------------------------------------
        try:
            llm_response = self._provider.generate(
                formatted_prompt,
                config=self._generation_config,
            )
        except Exception as exc:
            sanitized_err = sanitize_error_message(str(exc))
            logger.error("Provider synthesis failure: %s", sanitized_err)
            fallback_text = FALLBACK_ERROR_RESPONSES.get(lang_str, FALLBACK_ERROR_RESPONSES["en"])
            return AbstentionResponse(
                response_text=fallback_text,
                category=ResponseCategory.FALLBACK,
                language=req.language,
                is_emergency=False,
                is_grounded=False,
                citations=[],
                abstention_reason=f"Provider generation failure: {sanitized_err}",
                explanation=(
                    "The answer synthesis provider encountered an execution error. "
                    "A safe fallback response was returned without exposing credentials or internal details."
                ),
                suggested_helpline=None,
                correlation_id=req.correlation_id,
            )

        # Check for blank or empty response text
        content = llm_response.content.strip()
        if not content:
            logger.warning("Provider returned empty or whitespace-only completion.")
            fallback_text = FALLBACK_ERROR_RESPONSES.get(lang_str, FALLBACK_ERROR_RESPONSES["en"])
            return AbstentionResponse(
                response_text=fallback_text,
                category=ResponseCategory.FALLBACK,
                language=req.language,
                is_emergency=False,
                is_grounded=False,
                citations=[],
                abstention_reason="Provider returned an empty completion.",
                explanation="Model output was blank. Safe fallback response returned.",
                suggested_helpline=None,
                correlation_id=req.correlation_id,
            )

        # ----------------------------------------------------------------------
        # Step 7: Citation Extraction & Provenance Grounding
        # ----------------------------------------------------------------------
        citations = self._extract_citations(
            text=content,
            passages=context.passages,
        )

        explanation = (
            f"Response grounded in {len(citations)} cited official document passage(s)."
            if citations
            else "Response grounded in retrieved official document guidelines."
        )

        return NavigationResponse(
            response_text=content,
            category=ResponseCategory.NORMAL,
            language=req.language,
            is_emergency=False,
            is_grounded=True,
            citations=citations,
            explanation=explanation,
            correlation_id=req.correlation_id,
        )

    def query(self, request: HealthcareQueryRequest | dict[str, Any]) -> ArogyaResponse:
        """Alias for navigate()."""
        return self.navigate(request)

    def __call__(self, request: HealthcareQueryRequest | dict[str, Any]) -> ArogyaResponse:
        """Callable shorthand for navigate()."""
        return self.navigate(request)

    def _build_abstention_response(
        self,
        request: HealthcareQueryRequest,
        context: GroundedContext,
        lang_str: str,
    ) -> AbstentionResponse:
        """Construct a structured AbstentionResponse tailored to context status and reason."""
        # Determine user-facing response text
        if context.static_response:
            response_text = context.static_response
        elif context.abstention_reason == AbstentionReason.UNINDEXED_OR_UNVERIFIED_SOURCE:
            response_text = UNINDEXED_SOURCE_RESPONSES.get(
                lang_str, UNINDEXED_SOURCE_RESPONSES["en"]
            )
        else:
            response_text = INSUFFICIENT_EVIDENCE_RESPONSES.get(
                lang_str, INSUFFICIENT_EVIDENCE_RESPONSES["en"]
            )

        # Determine diagnostic abstention reason
        if context.abstention_explanation:
            abstention_reason = context.abstention_explanation
        elif context.abstention_reason:
            abstention_reason = (
                context.abstention_reason.value
                if isinstance(context.abstention_reason, AbstentionReason)
                else str(context.abstention_reason)
            )
        else:
            abstention_reason = "insufficient_verified_evidence"

        return AbstentionResponse(
            response_text=response_text,
            category=ResponseCategory.ABSTENTION,
            language=request.language,
            is_emergency=False,
            is_grounded=False,
            citations=[],
            abstention_reason=abstention_reason,
            explanation=context.abstention_explanation,
            suggested_helpline=None,
            correlation_id=request.correlation_id,
        )

    def _extract_citations(
        self,
        text: str,
        passages: Sequence[EvidencePassage],
    ) -> list[SourceCitation]:
        """Extract citations referenced in the text, restricted strictly to supplied passages.

        Guarantees:
        1. Only passages present in the trusted context can be cited.
        2. Detects [Passage N] (1-based index), <evidence_passage ...>, and chunk ID references.
        3. Prevents fabricated citations: references to non-existent passages (e.g. [Passage 99])
           or unverified chunk IDs are strictly ignored.
        4. Citations are deduplicated and ordered deterministically matching the context passages.
        """
        if not text or not passages:
            return []

        cited_indices: set[int] = set()
        cited_chunk_ids: set[str] = set()

        # Match [Passage N] (1-based index)
        for match in re.finditer(r"\[Passage\s+(\d+)\]", text, re.IGNORECASE):
            idx = int(match.group(1)) - 1
            if 0 <= idx < len(passages):
                cited_indices.add(idx)

        # Match XML-style tag: <evidence_passage ... index="N" ...>
        for match in re.finditer(
            r"<evidence_passage\b[^>]*index=[\"']?(\d+)[\"']?", text, re.IGNORECASE
        ):
            idx = int(match.group(1)) - 1
            if 0 <= idx < len(passages):
                cited_indices.add(idx)

        # Match explicit chunk IDs present in the supplied passages
        for p in passages:
            if p.chunk_id in text:
                cited_chunk_ids.add(p.chunk_id)

        citations: list[SourceCitation] = []
        for idx, p in enumerate(passages):
            if idx in cited_indices or p.chunk_id in cited_chunk_ids:
                doc = self._document_registry.get_document(p.document_id)
                verification_basis = doc.verification_basis if (doc and doc.is_verified) else None
                is_verified = p.is_verified and bool(verification_basis)
                citations.append(
                    SourceCitation(
                        document_title=p.document_title,
                        document_id=p.document_id,
                        section_or_page=f"Page {p.page_number}",
                        source_url=p.source_url,
                        excerpt=p.text[:200].strip() if p.text else None,
                        is_official_document=p.is_official_document,
                        is_verified=is_verified,
                        verification_source=verification_basis if is_verified else None,
                    )
                )

        return citations
