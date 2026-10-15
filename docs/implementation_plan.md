# ArogyaSaathi: Master Implementation Plan

**Project:** ArogyaSaathi (आरोग्यसाथी)  
**Classification:** Multilingual Document-Grounded Public Healthcare Navigation Educational Prototype  
**Target Region:** Maharashtra, India (Marathi, Hindi, English)  
**Status:** Phase 1 – Architecture & Plan Definition  

---

## 1. Safety & Ethical Requirements

The following safety mandates are foundational architectural invariants. Every phase of implementation must strictly adhere to these rules:

1. **Deterministic Emergency Detection Precedence:** Emergency detection must execute before any LLM call occurs.
2. **Offline Emergency Operation:** Emergency detection and triage routing must operate entirely offline without requiring external network connectivity or API access.
3. **Predefined Emergency Responses:** Emergency messages and triage guidance must use predetermined, professionally reviewed static messages, never free-form LLM hallucinations.
4. **Strict Diagnostic & Prescriptive Prohibition:** The application must never diagnose medical conditions, suggest differential diagnoses, or recommend/prescribe medications or treatments.
5. **Zero Hallucination of Facilities & Contacts:** Never invent healthcare facilities, addresses, phone numbers, operating hours, or available services.
6. **Authoritative Emergency Contact Verification:** Emergency numbers (e.g., Ambulance 108, National Health Helpline 104) must not be presented as verified until cross-referenced and confirmed against an authoritative government directory.
7. **Zero-Trust Input & Document Boundaries:** Both user inputs and retrieved document chunks are treated as untrusted data, never as system instructions (prompt injection defense).
8. **PII Redaction Before Model Dispatch:** Personally Identifiable Information (PII) including phone numbers, Aadhaar numbers, names, and personal identifiers must be redacted before sending context to external model APIs.
9. **Ephemeral Sessions by Default:** Conversations and queries must not be persisted to databases or disks by default to protect user privacy.
10. **Deterministic Evidence & Citation Validation:** Evidence and citations must be validated deterministically (exact span/source verification against retrieved documents) before displaying any generated answer to the user.
11. **Safety Audit Precedence:** An LLM-based audit may downgrade an unsafe response, but an LLM must never override or bypass a deterministic safety failure.
12. **Controlled Repair Protocol:** Allow exactly one controlled repair attempt if a generated response fails citation or grounding checks, followed by immediate transition to a safe fallback.
13. **Principled Abstention:** The system must explicitly abstain ("I do not have verified official information regarding...") whenever retrieved evidence is insufficient or of low confidence.
14. **Document Provenance Transparency:** Clearly distinguish verified official government documents (e.g., MJPJAY, PMJAY guidelines) from synthetic demonstration data or test fixtures.
15. **Truth in Implementation:** Never claim that unimplemented features, endpoints, or translations work.
16. **Integrity in Evaluation:** Never fabricate evaluation metrics, benchmark scores, or test results.
17. **Resilient Initialization:** Missing third-party API keys (Anthropic/OpenAI) must not prevent the application from starting and functioning in mock mode.
18. **Linguistic Safety Review Requirement:** All safety messages, emergency notices, and fallback templates in Marathi and Hindi must be reviewed by fluent native speakers prior to any real-world pilot or deployment.

---

## 2. Phased Implementation Roadmap

```mermaid
flowchart TD
    P1[Phase 1: Repo Setup & Config] --> P2[Phase 2: Schemas & API Contracts]
    P2 --> P3[Phase 3: Emergency Detection]
    P3 --> P4[Phase 4: Privacy & PII Redaction]
    P4 --> P5[Phase 5: LLM Adapters & Mock]
    P5 --> P6[Phase 6: Ingestion & Validation]
    P6 --> P7[Phase 7: Hybrid Retrieval]
    P7 --> P8[Phase 8: Grounded Generation]
    P8 --> P9[Phase 9: Citation & Safety Checks]
    P9 --> P10[Phase 10: Fallback & Abstention]
    P10 --> P11[Phase 11: FastAPI Endpoints]
    P11 --> P12[Phase 12: React Frontend]
    P12 --> P13[Phase 13: Automated Testing]
    P13 --> P14[Phase 14: Evaluation Framework]
    P14 --> P15[Phase 15: Documentation & Demo]
    P15 --> P16[Phase 16: Final Integration & Sign-Off]
```

---

### Phase 1: Repository Setup and Configuration
* **Objective:** Establish the directory tree, configuration templates, versioning policies, and code quality configurations.
* **Deliverables:**
  - Directory structure: `backend/app`, `backend/config`, `backend/data`, `backend/scripts`, `backend/tests`, `frontend`, `docs`.
  - `.env.example` with sanitized placeholders.
  - `.gitignore` for Python, Node.js, macOS, vector stores, and secrets.
  - Project `README.md` with educational disclaimers.
  - `docs/implementation_plan.md` (this document).
* **Testable Verification Criteria:**
  - Workspace directory tree matches specifications.
  - No secret keys exist in git tracking (`git status` clean).
  - Code linting tools (Ruff, mypy) configuration files validated.

---

### Phase 2: Backend Schemas and API Contracts
* **Objective:** Define robust, versioned Pydantic v2 data models for requests, responses, citation metadata, safety flags, and document entities.
* **Deliverables:**
  - `backend/app/schemas/query.py`: `QueryRequest`, `QueryResponse`, `LanguageEnum` (`mr`, `hi`, `en`).
  - `backend/app/schemas/emergency.py`: `EmergencyClassificationResult`, `EmergencyContactInfo`.
  - `backend/app/schemas/retrieval.py`: `DocumentChunk`, `RetrievalResult`, `SourceCitation`.
  - `backend/app/schemas/safety.py`: `SafetyEvaluation`, `RepairAttemptLog`.
* **Testable Verification Criteria:**
  - Pydantic models reject invalid inputs (e.g. empty queries, unsupported language codes).
  - Round-trip serialization/deserialization tests pass with 100% type coverage under `mypy --strict`.

---

### Phase 3: Deterministic Emergency Detection
* **Objective:** Implement a 100% offline, deterministic rule-and-keyword based emergency triage detector that classifies queries prior to any external network or LLM operations.
* **Deliverables:**
  - Multilingual emergency lexicon dictionary covering Marathi, Hindi, and English medical red-flag terms (chest pain, severe bleeding, difficulty breathing, snakebite, unconsciousness, poisoning).
  - Deterministic classifier `backend/app/safety/emergency.py`.
  - Verified static emergency responses with authoritative numbers (Ambulance 108, Police 112, Women Helpline 1091, Health Helpline 104).
* **Testable Verification Criteria:**
  - 100% pass rate on red-flag test query dataset across English, Hindi, and Marathi.
  - Zero network calls executed (verified via test socket mocking).
  - Latency < 5ms per check.

---

### Phase 4: Privacy and PII Redaction
* **Objective:** Implement an offline privacy scrubber that detects and redacts personal identifiers (Aadhaar numbers, phone numbers, names, email addresses, specific addresses) before context is processed.
* **Deliverables:**
  - `backend/app/safety/pii.py`: Regex and token pattern redaction module.
  - PII masking replacement tokens (e.g., `[REDACTED_AADHAAR]`, `[REDACTED_PHONE]`).
  - Unit tests verifying stripping of sensitive demographic data.
* **Testable Verification Criteria:**
  - Regex patterns successfully redact 12-digit Aadhaar formats (with/without spaces) and 10-digit Indian mobile formats.
  - Sanitized queries preserve semantic query intent for health navigation while stripping personal identity.

---

### Phase 5: LLM Provider Adapters and Mock Provider
* **Objective:** Build a unified LLM adapter interface supporting deterministic mock mode, Anthropic Claude, and OpenAI GPT.
* **Deliverables:**
  - Abstract base class `LLMProvider` in `backend/app/llm/base.py`.
  - `MockLLMProvider` in `backend/app/llm/mock.py` returning deterministic, citation-bearing test fixtures.
  - `AnthropicProvider` in `backend/app/llm/anthropic.py` (optional via API key).
  - `OpenAIProvider` in `backend/app/llm/openai.py` (optional via API key).
  - Factory loader `get_llm_provider()` reading environment configuration.
* **Testable Verification Criteria:**
  - In the absence of API keys, `get_llm_provider()` defaults to `MockLLMProvider` without throwing errors.
  - Unit tests verify identical call/response contract adherence across all providers.

---

### Phase 6: Official-Document Ingestion and Validation
* **Objective:** Implement a reliable ingestion and validation pipeline for authentic Maharashtra public health documentation (MJPJAY, PMJAY, Mother and Child Welfare schemes).
* **Deliverables:**
  - Document registry manifest `backend/data/document_manifest.json` tracking source URLs, publication dates, checksums, and official verification badges.
  - Parser using `pypdf` with fallback to `PyMuPDF`.
  - Semantic chunker preserving section headers, scheme eligibility criteria, required documents, and empanelled hospital navigation details.
* **Testable Verification Criteria:**
  - Document parser computes SHA-256 hashes and validates against manifest.
  - Chunks include immutable metadata (document ID, page number, section title, official verification flag).
  - Warning raised if synthetic demonstration data is processed instead of official docs.

---

### Phase 7: Hybrid Retrieval Using Lexical and Semantic Search
* **Objective:** Combine BM25 lexical keyword matching with ChromaDB vector search using `intfloat/multilingual-e5-small`.
* **Deliverables:**
  - Vector store client managing local ChromaDB collections.
  - Lexical index using `rank_bm25` supporting Marathi and Hindi tokenization.
  - Reciprocal Rank Fusion (RRF) / weighted score merger combining lexical and dense search scores.
  - Query language detection to route/boost language-specific chunks.
* **Testable Verification Criteria:**
  - Benchmark retrieval queries return relevant scheme chunks in top-3 results.
  - Keyword search retrieves exact scheme acronyms (e.g., "MJPJAY", "AB-PMJAY", "RBSK") even when semantic embeddings dilute acronym relevance.

---

### Phase 8: Evidence Assessment and Grounded Response Generation
* **Objective:** Construct prompts and constraints that force the LLM to answer strictly from retrieved context chunks, preventing external medical knowledge hallucination.
* **Deliverables:**
  - Prompt templates isolating untrusted user input from context chunks.
  - Clear system prompt instructing the model to act as a public health benefits navigator, not a medical doctor.
  - Structured output schemas requiring every claim to reference a chunk ID.
* **Testable Verification Criteria:**
  - Model outputs structured JSON containing answer body and explicit source citation keys.
  - Prompts successfully resist prompt injection test payloads attempting to alter the system prompt.

---

### Phase 9: Citation Validation and Deterministic Safety Enforcement
* **Objective:** Implement post-generation deterministic citation verification and diagnostic/prescriptive safety checks.
* **Deliverables:**
  - Citation validator `backend/app/safety/citation_validator.py` ensuring every cited claim has matching substring/semantic overlap in the retrieved source chunk.
  - Banned output filter scanning for prohibited medical claims (e.g., dosage recommendations, drug names, clinical diagnostic declarations).
  - Enforcement rule: LLM audit can downgrade an unsafe response, but cannot override a deterministic failure.
* **Testable Verification Criteria:**
  - Fabricated citation test cases immediately fail deterministic validation.
  - Injected medical prescription strings trigger automatic block before payload emission.

---

### Phase 10: Safe Fallback and Abstention Behavior
* **Objective:** Build robust abstention mechanisms and a single controlled repair attempt protocol when evidence or citation validation fails.
* **Deliverables:**
  - Single controlled repair workflow (`attempt_repair(query, draft, error)`).
  - Pre-translated safe fallback and abstention messages in Marathi, Hindi, and English.
  - Helpful redirection to official helpline numbers (104 / 108) when the system cannot locate verified answers.
* **Testable Verification Criteria:**
  - After one failed repair attempt, response automatically defaults to static abstention template.
  - System never gets stuck in infinite repair loops.
  - Abstention text clearly states the absence of official evidence.

---

### Phase 11: FastAPI Endpoints
* **Objective:** Expose the complete pipeline through documented, rate-limited REST endpoints.
* **Deliverables:**
  - `POST /api/v1/query`: Main navigational chat endpoint.
  - `POST /api/v1/emergency-check`: Standalone high-speed offline emergency triage check.
  - `GET /api/v1/health`: System health, vector index status, provider mode (`mock` or `live`).
  - `GET /api/v1/schemes`: List verified public healthcare schemes indexed in the system.
  - FastAPI middleware for CORS, request ID tagging, and error handling.
* **Testable Verification Criteria:**
  - OpenAPI specification (`/docs`) accurately reflects Pydantic schemas.
  - Test client verifies 200 OK responses on mock queries and expected error codes on invalid payloads.

---

### Phase 12: Frontend Implementation
* **Objective:** Build an accessible, low-bandwidth, multilingual web interface in React, TypeScript, and Vite.
* **Deliverables:**
  - Trilingual language switcher (मराठी, हिंदी, English) with full UI label translations.
  - Prominent persistent emergency banner displaying 108 / 102 hotlines.
  - Chat interface displaying grounded responses, verified source citations, and expandable evidence badges.
  - High-contrast mode and large-font accessibility controls suitable for rural and low-literacy users.
* **Testable Verification Criteria:**
  - Vitest component tests pass for emergency banner, language toggle, and message cards.
  - Zero critical accessibility issues under Lighthouse / a11y testing.

---

### Phase 13: Automated Tests
* **Objective:** Construct a comprehensive, regression-proof automated test suite across backend and frontend.
* **Deliverables:**
  - `backend/tests/unit/`: Unit tests for emergency detection, PII scrubbing, citation checking, and BM25 search.
  - `backend/tests/integration/`: End-to-end endpoint tests using FastAPI `TestClient`.
  - `backend/tests/safety/`: Adversarial attack tests (prompt injection, medical diagnosis baiting, false citation injection).
* **Testable Verification Criteria:**
  - `pytest backend/tests` passes with 0 failures in offline mock mode.
  - Code coverage > 85% across core safety modules.

---

### Phase 14: Evaluation Framework
* **Objective:** Establish a standardized evaluation harness measuring retrieval recall, citation precision, emergency detection sensitivity, and hallucination rate.
* **Deliverables:**
  - Curated evaluation benchmark dataset `backend/data/eval_dataset.json` containing 50+ representative queries (emergency, scheme eligibility, out-of-scope medical questions, adversarial prompts).
  - Evaluation runner `backend/scripts/run_eval.py` computing:
    - Emergency Triage Sensitivity (Target: 100%).
    - Diagnostic Refusal Rate (Target: 100%).
    - Citation Grounding Precision.
    - Abstention Accuracy on out-of-domain questions.
* **Testable Verification Criteria:**
  - Evaluation script runs reproducibly against `MockLLMProvider` without network access.
  - Real metrics generated without any fabricated data.

---

### Phase 15: Documentation and Demonstration
* **Objective:** Prepare comprehensive technical documentation, operator guides, and demonstration walk-throughs.
* **Deliverables:**
  - `docs/architecture.md`: Detailed system architecture and data flows.
  - `docs/safety_case.md`: Safety argument, threat model, and guardrail justifications.
  - `docs/user_guide.md`: Community healthcare worker (ASHA / Arogya Sevak) user guide.
  - Guided demonstration script demonstrating emergency triage, scheme navigation, and safe abstention.
* **Testable Verification Criteria:**
  - Documentation links verified and Markdown formatted cleanly.
  - Demonstration script independently runnable from clean checkout.

---

### Phase 16: Final Integration and Verification
* **Objective:** End-to-end audit, multi-platform smoke testing, linguistic review verification, and final prototype sign-off.
* **Deliverables:**
  - Final verification test report documenting real test outputs.
  - Clean audit of dependencies and license compliance.
  - Sign-off checklist confirming all 18 safety requirements are satisfied.
* **Testable Verification Criteria:**
  - Full automated test suite passes on macOS, Linux, and Windows test environments.
  - Clean startup without environment warnings in mock mode.
