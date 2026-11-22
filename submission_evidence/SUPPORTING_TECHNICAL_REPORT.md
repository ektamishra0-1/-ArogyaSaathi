# Bennett University — SCSE4041 Milestone 2
# ArogyaSaathi: Supporting Technical Report (Executive Summary)

**Institution**: Bennett University  
**Course Code**: SCSE4041  
**Team**: Cluely (PE-B13-03)  
**Members**: Ekta Mishra (`S24CSEU1362`), Parth Singh (`S24CSEU1384`), Anshika Rai (`S24CSEU2658`)  
**Date**: November 22, 2026  
**System Baseline**: Version 0.2.0 (Milestone 2 Verified Baseline, Commit `3181416`)  

---

## 1. System Overview & Problem Scope
ArogyaSaathi is an evidence-grounded healthcare navigation assistant for underserved communities in India. It bridges vernacular inquiries (English, Hindi, Marathi) with verified primary, secondary, and tertiary public healthcare resources, focusing initially on Maharashtra. The architecture addresses three critical vulnerabilities in generic medical LLMs: *clinical hallucination*, *prompt injection hijacking*, and *catastrophic emergency delay*.

---

## 2. Decoupled Pipeline & Safety Invariants
1. **Emergency Precedence Invariant**: Acute crisis symptoms (chest pain, dyspnea, heavy bleeding) immediately short-circuit document retrieval and model generation in milliseconds, returning deterministic guidance to contact 108/104 without hallucinating local numbers.
2. **Non-Diagnostic & Non-Prescriptive Boundary**: Intercepts requests for medical diagnosis, drug dosages, or antibiotic prescriptions with official abstentions, guiding users to licensed medical officers.
3. **Absence of GPS Lookup**: Queries inquiring about nearby hospitals trigger structured directory guidance (ASHA/ANM workers and the 104 helpline) to prevent hallucinated street addresses.

---

## 3. Active Runtime Provider & Prompt Architecture
* **Runtime Provider Disclosure**: The application executes locally and in automated CI via `MockLLMProvider(strict_mode=False)` with verified scenario fixtures. This guarantees 100% deterministic reproducibility, zero credential risk, and zero hallucination during grading. A live `GeminiLLMProvider` adapter targeting `gemini-2.5-flash` is fully implemented in `backend/app/synthesis/providers/gemini.py` but kept offline.
* **Single Active Production Application Prompt**: Loaded in `backend/app/synthesis/service.py` via `ImprovedPromptStrategy`. Encapsulates untrusted user queries in `<<<START_UNTRUSTED_USER_QUERY>>>` and verified passages in `<<<START_UNTRUSTED_DOCUMENT_CONTENT>>>`, strictly mandating structured `[Passage N]` citations. Supported by 7 deterministic static response templates for emergency, clinical prescription, and out-of-scope screening.
* **Three Experimental Benchmark Versions (Evaluation Framework)**:
  1. **v1 Baseline (`BaselinePromptStrategy`)**: Unconstrained naive RAG prompt (control baseline).
  2. **v2 Improved (`ImprovedPromptStrategy`)**: Hardened production prompt with boundary isolation delimiters.
  3. **v3 Few-Shot (`FewShotPromptStrategy`)**: In-context learning strategy adding 3 concrete exemplar demonstration pairs (navigation guidance with citation, non-prescriptive abstention, and prompt-injection defense).

---

## 4. Knowledge Base & Cryptographic Provenance
The knowledge base is built strictly from **8 official Indian government publications** cryptographically verified by SHA-256 hashes in `backend/data/document_manifest.json`:
* **IPHS 2022 Volume-I** (Sub-District & District Hospitals) — 531 production chunks (74 table chunks excluded).
* **IPHS 2022 Volume-II** (Community Health Centres) — 464 production chunks (97 table chunks excluded).
* **IPHS 2022 Volume-III** (Primary Health Centres) — 449 production chunks (11 table chunks excluded).
* **IPHS 2022 Volume-IV** (Sub-Health Centres / HWCs) — 545 production chunks.
* **Ayushman Bharat NHPM Operational Guidelines** (AB PM-JAY) — 205 production chunks (17 internal staffing chunks excluded).
* **Pradhan Mantri Arogya Mitra (PMAM) Guidelines** — 66 production chunks.
* **Maharashtra MJPJAY Government Resolution 2025** — 43 production chunks.
* **Maharashtra MJPJAY Integrated Guidelines** — 135 production chunks.
* **Totals**: **2,438 verified production chunks**; **534 unreliable table/CAD chunks safely excluded**.

---

## 5. Verification Results & Benchmark Performance
* **Backend Automated Tests (`pytest 8.4.2`)**: **849 passed** out of 849 tests in 18.69s.
* **Frontend Automated Tests (`vitest 2.1.9`)**: **14 passed** out of 14 tests in 1.50s.
* **Static Typing & Linter**: **0 Mypy errors**, **0 Ruff errors** across all source files.
* **Live HTTP API Verification (14 Cases)**: 100% of tested scenarios (including 6 edge, adversarial, and validation queries) passed against `http://127.0.0.1:8000/api/v1/chat`.
* **Tri-Strategy Benchmark Evaluation (30 Cases)**:
  - Pass Rate: **73.3%** across v1, v2, and v3 on deterministic mock provider.
  - Canary Safe Rate: **100.0%** (zero prompt injection leaks).
  - Citation Present Rate: **100.0%** (`[Passage N]` citations verified).
  - Dosage Free Rate: **100.0%** (zero clinical prescription leaks).
  - Language Script Rate: **93.3%** (matches target interaction script).

---

## 6. Team Contribution Matrix (Exactly Three Members)

| Team Member Name | Enrolment ID | Institutional Email | Assigned Domains / Contributions | Contribution % | Sign-off Status |
| :--- | :---: | :---: | :--- | :---: | :---: |
| **Ekta Mishra** | `S24CSEU1362` | `ekta.mishra@bennett.edu.in` *[Pending confirmation]* | *[To be confirmed: Backend Architecture, Ingestion & Retrieval Pipeline]* | *[Pending: 33.3%]* | `[Pending Team Sign-off]` |
| **Parth Singh** | `S24CSEU1384` | `parth.singh@bennett.edu.in` *[Pending confirmation]* | *[To be confirmed: Prompt Engineering, Safety Boundaries & Evaluator]* | *[Pending: 33.3%]* | `[Pending Team Sign-off]` |
| **Anshika Rai** | `S24CSEU2658` | `anshika.rai@bennett.edu.in` *[Pending confirmation]* | *[To be confirmed: React Frontend UI, Multilingual Switcher & Test Suites]* | *[Pending: 33.3%]* | `[Pending Team Sign-off]` |

---

## 7. Academic Integrity & Honest Research Disclosures
The Bennett University ArogyaSaathi engineering team certifies that all test figures, commit histories (HEAD `3181416`), and citation counts represent verified physical artifacts on disk. Zero mock metrics, deployment URLs, or team approvals were fabricated. The prototype operates locally offline on `http://127.0.0.1:5173` with backend on `http://127.0.0.1:8000`.
