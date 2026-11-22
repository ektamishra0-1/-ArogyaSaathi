# ArogyaSaathi (आरोग्यसाथी)

**ArogyaSaathi** is a multilingual, document-grounded public healthcare navigation educational prototype designed to help underserved communities in Maharashtra, India understand and access government health schemes, public healthcare facilities, and entitlement procedures.

---

> ### ⚠️ Critical Disclaimer & Educational Prototype Status
> **ArogyaSaathi is an educational and research prototype only.**
> * **Not Medical Advice / No Diagnosis:** The system does **not** diagnose medical conditions, provide clinical advice, or prescribe medications.
> * **No Hallucination of Healthcare Facilities:** The system will never invent or guess healthcare facilities, addresses, operating hours, phone numbers, or available specialties.
> * **Authoritative Emergency Numbers:** Emergency numbers are strictly non-hallucinated and served from deterministically verified registries.
> * **Emergency Detection First:** Medical emergencies are flagged offline by deterministic keyword and triage classifiers before any LLM is contacted, directing the user immediately to official emergency services (e.g., 108 / 102).

---

## Architecture Overview

```
                      ┌────────────────────────────────────────┐
                      │          React + TypeScript UI         │
                      │       (Vite, Accessible, Multilingual)  │
                      └───────────────────▲────────────────────┘
                                          │  REST / JSON
                                          ▼
                      ┌────────────────────────────────────────┐
                      │          FastAPI Backend (Python)      │
                      │  - Pydantic v2 Contract Validation     │
                      │  - Privacy / PII Redaction Filter      │
                      └───────────────────▲────────────────────┘
                                          │
                   ┌──────────────────────┴──────────────────────┐
                   │                                             │
                   ▼                                             ▼
       ┌────────────────────────┐                   ┌────────────────────────┐
       │ Deterministic Safety   │                   │ Hybrid Retrieval Engine│
       │ & Emergency Triage     │                   │ - Lexical (BM25)       │
       │ (Runs Offline, No LLM) │                   │ - Semantic (ChromaDB + │
       └────────────────────────┘                   │   multilingual-e5)     │
                                                    └────────────┬───────────┘
                                                                 │
                                                                 ▼
                                                    ┌────────────────────────┐
                                                    │ LLM Provider Adapter   │
                                                    │ - Mock Provider        │
                                                    │ - Anthropic / OpenAI   │
                                                    │ - Grounded Response &  │
                                                    │   Deterministic Check  │
                                                    └────────────────────────┘
```

- **Frontend:** React, TypeScript, Vite, Vitest. Designed for low-literacy accessibility and seamless language switching (Marathi, Hindi, English).
- **Backend:** FastAPI, Python 3.11, Pydantic v2, Ruff, mypy, pytest.
- **Retrieval & Ingestion:** ChromaDB, `intfloat/multilingual-e5-small` embeddings, `rank_bm25`, and `pypdf` (with `PyMuPDF` fallback) indexing official Maharashtra Government healthcare schemes (e.g., Mahatma Jyotirao Phule Jan Arogya Yojana - MJPJAY, Ayushman Bharat - PMJAY).
- **AI & Grounding:** Pluggable LLM adapters with a deterministic Mock Provider for zero-cost, offline development and automated testing, alongside optional Anthropic Claude and OpenAI GPT adapters.
- **Safety Layer:** Zero-trust architecture where user inputs and retrieved documents are treated as untrusted data, emergency triage is deterministic and offline, and citations are strictly verified before responses are emitted.

---

## Prerequisites

* **Operating System:** macOS, Linux, or Windows (WSL recommended)
* **Python:** 3.11.x (verified with 3.11.16)
* **Node.js:** v20+ or v22+ (verified with v22.14.0)
* **npm:** v10+ (verified with 10.9.2)
* **Git:** Version control system

---

## Repository Structure

```
ArogyaSaathi/
├── backend/
│   ├── app/         # FastAPI routes, schemas, core logic, safety guardrails
│   ├── config/      # Pydantic settings and environment management
│   ├── data/        # Grounded document registry, official scheme PDFs, vector stores
│   ├── scripts/     # Ingestion, validation, and offline benchmarking utilities
│   └── tests/       # Unit, integration, safety, and evaluation suites
├── frontend/        # React + TypeScript client (scaffolding in Phase 12)
├── docs/            # Architecture specifications and implementation plan
├── .env.example     # Environment template with placeholder values
├── .gitignore       # Git ignore rules for Python, Node, macOS, DBs, and secrets
└── README.md        # Project documentation
```

---

## Development Workflow & Roadmap

Development is organized into phased milestones documented in [docs/implementation_plan.md](file:///Users/ektamishra/Desktop/ArogyaSaathi/docs/implementation_plan.md):

1. **Phase 1:** Project initialization, directory structure, environment templates, and documentation. *(Current Phase)*
2. **Phase 2–5:** Backend foundation, schemas, deterministic emergency detection, PII redaction, and mock/pluggable LLM adapters.
3. **Phase 6–10:** Document ingestion, hybrid BM25 + ChromaDB retrieval, evidence assessment, citation enforcement, and safe abstention.
4. **Phase 11–13:** FastAPI endpoints, React frontend, and automated test suites.
5. **Phase 14–16:** Evaluation framework, documentation, and final system verification.

### Mock Provider First
The project operates by default with `LLM_PROVIDER=mock`, allowing the full retrieval, emergency detection, schema validation, and citation pipeline to be tested deterministically without internet connectivity or third-party API keys.


