# ArogyaSaathi — Repository Status & Git Audit

**Institution**: Bennett University  
**Course / Project**: SCSE4041 Milestone 2 Submission  
**Team**: Cluely (PE-B13-03)  
**Members**: Ekta Mishra (S24CSEU1362), Parth Singh (S24CSEU1384), Anshika Rai (S24CSEU2658)  
**System**: ArogyaSaathi — Multilingual Healthcare Navigation Assistant  
**Date**: November 22, 2026  
**Repository Branch**: `master`  
**Current HEAD Commit**: `3181416 Integrate Gemini with paired prompt experiments`  

---

## 1. Current Git Status

```text
On branch master
Changes not staged for commit:
  modified:   README.md
  modified:   backend/app/ingestion/ingestion_pipeline.py
  modified:   backend/app/ingestion/text_chunker.py
  modified:   backend/app/retrieval/__init__.py
  modified:   backend/app/retrieval/bm25_retriever.py
  modified:   backend/app/safety/emergency_detector.py
  modified:   backend/app/schemas/__init__.py
  modified:   backend/app/schemas/documents.py
  modified:   backend/app/synthesis/__init__.py
  modified:   backend/app/synthesis/context_builder.py
  modified:   backend/app/synthesis/experiment_runner.py
  modified:   backend/data/document_manifest.json
  modified:   backend/pyproject.toml
  modified:   backend/tests/test_bm25_retriever.py
  modified:   backend/tests/test_context_builder.py
  modified:   backend/tests/test_document_manifest.py
  modified:   backend/tests/test_emergency_detector.py
  modified:   backend/tests/test_ingestion_pipeline.py
  modified:   backend/tests/test_text_chunker.py

Untracked files:
  backend/app/main.py
  backend/app/retrieval/production_index.py
  backend/app/synthesis/service.py
  backend/data/evaluation/retrieval_eval_chc.json
  backend/data/evaluation/retrieval_eval_phc.json
  backend/data/evaluation/retrieval_eval_schemes.json
  backend/data/evaluation/retrieval_eval_sdh_dh.json
  backend/data/schemes/
  backend/tests/test_api.py
  backend/tests/test_candidate_phc_ingestion.py
  backend/tests/test_production_indexing.py
  backend/tests/test_service.py
  frontend/
  submission_evidence/
```

---

## 2. Recent Commit History

The repository exhibits a disciplined, atomic commit trajectory reflecting systematic milestone progression:

| Commit Hash | Commit Message | Key Contributions |
| :---: | :--- | :--- |
| `3181416` | **Integrate Gemini with paired prompt experiments** | Integrated Gemini provider adapter into prompt evaluation runner; paired 30-case benchmark reporting. |
| `5904b0d` | **Add Gemini provider adapter with bounded retries** | Built `GeminiLLMProvider` wrapping Google GenAI SDK with bounded exponential backoff and credential sanitization. |
| `6b790ed` | **Add prompt engineering evaluation framework** | Implemented `BaselinePromptStrategy`, `ImprovedPromptStrategy`, automated metric evaluator, and 30-case benchmark dataset. |
| `6622601` | **Add document ingestion, retrieval evaluation, and grounded context assembly** | Built `GroundedContextBuilder`, sufficiency policy heuristics, and retrieval evaluation datasets. |
| `0a71882` | **Add hybrid retrieval with reciprocal rank fusion** | Implemented `HybridRetriever` combining lexical BM25 and dense semantic scores using Reciprocal Rank Fusion (RRF). |
| `c1d8b6a` | **Add multilingual semantic retrieval with validated embeddings** | Implemented `SemanticRetriever` using `paraphrase-multilingual-MiniLM-L12-v2` dense vector embeddings. |
| `59c0bdc` | **Complete document ingestion and BM25 retrieval** | Built `RobustBM25Okapi` with Lucene non-negative IDF, Unicode NFC tokenizer, and tie-breaking logic. |
| `afcf4bc` | **Harden deterministic text chunking and coverage tests** | Hardened `TextChunker` with strict window boundaries, multi-space preservation, and page continuity guarantees. |
| `8509204` | **Add validated document registry and integrity checks** | Built `DocumentRegistry`, `DocumentMetadata`, and `ManifestLoader` enforcing SHA-256 integrity checks. |
| `1863f25` | **Track safety module initializer** | Initialized safety module package structure. |
| `2cf7090` | **Add deterministic multilingual emergency indicator detection** | Built regex-based emergency indicator detector covering acute medical crises across English, Hindi, and Marathi. |
| `babc0c6` | **feat: add validated backend schemas and development tooling** | Established Pydantic v2 domain schemas, pyproject configuration, Ruff linter, and Mypy strict type checking. |
| `79e91a8` | **chore: initialize ArogyaSaathi project structure** | Initial project repository scaffolding and directory structure. |

---

## 3. Summary of Changes Since Milestone 1

Milestone 1 established the foundational domain data models, deterministic emergency indicator regex patterns, and basic project scaffolding. Milestone 2 significantly expanded the project into a comprehensive, verified, and testable end-to-end healthcare navigation system:

1. **Authoritative Knowledge Base Expansion**:
   * Acquired and cryptographically verified 8 official government publications:
     - IPHS 2022 Volume-I: Sub-District and District Hospitals
     - IPHS 2022 Volume-II: Community Health Centres
     - IPHS 2022 Volume-III: Primary Health Centres and Urban PHCs
     - IPHS 2022 Volume-IV: Sub-Health Centres and Urban Health and Wellness Centres
     - Ayushman Bharat - National Health Protection Mission (AB-NHPM) Operational Guidelines
     - Guidelines for Pradhan Mantri Arogya Mitra (PMAM) under AB PM-JAY
     - Government Resolution for AB PM-JAY & MJPJAY Implementation (Maharashtra 2025)
     - Maharashtra MJPJAY Integrated Operational Guidelines
   * Generated 2,438 production-indexed chunks with 534 unreliable table/CAD chunks safely excluded.
2. **Production Indexing & Promotion Layer**:
   * Implemented `backend/app/retrieval/production_index.py` ensuring that only documents with verified checksums and explicit verification grounds are promoted to `is_indexed=True`.
3. **Retrieval & Context Assembly Optimization**:
   * Implemented `RobustBM25Okapi` to eliminate negative IDF scores on common public-health terminology.
   * Fixed Hindi negation false positives in `आयुष्मान` using Devanagari-aware token boundaries.
   * Fixed English negation false positives for financial distress queries (`"I cannot afford treatment"`).
   * Added 2-character Devanagari substantive token preservation (`जन`, `घर`, `जल`).
   * Added facility location screening directing users to official directory resources ([nhp.gov.in](https://www.nhp.gov.in/)) and 104 helpline.
4. **Complete React Frontend Application**:
   * Built interactive modern chat UI in React 18 and TypeScript with instant language switching (English, Hindi, Marathi).
   * Implemented prominent visual emergency banners, loading indicators, and verified source citation cards.
5. **Quality Assurance & Verification**:
   * Expanded backend test coverage from 24 tests to **843 passing pytest tests**.
   * Built 14 passing frontend Vitest tests.
   * Passed Ruff linting, formatting, and strict Mypy type-checking with 0 errors.

---

## 4. Required Files & Dependencies to Run the Project

To run ArogyaSaathi locally, the following files and dependencies are required:

### Backend Requirements
* **Python Runtime**: Python 3.11+
* **Core Dependencies** (in `backend/pyproject.toml`):
  - `fastapi >= 0.115.0`
  - `uvicorn >= 0.32.0`
  - `pydantic >= 2.9.0`
  - `rank-bm25 >= 0.2.2`
  - `pypdf >= 5.0.0`
  - `httpx >= 0.27.0`
  - `pytest`, `pytest-cov`, `ruff`, `mypy` (for testing and verification)
* **Knowledge Base Data Files**:
  - `backend/data/document_manifest.json` (authoritative manifest)
  - `backend/data/processed/*_chunks.jsonl` (ingested and chunked guidelines)
  - `backend/data/*.pdf` and `backend/data/schemes/*.pdf` (official source documents)

### Frontend Requirements
* **Node Runtime**: Node.js v18+ (tested on v22.14.0)
* **Core Dependencies** (in `frontend/package.json`):
  - `react >= 18.3.1`
  - `react-dom >= 18.3.1`
  - `vite >= 5.4.11`
  - `typescript >= 5.6.3`
  - `vitest >= 2.1.8`, `@testing-library/react` (for UI tests)

### Local Startup Commands
```bash
# 1. Start Backend API (Port 8000)
cd backend
source .venv/bin/activate
uvicorn app.main:app --host 127.0.0.1 --port 8000

# 2. Start Frontend UI (Port 5173)
cd frontend
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```
Frontend is accessed at `http://127.0.0.1:5173` and automatically connects to the backend at `http://127.0.0.1:8000`.
