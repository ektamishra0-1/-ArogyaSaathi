# ArogyaSaathi — SCSE4041 Milestone 2 Submission Evidence Package

**Institution**: Bennett University  
**Course**: SCSE4041  
**Milestone**: Milestone 2 Final Submission  
**Team**: Cluely (PE-B13-03)  
**Members**: Ekta Mishra (`S24CSEU1362`), Parth Singh (`S24CSEU1384`), Anshika Rai (`S24CSEU2658`)  
**System**: ArogyaSaathi — Multilingual Healthcare Navigation Assistant  
**Date of Evidence Compilation**: November 22, 2026  
**Repository Branch**: `master` (HEAD: `3181416`)  

---

## 1. Evidence Package Inventory

This directory (`submission_evidence/`) contains complete, authentic, and verified documentation, test outputs, execution matrices, and prototype screenshots for ArogyaSaathi Milestone 2:

| Item / Document | Format | Description / Contents |
| :--- | :---: | :--- |
| **`MILESTONE_2_REPORT.md`** | Markdown | **Official Main Milestone 2 Report** following the exact 7 required sections: Cover Page, Prompt & Solution Design, Implementation, Demonstration & Testing, Repository, Supporting Document, and Team Contributions Table. |
| **`SUPPORTING_TECHNICAL_REPORT.pdf`** | PDF | **Dedicated 1–2 page executive Supporting Technical Report PDF** compiled directly from verified system benchmarks and architecture specifications. |
| **`SUPPORTING_TECHNICAL_REPORT.md`** | Markdown | Markdown source and textual counterpart of the 1–2 page executive supporting technical report. |
| **`FINAL_AUDIT.md`** | Markdown | **Official SCSE4041 Milestone 2 compliance audit report** detailing PASS/FAIL verdicts for all 8 criteria, prompt iteration analysis, test verification, and Microsoft Form checklist. |
| **`01_project_architecture.md`** | Markdown | Full technical architecture, frontend/backend topology, request-response workflow, RAG retrieval pipeline, emergency & abstention decision tree, and publication-ready Mermaid diagrams. |
| **`02_prompt_documentation.md`** | Markdown | Complete documentation of all prompts in the repository, complete text of `BaselinePromptStrategy` (v1) and `ImprovedPromptStrategy` (v2), trilingual static guidance templates, and generation parameters. |
| **`03_testing_results.md`** | Markdown | Comprehensive test execution report covering automated test suites (843 backend tests, 14 frontend tests) and 14 live HTTP API test cases (including edge, invalid, adversarial, and navigation queries). |
| **`03_test_cases.csv`** | CSV | Machine-readable table of all 14 live-tested scenarios with query text, language, edge flags, HTTP status, response category, grounded status, citation counts, and pass/fail verdicts. |
| **`04_implementation_status.md`** | Markdown | Detailed implementation status of all 15 system modules categorized into Working, Partly Working, and Not Started with verified evidence and limitations. |
| **`04_implementation_matrix.csv`** | CSV | Tabular CSV mapping each system module, primary source files, functions, operational status, and verified evidence/limitations. |
| **`05_prompt_iteration_log.md`** | Markdown | Genuine prompt engineering evolution log detailing Iteration 1 (Baseline Control), Iteration 2 (Hardened Injection-Isolated), and Iteration 3 (Scenario Guidance & Context Refinement) with comparative experimental metrics. |
| **`06_screenshots_overview.md`** | Markdown | Detailed documentation and technical metadata for the 3 actual prototype screenshots captured from the live web application. |
| **`07_repository_status.md`** | Markdown | Comprehensive Git status, recent commit history, summary of changes since Milestone 1, and required dependencies/data files to execute the project locally. |
| **`08_system_limitations.md`** | Markdown | Academic and safety disclosures detailing offline mock synthesis, multilingual lexical retrieval boundaries, exclusion of complex tables, and absence of live GPS hospital search. |
| **`screenshots/`** | PNG | Directory containing 3 authentic, unmanipulated screenshots captured from the running prototype: `01_pregnancy_checkup_navigation.png`, `02_scheme_eligibility_navigation.png`, and `03_emergency_detection_guidance.png`. |
| **`scripts/`** | JavaScript | Automated CDP screenshot capture script (`capture_screenshots.mjs`) used to interact with the live running React UI and headless Chromium. |

---

## 2. Key Verification Metrics at a Glance

* **Automated Backend Tests**: **849 passed** out of 849 tests (`pytest`)
* **Automated Frontend Tests**: **14 passed** out of 14 tests (`vitest`)
* **Static Type Checking**: **0 errors** across 55 source files (`mypy`)
* **Code Quality & Linter**: **0 errors**, 60 files formatted (`ruff`)
* **Live API Scenarios Verified**: **14 out of 14 passed** (including 6 edge/invalid cases)
* **Authoritative Knowledge Base**: **8 verified official government documents** (4 IPHS 2022 standards + 4 PM-JAY & MJPJAY scheme guidelines)
* **Production Index**: **2,438 verified chunks** (534 unreliable table/CAD chunks excluded)
* **Safety Precedence**: **100% emergency detection and retrieval bypass** for acute medical indicators
