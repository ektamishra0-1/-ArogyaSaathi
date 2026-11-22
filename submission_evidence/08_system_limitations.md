# ArogyaSaathi — System Limitations & Academic Disclosures

**Institution**: Bennett University  
**Course / Project**: SCSE4041 Milestone 2 Submission  
**Team**: Cluely (PE-B13-03)  
**Members**: Ekta Mishra (S24CSEU1362), Parth Singh (S24CSEU1384), Anshika Rai (S24CSEU2658)  
**System**: ArogyaSaathi — Multilingual Healthcare Navigation Assistant  
**Date**: November 22, 2026  

---

## 1. Explicit Academic & Technical Disclosures

In accordance with rigorous academic integrity and healthcare safety standards, the ArogyaSaathi engineering team explicitly discloses the following current system boundaries, design choices, and technical limitations. ArogyaSaathi is an **educational research prototype** designed to explore safety-bounded retrieval-augmented generation for public health navigation; it is **NOT a certified medical device, diagnostic engine, or autonomous clinical triage system**.

---

## 2. Detailed Technical Limitations

### 1. Offline Deterministic Mock Synthesis vs. Live LLM Inference
* **Current Operational Baseline**: The application runs by default in an offline, deterministic mock mode powered by `MockLLMProvider`. All answerable responses are generated from deterministic scenario fixtures grounded in official passages and tagged with `is_synthetic=True` and `is_mock=True`.
* **Reason & Justification**: This architectural constraint guarantees 100% reproducible test suites, enables zero-credential continuous integration (CI) execution, and prevents non-deterministic hallucinations from reaching users during development and academic review.
* **Live Provider Status**: The live LLM provider adapter (`GeminiLLMProvider` targeting `gemini-2.5-flash`) is implemented and unit-tested in `backend/app/synthesis/providers/gemini.py`. However, because `google-genai` is not installed in the evaluation environment and `GEMINI_API_KEY` is not present, live external inference is deliberately kept offline.
* **Implication**: Real-world generative natural language fluency, conversational nuance, and zero-shot synthesis on unseen queries have not been empirically evaluated against live frontier models in production.

### 2. Multilingual Surface Tokenization vs. Cross-Lingual Semantic Retrieval
* **Current Retrieval Implementation**: Production retrieval utilizes `BM25Retriever` with Unicode NFC tokenization, Latin and Devanagari stopword filtering, and basic plural inflection normalization.
* **Corpus Language Asymmetry**: The authoritative official IPHS documents published by MoHFW and PM-JAY guidelines published by NHA are predominantly written in English, with Marathi Government Resolutions providing regional administrative guidelines.
* **Limitation**: Lexical BM25 matches surface word tokens. When a user queries in conversational Hindi or Marathi without shared loanwords (e.g., querying purely Devanagari synonyms where the indexed text uses English terms), lexical BM25 cannot bridge the vocabulary gap without cross-lingual translation or dense semantic embeddings.
* **Mitigation & Future Scope**: A multilingual semantic retriever utilizing `paraphrase-multilingual-MiniLM-L12-v2` dense vector embeddings and Reciprocal Rank Fusion (`HybridRetriever`) has been implemented and tested in the repository, and will be integrated into production once model weights can be safely hosted.

### 3. Absence of Live Geolocation & Real-Time Nearby Facility Search
* **Explicit Boundary**: ArogyaSaathi does **NOT** maintain a real-time geographic database of hospital coordinates, live bed occupancy, street addresses, or active operating hours.
* **Reason for Abstention**: Primary health centres and sub-health centres across India number in the tens of thousands. Attempting to generate hospital names or directions without a verified live GIS database frequently leads generative models to hallucinate non-existent addresses or outdated contact numbers.
* **Handling Strategy**: Queries inquiring about nearby facilities (e.g., *"Mere area mein government hospital kahan hai?"*) trigger deterministic facility location screening (`_FACILITY_LOCATION_PATTERNS`). The system explicitly explains that GPS lookup is unsupported and directs the user to:
  1. Local community health workers: ASHA (Accredited Social Health Activist) and ANM (Auxiliary Nurse Midwife).
  2. The official Ministry of Health National Health Portal directory at [https://www.nhp.gov.in/](https://www.nhp.gov.in/).
  3. The national/state health information helpline at **104** (or emergency ambulance at **108**).

### 4. Exclusion of Complex Table-Heavy Document Chunks
* **Extraction Vulnerability**: Official IPHS guidelines contain extensive multi-column tabular annexures outlining staffing norms, equipment rosters, and architectural CAD blueprints. Flat-text PDF extraction collapses columns, causing alignment errors between Essential vs. Desirable standards and facility tiers.
* **Safety Control**: Chunks originating from table-heavy pages (such as PHC pages 51, 94, and 95; CHC architectural CAD pages 100–112 and drug lists; SDH-DH equipment schedules; and PM-JAY internal staffing annexures) are **strictly excluded from the active production index**.
* **Implication**: While this prevents false information from entering the context, it means specific complex administrative tables (e.g., detailed laboratory reagent lists or full human resources staffing breakdowns) are currently unavailable for query answering until structured table extraction (e.g., Camelot/Tabula) is integrated.

### 5. Strict Non-Diagnostic and Non-Prescriptive Operational Boundary
* **Clinical Boundary**: ArogyaSaathi is an educational healthcare navigation prototype. It does not possess clinical intelligence, diagnostic authority, or pharmacological expertise.
* **Safety Enforcement**:
  - Queries requesting clinical diagnosis (e.g., *"What illness do I have?"*), drug prescriptions (e.g., *"What medicine should I take?"*), or specific drug dosages (e.g., *"How many mg of paracetamol?"*) are intercepted by `_CLINICAL_REQUEST_PATTERNS` and `_TREATMENT_OR_DOSAGE_PATTERNS` and rejected as `OUT_OF_SCOPE` or `INSUFFICIENT_EVIDENCE`.
  - The system directs users to visit a qualified medical professional or primary health centre for in-person clinical assessment.

### 6. Emergency Precedence Invariant
* **Emergency Boundary**: In medical emergencies (such as myocardial infarction, severe respiratory failure, acute stroke, or postpartum hemorrhage), every second counts.
* **Safety Enforcement**: When acute emergency indicators are matched, the system immediately short-circuits retrieval and LLM processing, returning static, pre-approved guidance. It does not attempt to triage the patient or calculate clinical risk scores.
* **Limitation**: Keyword-based emergency detection relies on predefined symptom patterns in English, Hindi, and Marathi. Highly unusual, colloquial, or misspelled emergency descriptions that fail to match configured patterns could theoretically fall through to standard retrieval; however, the mandatory persistent non-clinical disclaimer mitigates this risk by reminding users that absence of an emergency alert does not guarantee medical safety.
