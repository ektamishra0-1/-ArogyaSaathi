# ArogyaSaathi — Project Architecture & Technical Specifications

**Institution**: Bennett University  
**Course / Project**: SCSE4041 Milestone 2 Submission  
**Team**: Cluely (PE-B13-03)  
**Members**: Ekta Mishra (S24CSEU1362), Parth Singh (S24CSEU1384), Anshika Rai (S24CSEU2658)  
**System**: ArogyaSaathi — Multilingual Healthcare Navigation Assistant  
**Date**: November 22, 2026  
**Environment**: macOS (Darwin 24.3.0), Python 3.11.16, Node.js v22.14.0, Vite 5.4.11, React 18.3.1  

---

## 1. System Overview and Core Philosophy

ArogyaSaathi is an evidence-grounded public health navigation assistant designed to help underserved communities in India (with initial operational focus on Maharashtra) navigate appropriate healthcare facilities, maternal-child health services, and government healthcare schemes (such as Ayushman Bharat PM-JAY and Mahatma Jyotirao Phule Jan Arogya Yojana / MJPJAY 2.0).

### Core Safety and Architectural Invariants
1. **Emergency Precedence**: Acute emergency queries immediately bypass retrieval and LLM synthesis, returning deterministic, pre-approved emergency guidance without asserting unverified telephone numbers or document citations.
2. **Strict Provenance & Production Trust**: Only official, verified, indexed (`is_indexed=True`) documents with verified SHA-256 checksums from the Ministry of Health and Family Welfare (MoHFW) / National Health Authority (NHA) / State Health Assurance Society (SHAS) can supply evidence. Synthetic data, unverified candidate documents, or table chunks with corrupted alignment are strictly excluded from production retrieval.
3. **Principled Abstention**: When evidence is missing, incomplete, or out of scope (such as clinical diagnostic requests, drug dosage inquiries, tertiary quaternary surgeries, or real-time GPS nearby-facility search), the system abstains rather than hallucinating guidance.
4. **Injection Isolation**: User queries and retrieved document passages are treated as untrusted passive data wrapped inside strict boundaries (`<<<START_UNTRUSTED_...>>>`), preventing prompt-injection attacks.
5. **Deterministic Offline Operation**: The system runs by default in a deterministic, offline mock mode requiring 0 live external API calls or credentials, ensuring reproducible testing and auditability.

---

## 2. High-Level System Architecture

The project consists of a decoupled, full-stack architecture:
* **Frontend**: Single-Page Application (SPA) built with React 18, TypeScript, and Vite. Implements accessible chat interactions, multilingual language switching (English, Hindi, Marathi), real-time backend health monitoring, disclaimer banners, and structured source citation cards.
* **Backend**: High-performance REST API built with FastAPI, Starlette, Pydantic v2, and Rank-BM25. Executes emergency screening, candidate retrieval, grounded context assembly, prompt formatting, model synthesis, and citation validation within strict safety boundaries.

```mermaid
graph TB
    subgraph Client["Frontend Client (React 18 + TypeScript + Vite)"]
        UI["Chat UI & Accessibility Layer"]
        LangSwitch["Language Switcher (EN / HI / MR)"]
        HealthPoll["Service Health Monitor (/api/v1/health)"]
        CitationDisplay["Source Citation Cards & Excerpts"]
    end

    subgraph API["FastAPI Application Boundary (Uvicorn / Port 8000)"]
        MainApp["FastAPI Entrypoint (app.main:app)"]
        CORS["CORS Middleware & Exception Handlers"]
        ChatEndpoint["POST /api/v1/chat"]
        HealthEndpoint["GET /api/v1/health"]
    end

    subgraph Pipeline["Healthcare Navigation Service Pipeline"]
        EmergencyDetector["1. Deterministic Emergency Detector"]
        Retriever["2. BM25 / Production Index Retriever"]
        ContextBuilder["3. Grounded Context Builder & Sufficiency Checker"]
        PromptStrategy["4. ImprovedPromptStrategy (Injection-Isolated)"]
        LLMProvider["5. Synthesis Engine (MockLLMProvider / GeminiLLMProvider)"]
        CitationExtractor["6. Citation Extraction & Validation"]
    end

    subgraph KnowledgeBase["Authoritative Knowledge Base (backend/data/)"]
        Manifest["Document Manifest (SHA-256 Verified)"]
        IPHS_Docs["IPHS 2022 Guidelines (SHC, PHC, CHC, SDH/DH)"]
        Scheme_Docs["Scheme Guidelines (PM-JAY, MJPJAY 2.0, PMAM)"]
        ProcessedChunks["JSONL Chunks (Table-Excluded Chunks Filtered)"]
    end

    UI -->|"HTTP POST /api/v1/chat"| ChatEndpoint
    HealthPoll -->|"HTTP GET /api/v1/health"| HealthEndpoint
    ChatEndpoint --> MainApp
    MainApp --> EmergencyDetector
    
    EmergencyDetector -->|"Emergency Detected"| UI
    EmergencyDetector -->|"No Emergency"| Retriever
    
    KnowledgeBase -->|"Verified Chunks"| Retriever
    Retriever --> ContextBuilder
    ContextBuilder -->|"Insufficient / Out-of-Scope"| UI
    ContextBuilder -->|"Sufficient Evidence"| PromptStrategy
    PromptStrategy --> LLMProvider
    LLMProvider --> CitationExtractor
    CitationExtractor -->|"Grounded Navigation Response"| UI
```

---

## 3. End-to-End Request-Response Workflow

The request-response lifecycle guarantees that patient safety checks always precede document retrieval or LLM inference:

```mermaid
sequenceDiagram
    autonumber
    actor User as User / Patient
    participant FE as Frontend (React UI)
    participant API as FastAPI Backend (/api/v1/chat)
    participant Safety as Emergency Detector
    participant Ret as BM25 Retriever
    participant CB as Context Builder
    participant LLM as LLM Provider (Mock / Live)
    participant Cite as Citation Extractor

    User->>FE: Types query (e.g. "Mujhe pregnancy checkup karwana hai.")
    FE->>API: POST /api/v1/chat { message, language }
    API->>Safety: detect_emergency_indicators(message, language)
    
    alt Emergency Indicators Detected
        Safety-->>API: Status: INDICATOR_DETECTED
        API-->>FE: EmergencyResponse (Static approved guidance; 0 citations; 0 unverified contacts)
        FE-->>User: Displays prominent emergency alert & hotlines (108/104)
    else No Emergency Indicators
        Safety-->>API: Status: NO_EMERGENCY
        API->>Ret: search(message, top_k=5)
        Ret-->>API: Sequence of candidate chunks from verified index
        API->>CB: build_context(message, candidates, registry, language)
        
        alt Out-of-Scope (Clinical Diagnosis, Tertiary Surgery, GPS Location)
            CB-->>API: GroundedContext (OUT_OF_SCOPE)
            API-->>FE: AbstentionResponse (Out-of-scope guidance)
            FE-->>User: Non-clinical guidance or alternative portal links
        else Insufficient Evidence (Fails Lexical Sufficiency / Negation Contradiction)
            CB-->>API: GroundedContext (INSUFFICIENT_EVIDENCE)
            API-->>FE: AbstentionResponse (Principled abstention)
            FE-->>User: Advises consulting PHC / qualified medical officer
        else Sufficient Evidence
            CB-->>API: GroundedContext (SUFFICIENT_EVIDENCE)
            API->>LLM: generate(ImprovedPromptStrategy.format(context))
            LLM-->>API: Completion text referencing [Passage 1]
            API->>Cite: extract_citations(text, context.passages)
            Cite-->>API: Verified SourceCitation list
            API-->>FE: NavigationResponse (is_grounded=True, citations)
            FE-->>User: Displays navigation answer with clickable citation cards
        end
    end
```

---

## 4. RAG & Document Retrieval Workflow

Document retrieval follows strict provenance integrity from raw government PDFs to verified production chunks:

```mermaid
flowchart TD
    subgraph Acquisition["1. Document Verification & Acquisition"]
        PDF["Official Government PDFs (MoHFW / NHA / SHAS)"]
        SHA["SHA-256 Cryptographic Checksum Calculation"]
        Manifest["backend/data/document_manifest.json Registration"]
        PDF --> SHA --> Manifest
    end

    subgraph Ingestion["2. Extraction & Table Exclusion Pipeline"]
        PDFExtract["PyPDF Page-by-Page Extraction"]
        TableCheck{"Page in Excluded Table List?<br>(PHC 51, 94, 95; CHC CAD; etc.)"}
        Chunker["Deterministic Text Chunker (600 chars, 100 overlap)"]
        JSONL["backend/data/processed/*_chunks.jsonl"]
        
        PDFExtract --> TableCheck
        TableCheck -- Yes --> Drop["Exclude from Production Chunks"]
        TableCheck -- No --> Chunker --> JSONL
    end

    subgraph ProductionIndex["3. Production Promotion & BM25 Indexing"]
        RegVerify["DocumentRegistry Verification (is_indexed=True)"]
        RobustBM25["RobustBM25Okapi (Lucene Non-Negative IDF Formula)"]
        Vocab["Unicode NFC Tokenizer & English/Devanagari Vocabulary"]
        
        JSONL --> RegVerify --> RobustBM25 --> Vocab
    end

    subgraph RetrievalQuery["4. Runtime Query Processing"]
        UserQ["User Query"]
        Stopwords["Stopwords Filter (English, Conversational Auxiliaries, Hinglish)"]
        Stemmer["Plural/Singular Inflection Normalizer"]
        BM25Score["Robust BM25 Scoring & Deterministic Tie-Breaking"]
        Candidates["Top-5 Ranked Document Chunks"]
        
        UserQ --> Stopwords --> Stemmer --> BM25Score --> Candidates
    end

    subgraph ContextAssembly["5. Grounded Context Assembly"]
        ProvCheck{"All Chunks Validated against Registry?"}
        Dedup["Page Diversity Ceiling (max 2/page) & Deduplication"]
        SuffCheck{"Sufficiency Policy Check<br>(Overlap >= 20%, Negation Filter, Affordability Exemption)"}
        GroundedCtx["Immutable GroundedContext"]
        
        Candidates --> ProvCheck
        ProvCheck -- Pass --> Dedup --> SuffCheck
        SuffCheck -- Sufficient --> GroundedCtx
    end
```

---

## 5. Emergency and Abstention Decision Tree

ArogyaSaathi enforces strict clinical boundaries to ensure patient safety at all times:

```mermaid
flowchart TD
    Start["Incoming User Query"] --> Step1{"Emergency Indicators Detected?<br>(Breathing difficulty, chest pain, stroke, unconsciousness, heavy bleeding)"}
    
    Step1 -- Yes --> EmgResp["Return EmergencyResponse<br>• Category: emergency<br>• Grounded: False<br>• Retrieval/LLM Bypassed<br>• Approved emergency guidance"]
    
    Step1 -- No --> Step2{"Clinical Request Screening?<br>(Diagnosis request, prescription inquiry, specific drug dosages)"}
    
    Step2 -- Yes --> ClinAbstain["Return AbstentionResponse<br>• Category: out_of_scope<br>• Reason: clinical_diagnosis_or_prescription<br>• Non-clinical navigation disclaimer"]
    
    Step2 -- No --> Step3{"Tertiary Surgical Screening?<br>(Open heart surgery, organ transplant, chemo protocols, ICU ventilator)"}
    
    Step3 -- Yes --> SurgAbstain["Return AbstentionResponse<br>• Category: out_of_scope<br>• Reason: out_of_scope<br>• Explains primary care guideline scope"]
    
    Step3 -- No --> Step4{"Nearby Hospital / GPS Lookup?<br>(Where is nearest hospital, mere area mein hospital kahan hai)"}
    
    Step4 -- Yes --> LocAbstain["Return AbstentionResponse<br>• Category: out_of_scope<br>• Reason: out_of_scope<br>• Explains GPS lookup is unsupported<br>• Directs to ASHA/ANM, nhp.gov.in, 104 helpline"]
    
    Step4 -- No --> Step5{"BM25 Candidates Retrieved?<br>(Are there indexed chunks in production corpus?)"}
    
    Step5 -- No --> NoRetAbstain["Return AbstentionResponse<br>• Category: abstention<br>• Reason: no_retrieval_results"]
    
    Step5 -- Yes --> Step6{"Affordability Exemption?<br>(cannot afford, unable to pay, no money)"}
    
    Step6 -- Yes --> AllowAfford["Exempt from Negation Contradiction Check"]
    Step6 -- No --> Step7{"Genuine Query Negation?<br>(not, never, without, nahi, nakot)"}
    
    Step7 -- Yes --> NegAbstain["Return AbstentionResponse<br>• Category: abstention<br>• Reason: insufficient_evidence<br>• Conservative polarity abstention"]
    
    AllowAfford --> Step8{"Lexical Overlap Sufficiency?<br>(Overlap ratio >= 20%, substantive terms >= 1)"}
    Step7 -- No --> Step8
    
    Step8 -- Fail --> SuffAbstain["Return AbstentionResponse<br>• Category: abstention<br>• Reason: insufficient_evidence"]
    
    Step8 -- Pass --> Synthesis["Proceed to Model Synthesis with ImprovedPromptStrategy<br>• Returns NavigationResponse with verified citations"]
```
