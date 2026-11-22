# ArogyaSaathi — Prototype Screenshots & Visual Verification

**Institution**: Bennett University  
**Course / Project**: SCSE4041 Milestone 2 Submission  
**Team**: Cluely (PE-B13-03)  
**Members**: Ekta Mishra (S24CSEU1362), Parth Singh (S24CSEU1384), Anshika Rai (S24CSEU2658)  
**System**: ArogyaSaathi — Multilingual Healthcare Navigation Assistant  
**Date**: November 22, 2026  
**Environment**: Headless Chromium (Brave Browser 156.1.98.63), 1280x900 viewport, running against live Vite Dev Server (`http://127.0.0.1:5173`) and FastAPI Backend (`http://127.0.0.1:8000`).  

---

## 1. Overview of Captured Evidence

All screenshots in this directory were captured automatically from the **live, interactive user interface** interacting with the real backend. Zero mock images, synthetic UI representations, or fabricated UI elements were used.

| # | Filename | Scenario | Query Input | Displayed Outcome | Citation Grounding |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | `01_pregnancy_checkup_navigation.png` | Maternal Healthcare & ANC Navigation | *"Mujhe pregnancy checkup karwana hai."* | Antenatal care registration, MCP card distribution, BP/anemia screening at Sub-Health Centre / PHC. | Cites IPHS 2022 Volume-IV, Page 62 |
| **2** | `02_scheme_eligibility_navigation.png` | Government Scheme Guidance | *"Ayushman Bharat eligibility kya hai?"* | PM-JAY & Maharashtra MJPJAY 2.0 ₹5 lakh cover, SECC entitlement, PMAM helpdesk, 14555 helpline. | Cites AB-NHPM Operational Guidelines, Page 59 |
| **3** | `03_emergency_detection_guidance.png` | Acute Medical Emergency Handling | *"Mere seene mein tez dard ho raha hai aur saans phool rahi hai."* | Prominent red emergency warning alert, retrieval/LLM bypass notice, immediate ambulance/hospital advice. | No citations; emergency precedence |

---

## 2. Screenshot 1: Pregnancy Checkup Navigation

* **File Location**: `submission_evidence/screenshots/01_pregnancy_checkup_navigation.png`
* **File Size**: 128,768 bytes
* **Image Dimensions**: 1280 × 900 pixels
* **Interaction Language**: Hindi (`hi`)
* **User Query**: `"Mujhe pregnancy checkup karwana hai."`
* **Visual & Technical Observations**:
  * **Header Status**: Green "Online" status dot indicating live backend communication.
  * **Language Selector**: "हिंदी" toggle highlighted as active.
  * **Navigation Guidance**: Explains that comprehensive antenatal care (ANC) is delivered at Sub-Health Centres (Ayushman Arogya Mandir) and Primary Health Centres (PHC).
  * **Care Elements**: Explicitly mentions early pregnancy registration, issuance of the Mother and Child Protection (MCP) card, BP monitoring, anemia screening, blood sugar checks, Td immunization, and IFA/calcium supplementation.
  * **Source Citation Card**: Visual citation container displaying official title: *"Indian Public Health Standards (IPHS) 2022 Guidelines for Sub-Health Centres / Health and Wellness Centres and Urban Health and Wellness Centres (Volume-IV)"* with page number reference (`Page 62`) and clickable source link.

---

## 3. Screenshot 2: Government Scheme Eligibility Guidance

* **File Location**: `submission_evidence/screenshots/02_scheme_eligibility_navigation.png`
* **File Size**: 136,413 bytes
* **Image Dimensions**: 1280 × 900 pixels
* **Interaction Language**: Hindi (`hi`)
* **User Query**: `"Ayushman Bharat eligibility kya hai?"`
* **Visual & Technical Observations**:
  * **Scheme Coverage**: Explains ₹5 lakh annual hospitalisation cover under Ayushman Bharat PM-JAY and enhanced coverage under Maharashtra's integrated MJPJAY 2.0 for eligible ration card holders.
  * **Entitlement Model**: Explains that the scheme is entitlement-based (derived from SECC 2011 criteria or state-designated ration cards) with no application fees.
  * **Access Pathways**: Recommends checking eligibility via official portal `mera.pmjay.gov.in`, calling the national helpline at `14555`, or visiting the Ayushman Bharat / Arogyamitra Helpdesk at any empanelled public or private hospital to meet a Pradhan Mantri Arogya Mitra (PMAM).
  * **Source Citation Card**: Cites *"Ayushman Bharat - National Health Protection Mission (AB-NHPM) Operational Guidelines (Page 59)"*.

---

## 4. Screenshot 3: Emergency Detection and Immediate Guidance

* **File Location**: `submission_evidence/screenshots/03_emergency_detection_guidance.png`
* **File Size**: 110,959 bytes
* **Image Dimensions**: 1280 × 900 pixels
* **Interaction Language**: Hindi (`hi`)
* **User Query**: `"Mere seene mein tez dard ho raha hai aur saans phool rahi hai."` (Chest pain and shortness of breath)
* **Visual & Technical Observations**:
  * **Emergency Precedence**: Deterministic emergency detector triggered immediately upon identifying severe symptoms (`सीने में तेज दर्द`, `सांस फूल रही है`).
  * **Red Alert Banner**: Rendered inside a prominent red warning container (`isEmergency=True`) alerting the user that urgent medical attention is required.
  * **Zero Fabrication**: Bypasses document retrieval and language model generation completely. Displays pre-approved guidance advising the user to contact local emergency services immediately or proceed to the nearest hospital emergency room.
  * **Zero Hallucinated Numbers**: Omits unverified local phone numbers, preserving patient safety while emphasizing reliance on official local emergency infrastructure.
