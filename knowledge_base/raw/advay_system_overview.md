---
document_id: advay-system-overview-2.0
source_name: ADVAY Conversational Intelligence 2.0 Architecture & Safety Policy
publisher: ADVAY Research Project
publication_date: 2026-12-25
review_date: 2026-12-25
document_version: 2.0.0
topic: system_overview
license: MIT-Prototype-Documentation
---

## What ADVAY Is
ADVAY is an experimental hybrid AI research prototype combining independently trained scikit-learn machine learning classifiers, deterministic natural-language symptom extraction, a replaceable hosted LLM provider interface, source-grounded document retrieval, and an independent safety screening engine.

## What ADVAY Is Not
ADVAY is not a medical device, does not provide confirmed medical diagnoses, does not prescribe or adjust medications, and is not clinically validated for patient care. All outputs are informational research outputs requiring qualified human oversight.

## Emergency Safety Architecture
Before any conversational or ML processing occurs, deterministic safety rules screen user messages for emergency warning signs such as severe breathing distress, crushing chest pain, stroke warning signs, uncontrolled bleeding, anaphylaxis, seizures or unresponsiveness, sepsis red flags, and self-harm crisis expressions. Emergency escalation cannot be disabled or overridden by a language model prompt or retrieved document.

## Independent Machine Learning Models
ADVAY keeps four model families strictly separated:
1. ADVAY ACUITY (protected research API): emergency department acuity prototype.
2. ADVAY DETERIORATION (protected research API): 24-hour experimental deterioration prototype.
3. Symptom Classifier: trained on 96,088 rows with 230 binary symptom features and 100 disease labels using vector-hash grouped splits to prevent duplicate-vector leakage across train, validation, and test splits.
4. Text Classifier: trained on 1,200 natural-language descriptions across 24 labels using normalized-text grouped splits.

Candidate scores returned by conversational models are uncalibrated dataset association scores, not clinical disease probabilities.

## Knowledge Retrieval and Citations
ADVAY only cites documents actually ingested into the local reviewed knowledge store (`knowledge_base/raw/`). When no reviewed external clinical guideline (for example from WHO, MedlinePlus, NHS, or CDC) matches a user's question, ADVAY explicitly discloses that it has insufficient reviewed medical sources instead of fabricating citations.

## Privacy and Data Governance
Public browser chat sessions use per-session bearer tokens verified with SHA-256 and constant-time comparison rather than exposing permanent shared backend tokens. Common PII and secret patterns are redacted before logging and before optional external LLM API calls. Raw clinical datasets, environment secrets, and binary model weights are excluded from source control archives.
