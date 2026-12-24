# Changelog

## 2.0.0 — Conversational Health Intelligence Prototype (2026-12-25)

### Added
- **NLP Subsystem (`advay/nlp/`)**:
  - `parser.py`: `symptomssingle.csv` structured parser recording failures explicitly and marking numbers `unverified_source_number_not_probability`.
  - `vocabulary.py`: Canonical symptom vocabulary (`314` entries: 230 exact columns + 84 lay synonyms) with provenance and ambiguity notes.
  - `extractor.py`: Deterministic symptom extractor preserving `present`, `denied`, `historical`, `hypothetical`, and `other_person` statuses plus duration parsing (`to_binary_vector` uses strictly `present` only).
- **Conversational ML Subsystem (`advay/ml/`) & Scripts (`scripts/`)**:
  - `symptom_classifier.py`: Vector-hash grouped train/val/test splitting (zero duplicate-vector leakage across splits) with conflict-slice and OOD checks. Logistic Regression selected (`val macro F1 0.8897`, `test macro F1 0.8952`, `balanced acc 0.8977`, `conflict-slice acc 0.3767`).
  - `text_classifier.py`: Normalized-text grouped splitting. TF-IDF + Linear SVM selected (`val macro F1 0.9588`, `test macro F1 0.9787`, `balanced acc 0.9866`).
  - `inference.py`: SHA-256 verified startup registry returning uncalibrated `MLPredictionEnvelope` outputs with OOD flags.
  - `scripts/audit_datasets.py` and `scripts/train_conversational_ml.py`.
- **Conversational Safety Engine (`advay/safety/`)**:
  - `emergency_detector.py`: Deterministic red-flag escalation with negation awareness (errs safely on ambiguity; never suppresses self-harm crisis expressions).
  - `response_guard.py`: Blocks definitive diagnostic claims, unsafe dosing directives, secret leaks, and prompt injections.
  - `privacy.py`: Redacts emails, phones, SSN/Aadhaar-like IDs, bearer tokens, and query-string secrets.
- **Medical Knowledge Engine (`advay/knowledge/`)**:
  - Heading-aware chunking, SHA-256 frontmatter ingestion, zero-pickle JSON `TfidfCosineIndex` behind pluggable `VectorIndex` protocol, prompt-injection chunk filtering, and traceable `Citation` building.
  - `knowledge_base/raw/README.md` (WHO/MedlinePlus/NHS/CDC governance) and `knowledge_base/raw/advay_system_overview.md`.
- **Conversation Core, Store & Orchestrator (`advay/conversation/`, `advay/conversation_store/`, `advay/intelligence/`)**:
  - Replaceable `LanguageModelProvider` ABC with real `httpx` REST adapters for Gemini (`x-goog-api-key` header) and OpenAI-compatible APIs (never returns fake mocks when unconfigured).
  - Parameterized SQLite `SessionRepository` with SHA-256 hashed per-session owner tokens (`hmac.compare_digest`), CRUD, feedback, and retention cleanup.
  - `ConversationOrchestrator`: strict order `privacy -> emergency short-circuit -> NLP -> ML -> RAG -> LLM (or honest deterministic fallback) -> response guard`.
- **FastAPI v1 Gateway & Editorial Website UI (`advay/api/`)**:
  - Added `rate_limit.py` and `routes/chat.py` (`/api/v1/sessions`, `/api/v1/chat`, `/api/v1/chat/stream` SSE over POST, `/api/v1/feedback`, `/api/v1/health`).
  - Added explicit `ADVAY_CORS_ORIGINS` CORS configuration, CSP, `Referrer-Policy: no-referrer`, and safe generic 500 error handler while preserving `/experimental/*` untouched.
  - Upgraded `advay/api/static/{index.html,styles.css,app.js}` to an editorial navy/white/muted-blue 4-view interface (Assistant, Conversation History, Information & Transparency, Protected Research Workbench) using zero `innerHTML` with untrusted content.
- **Design System & Deployment Configs**:
  - `docs/architecture/DESIGN_SYSTEM_RULES.md`, `Dockerfile`, `render.yaml`, `frontend/vercel.json`, updated `.env.example`, `.gitignore`, `pyproject.toml`, and `README.md`.
- **Tests**: Added unit, safety, integration, and data-integrity tests covering all new subsystems while preserving all 30 existing tests.

### Known Limitations
1. **No External Clinical Guidelines Indexed Yet**: `knowledge_base/raw/` ships only ADVAY's verified system overview; reviewed WHO/MedlinePlus/NHS/CDC documents must be vetted and added before citing clinical guidance.
2. **Dataset Overlap & Small Text Set**: Dataset A shares `100/100` diseases and `229/230` symptoms with `symptomssingle.csv`, and all `4,046` repeated feature vectors conflict (`8,924` rows). `Symptom2Disease.csv` has only `50` curated examples per class.
3. **Uncalibrated Association Scores**: Conversational ML outputs are uncalibrated and must not be interpreted as clinical probabilities.
4. **No Real Credentialed EHR Data Bundled**: `MIMIC-IV`, `MIMIC-IV-ED`, `MIETIC`, and `eICU` remain unbundled external PhysioNet datasets.
5. **Hosted LLM Optional**: External LLM synthesis activates only when `GEMINI_API_KEY` or `OPENAI_API_KEY` is configured on the backend.

## 0.1.0 — Code Review Remediation & Research Workbench (Prior Baseline)
- Preserved all existing ACUITY/DETERIORATION core contracts, Synthea/MIETIC/MIMIC-IV-ED/eICU adapters, temporal/patient splitters, evaluation reports, artifact signing, authenticated `/experimental/*` API, and 30 passing tests.
