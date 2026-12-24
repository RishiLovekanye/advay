# ADVAY — Conversational Health Intelligence 2.0 & ML Research Engine

> **Informational Research Prototype — Not for Clinical Use**
>
> ADVAY is an experimental hybrid AI research prototype combining independently trained machine learning models, deterministic NLP symptom extraction, a replaceable hosted LLM API adapter, source-tracked retrieval (RAG), and independent emergency safety screening. It is **not** a medical device, does not diagnose conditions, and requires explicit human oversight.

## Core Architectural Principle

**The LLM is not the medical intelligence engine.**
- The LLM cannot invent ML predictions or override emergency safety rules.
- ML models cannot independently issue medical advice; conversational candidate scores are **uncalibrated dataset association scores**, never disease probabilities.
- Knowledge retrieval only cites reviewed local documents (`knowledge_base/raw/`) and explicitly discloses insufficient sources rather than fabricating citations.
- Deterministic emergency safety screening runs first and short-circuits both ML and LLM inference.

## Four Independent Model Families

| System | Dataset & Split | Selected Model | Verified Holdout Metrics | Status |
|---|---|---|---|---|
| **Symptom Classifier** | `Diseases_and_Symptoms_dataset.csv` (96,088 rows, 230 binary features, 100 classes, vector-hash grouped) | Logistic Regression | Macro F1 `0.8952`, Balanced Acc `0.8977`, Conflict-slice Acc `0.3767` (`n=1,744`) | Uncalibrated research baseline |
| **Text Classifier** | `Symptom2Disease.csv` (1,200 rows, 24 classes, normalized-text grouped) | TF-IDF + Linear SVM | Macro F1 `0.9787`, Balanced Acc `0.9866` | Curated 50 examples/class only |
| **ADVAY ACUITY** | MIMIC-IV-ED Demo / Synthetic dev | Protected API | See `docs/model_cards/` | Bearer `ADVAY_API_TOKEN` required |
| **ADVAY DETERIORATION** | MIMIC-IV Demo / Synthea proxy | Protected API | See `docs/model_cards/` | Proxy outcome; Bearer required |

See [docs/datasets/conversational_datasets_audit.md](docs/datasets/conversational_datasets_audit.md) for full duplicate, conflict-vector, and cross-dataset overlap findings (`100/100` diseases and `229/230` symptoms overlap between Dataset A and `symptomssingle.csv`).

## Security & Authentication Boundaries

- **Public Chat (`/api/v1/*`)**: Uses random **per-session bearer tokens** stored as SHA-256 hashes in SQLite (`advay/conversation_store/repository.py`) and verified with `hmac.compare_digest`. Never exposes `ADVAY_API_TOKEN` to browsers.
- **Protected Research API (`/experimental/*`)**: Continues to require mandatory `ADVAY_API_TOKEN` (`403` if unset, `401` if invalid).
- **LLM API Keys**: Backend environment variables only (`GEMINI_API_KEY`, `OPENAI_API_KEY`). Gemini keys are sent via `x-goog-api-key` header (never query strings). When unset, ADVAY runs honestly in deterministic fallback mode (`status: "completed_without_llm"`).
- **No Raw Data / Binaries in Git**: `.gitignore` excludes `datasets/raw/`, `datasets/processed/`, `knowledge_base/indexes/`, `artifacts_store/`, `*.db`, `ADVAY_DATA/`, `.env`, and `*.zip`.
- **Joblib Trust Boundary**: `.joblib` model files are treated as trusted executable files verified with SHA-256 (and optional HMAC-SHA256 via `ADVAY_ARTIFACT_SIGNING_KEY`). Knowledge indexes use safe JSON only (`chunks.json`), never pickle.

## Setup & Local Execution

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[api,dev]"
```

Run dataset audit and train conversational ML baselines (if raw CSVs are staged in `datasets/raw/`):

```powershell
python scripts/audit_datasets.py
python scripts/train_conversational_ml.py
```

Launch the ADVAY 2.0 web interface (`http://127.0.0.1:8000/`):

```powershell
$env:ADVAY_API_TOKEN = "change-me-local-dev-token"
# Optional: enable hosted LLM synthesis
# $env:GEMINI_API_KEY = "your-key"
python -m advay.api
```

## API Overview

| Method | Endpoint | Auth | Responsibility |
|---|---|---|---|
| `GET` | `/api/v1/health` | Public | Safe status, knowledge version, model registry metadata |
| `POST` | `/api/v1/sessions` | Public | Create isolated session + per-session owner token |
| `GET/PATCH/DELETE` | `/api/v1/sessions/{id}` | Session token | Retrieve, rename, or delete owned session |
| `POST` | `/api/v1/chat` | Session token | Process single turn through safety, NLP, ML, RAG, LLM |
| `POST` | `/api/v1/chat/stream` | Session token | Guarded SSE streaming over POST |
| `POST` | `/api/v1/feedback` | Session token | Submit privacy-redacted response feedback |
| `GET` | `/experimental/models` | `ADVAY_API_TOKEN` | Protected ACUITY & DETERIORATION registry |
| `POST` | `/experimental/predict/{task}` | `ADVAY_API_TOKEN` | Protected ACUITY & DETERIORATION inference |

## Verification & Deployment

```powershell
pytest -v
ruff check advay tests
mypy advay
```

Deployment templates are included in `Dockerfile`, `render.yaml` (backend), and `frontend/vercel.json` (separate static frontend). Design system rules for Figma/UI integration are documented in [docs/architecture/DESIGN_SYSTEM_RULES.md](docs/architecture/DESIGN_SYSTEM_RULES.md).

## Deployment
Production is one FastAPI backend on Render (Docker). The Vercel site is optional and frontend
only; do not deploy the repository root to Vercel.

### Backend (Render)
1. Push this folder, including `artifacts_store/`, to a private Git repository.
2. New > Blueprint > select the repository.
3. Set `ADVAY_API_TOKEN`. Set `DATABASE_URL` to a PostgreSQL connection string to keep
   conversations (without it they are lost on restart). LLM keys are optional.
4. Check `/api/v1/health`.

### Frontend (Vercel, optional)
1. Import the same repository and set **Root Directory** to `frontend`, preset **Other**.
2. Set `ADVAY_API_BASE` to the Render address and deploy.
3. In Render set `ADVAY_CORS_ORIGINS` to the Vercel address (no trailing slash) and redeploy.

After editing `advay/api/static/`, copy `index.html`, `app.js` and `styles.css` into `frontend/`
(a test checks this).
