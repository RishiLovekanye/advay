# ADVAY Design System Rules

This document captures the UI design-system conventions, tokens, component structure, styling approach, and asset rules for integrating Figma designs or building new frontend screens for **ADVAY Conversational Health Intelligence 2.0**.

## 1. Token Definitions

All visual tokens are declared as CSS custom properties in `:root` inside [advay/api/static/styles.css](file:///C:/Users/mahad/.gemini/antigravity/scratch/advay/advay/api/static/styles.css#L1-L26). There is no Tailwind config or CSS-in-JS theme file.

| Token | Value | Role |
|---|---|---|
| `--navy-950` | `#0b1c33` | Top informational disclaimer bar background |
| `--navy-900` | `#0f2544` | Primary brand mark, primary buttons, user message bubble, headings |
| `--navy-800` | `#1b3861` | Primary button hover state |
| `--blue-600` | `#2f558c` | Focus-visible outlines, subtle active accents, safety badge text |
| `--blue-100` | `#e8eef6` | Active navigation item fill, selected feedback state |
| `--blue-50` | `#f3f6fa` | Table headers, disclosure drawers, model cards, secondary fills |
| `--bg` | `#f6f8fb` | Page/canvas background |
| `--surface` | `#ffffff` | Cards, sidebar, header, assistant message card |
| `--border` | `#d5dfec` | Default 1px structural divider |
| `--border-strong` | `#b9c8dc` | Input, select, textarea, outline button borders |
| `--text` | `#0f1e33` | Primary body text |
| `--text-muted` | `#4b5e76` | Secondary descriptions, hints, timestamps |
| `--ok-bg` / `--ok-text` | `#eef6f0` / `#1b5e34` | Service online badge and success messages |
| `--warn-bg` / `--warn-border` / `--warn-text` | `#fff8eb` / `#d89b2b` / `#614100` | Data-quality flags, historical/other-person badges |
| `--danger-bg` / `--danger-border` / `--danger-text` | `#fef2f2` / `#b91c1c` / `#7f1d1d` | Emergency escalation cards and auth/API errors |
| `--radius` / `--radius-sm` | `10px` / `6px` | Cards vs. buttons/inputs/disclosures |

### Typography
- Editorial display headings (`h1`, empty-state `h2`, brand monogram): `Georgia, "Times New Roman", serif`
- UI body, navigation, tables, controls: `"Segoe UI", system-ui, -apple-system, Roboto, sans-serif`
- Keep line height at `1.5`, minimum interactive target height `44px`, and clear `:focus-visible` `3px solid var(--blue-600)` outline with `2px` offset.

## 2. Component Library & Layout Patterns

ADVAY uses zero-dependency semantic HTML + vanilla ES6 DOM helpers (no React/Vue/MUI/Chakra build step). Key UI patterns in [advay/api/static/index.html](file:///C:/Users/mahad/.gemini/antigravity/scratch/advay/advay/api/static/index.html) and [advay/api/static/app.js](file:///C:/Users/mahad/.gemini/antigravity/scratch/advay/advay/api/static/app.js):

- **App Shell (`.app-shell`)**: Fixed `270px` left `.sidebar` + fluid `.main-area`, collapsing cleanly to a single column below `860px`.
- **Buttons**: `.btn-navy` (primary action), `.btn-outline` (secondary action), `.btn-ghost` (low-emphasis clear/rename/delete), `.btn-feedback` (message rating toggles), `.starter-chip` (prompt suggestions).
- **Conversation Messages**: `.msg-user` (navy bubble), `.msg-assistant` (white bordered card), `.msg-assistant.is-emergency` (high-contrast red emergency escalation state).
- **Symptom Status Badges**: `.sym-badge` (present), `.sym-badge.is-denied` (struck-through muted), `.sym-badge.is-other` (historical/other-person amber).
- **Disclosures (`<details class="disclosure">`)**: Collapsible drawers for uncalibrated ML association scores (rendered via native `<meter class="score-meter">`) and traceable RAG citations.
- **Transparency Table (`.data-table`)**: Scroll-wrapped `.table-wrap` displaying verified metrics and dataset caveats.
- **Protected Research Tabs (`role="tablist"`)**: Preserves `ADVAY ACUITY`, `ADVAY DETERIORATION`, and `Loaded Bundles` separated from the public chat UI.

**Rule**: Never render untrusted API/LLM text with `innerHTML`. Construct all dynamic DOM nodes via `el()` (`document.createElement` + `textContent`).

## 3. Frameworks & Libraries

- **Frontend runtime**: Native HTML5, CSS3, ES6 JavaScript served directly by FastAPI `StaticFiles` at `/static` (`advay/api/static/`).
- **Backend & API**: Python 3.12, FastAPI, Uvicorn, Pydantic v2, SQLite (`sqlite3`), `httpx`.
- **ML & NLP**: Scikit-learn, NumPy, Pandas, Joblib (research/ML artifacts only; never used for knowledge indexes).
- **No bundler**: Zero Node/npm/webpack requirement for local execution or deployment. Separate Vercel static deployment is pre-configured via `frontend/vercel.json`.

## 4. Asset Management & CSP Compliance

- Inline SVG favicon is embedded via `data:image/svg+xml` in `index.html` (prevents `/favicon.ico` 404s).
- Strict `Content-Security-Policy` set in [advay/api/app.py](file:///C:/Users/mahad/.gemini/antigravity/scratch/advay/advay/api/app.py): `default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; connect-src 'self'`.
- Do NOT introduce inline `<script>`, inline `<style>`, inline `style=""` attributes, or external CDN image/font loads without intentionally updating the CSP header and reviewing privacy implications.

## 5. Icon System & Aesthetic Guardrails

- Brand mark uses a typographic serif monogram (`A` in `.brand-mark` navy square) — **no generic robot avatar**.
- Prefer clear text labels and minimal geometric CSS/inline SVG marks over heavy icon packs.
- Never display fake confidence rings, misleading "99% diagnosis" gauges, glassmorphism blur layers, or neon gradients. All ML score bars must use explicit "uncalibrated — NOT disease probability" labels.

## 6. Styling Approach & Accessibility Checklist

- Plain semantic CSS with mobile breakpoints at `860px` (shell) and `960px` (workbench panel grid).
- Required accessibility invariants:
  - `.skip-link` pointing to `#main-content`
  - Explicit `aria-label` / `aria-labelledby`, `role="log"` + `aria-live="polite"` on chat stream, `aria-current="page"` on active nav item
  - Keyboard support (`Enter` submits chat, `Shift+Enter` inserts newline, `<details>` toggleable with keyboard)
  - Screen-reader-only `.sr-only` labels for form controls without visible label text.

## 7. Project Structure (UI & Integration)

```text
advay/
├── api/
│   ├── app.py               # FastAPI factory, security headers, CORS, protected /experimental/*
│   ├── __main__.py          # Local server launcher
│   ├── loader.py            # SHA-256 verified ACUITY/DETERIORATION bundle loader
│   ├── rate_limit.py        # Sliding-window IP & session rate limiter
│   ├── routes/chat.py       # /api/v1 sessions, chat, SSE POST stream, feedback, health
│   └── static/
│       ├── index.html       # 4-view editorial UI shell
│       ├── styles.css       # Design tokens, layout, components
│       └── app.js           # Safe DOM client, SSE parser, per-session token storage
├── conversation/            # Session models, prompts, replaceable Gemini/OpenAI httpx adapters
├── conversation_store/      # Parameterized SQLite session/feedback store (hashed owner tokens)
├── intelligence/            # Hybrid orchestrator (safety -> NLP -> ML -> RAG -> LLM -> guard)
├── knowledge/               # Heading chunker, zero-pickle JSON TF-IDF index, citation builder
├── ml/                      # Symptom & text classifiers, grouped splits, inference registry
├── nlp/                     # symptomssingle parser, canonical vocabulary, assertion extractor
└── safety/                  # Emergency detector, response guard, PII redaction, interfaces
```
