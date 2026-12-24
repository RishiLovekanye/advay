# Reviewed Medical Knowledge Base — Ingestion Guide

Place only **verified, license-compatible, expert-reviewed** markdown (`.md`) or text (`.txt`) documents in this directory.

ADVAY intentionally does **not** ship fabricated clinical articles or unverified scraped web pages.

## Recommended Official Sources (Verify License & Reuse Terms First)
- **WHO** — Health topics and public-health guidance
- **MedlinePlus** — Patient-oriented health information (National Library of Medicine)
- **NHS** — Health conditions and care guidance
- **CDC** — Disease and prevention information

## Required Frontmatter Format
Each file should begin with YAML-style metadata:

```markdown
---
document_id: who-example-topic-2025
source_name: Exact Page or Document Title
source_url: https://official-publisher.example/exact-page
publisher: World Health Organization
publication_date: 2025-01-15
review_date: 2026-01-15
document_version: 1.0.0
topic: topic_slug
license: CC-BY-NC-SA-3.0-IGO
---
```

Rebuild the local JSON-backed TF-IDF index via:
```powershell
.\.venv\Scripts\python.exe -c "from pathlib import Path; from advay.knowledge import ingest_knowledge_directory; ingest_knowledge_directory(Path('knowledge_base/raw'), Path('knowledge_base/indexes'))"
```
