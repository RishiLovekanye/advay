"""Document ingestion with frontmatter metadata parsing and SHA-256 tracking."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from advay.knowledge.chunking import chunk_markdown_document
from advay.knowledge.index_manager import TfidfCosineIndex
from advay.knowledge.schema import KnowledgeChunk, KnowledgeDocument

_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n(.*)$", re.DOTALL)


def _parse_frontmatter(text: str, default_id: str) -> tuple[dict[str, str], str]:
    match = _FRONTMATTER_RE.match(text)
    if match is None:
        return {"document_id": default_id}, text
    raw_meta, body = match.group(1), match.group(2)
    meta: dict[str, str] = {"document_id": default_id}
    for line in raw_meta.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        cleaned_key = key.strip().lower()
        cleaned_val = value.strip().strip('"').strip("'")
        if cleaned_key and cleaned_val:
            meta[cleaned_key] = cleaned_val
    return meta, body


def ingest_knowledge_directory(
    raw_dir: Path,
    index_dir: Path,
    exclude_names: tuple[str, ...] = ("README.md",),
) -> TfidfCosineIndex:
    """Ingest reviewed markdown/text files into a safe JSON-backed TF-IDF index."""
    all_chunks: list[KnowledgeChunk] = []
    if raw_dir.is_dir():
        for path in sorted(raw_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in (".md", ".txt"):
                continue
            if path.name in exclude_names:
                continue
            raw_bytes = path.read_bytes()
            sha = hashlib.sha256(raw_bytes).hexdigest()
            text = raw_bytes.decode("utf-8", errors="replace")
            meta, body = _parse_frontmatter(text, default_id=path.stem)
            doc = KnowledgeDocument(
                document_id=meta.get("document_id", path.stem),
                source_name=meta.get("source_name", path.stem.replace("_", " ").title()),
                source_url=meta.get("source_url"),
                local_path=str(path.relative_to(raw_dir)),
                publisher=meta.get("publisher", "local_unverified"),
                publication_date=meta.get("publication_date"),
                review_date=meta.get("review_date"),
                document_version=meta.get("document_version", "1.0.0"),
                topic=meta.get("topic", "general"),
                license=meta.get("license", "unverified"),
                content_sha256=sha,
            )
            all_chunks.extend(chunk_markdown_document(doc, body))
    index = TfidfCosineIndex(all_chunks)
    index.save(index_dir)
    return index
