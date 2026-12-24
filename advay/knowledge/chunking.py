"""Heading-aware chunking for reviewed markdown and text knowledge sources."""

from __future__ import annotations

import hashlib
import re

from advay.knowledge.schema import KnowledgeChunk, KnowledgeDocument

_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")


def _split_paragraphs_with_overlap(
    text: str, chunk_chars: int, overlap_chars: int
) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_chars:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_chars)
        if end < len(cleaned):
            break_at = cleaned.rfind("\n\n", start + chunk_chars // 2, end)
            if break_at == -1:
                break_at = cleaned.rfind(". ", start + chunk_chars // 2, end)
                if break_at != -1:
                    break_at += 1
            if break_at != -1:
                end = break_at
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(cleaned):
            break
        start = max(start + 1, end - overlap_chars)
    return chunks


def chunk_markdown_document(
    document: KnowledgeDocument,
    body_text: str,
    chunk_chars: int = 700,
    overlap_chars: int = 120,
) -> list[KnowledgeChunk]:
    """Split a markdown document into provenance-tagged chunks by heading."""
    sections: list[tuple[str, list[str]]] = []
    current_section = "Overview"
    current_lines: list[str] = []

    for line in body_text.splitlines():
        match = _HEADING_RE.match(line)
        if match:
            if current_lines:
                sections.append((current_section, current_lines))
                current_lines = []
            current_section = match.group(2).strip()
        else:
            current_lines.append(line)

    if current_lines:
        sections.append((current_section, current_lines))

    chunks: list[KnowledgeChunk] = []
    idx = 0
    for section_title, lines in sections:
        section_text = "\n".join(lines).strip()
        for piece in _split_paragraphs_with_overlap(section_text, chunk_chars, overlap_chars):
            digest = hashlib.sha256(
                f"{document.document_id}:{idx}:{piece[:64]}".encode()
            ).hexdigest()[:10]
            chunks.append(
                KnowledgeChunk(
                    chunk_id=f"{document.document_id}#{idx:03d}-{digest}",
                    document_id=document.document_id,
                    source_name=document.source_name,
                    source_url=document.source_url,
                    publisher=document.publisher,
                    publication_date=document.publication_date,
                    review_date=document.review_date,
                    document_version=document.document_version,
                    topic=document.topic,
                    license=document.license,
                    section=section_title,
                    content=piece,
                )
            )
            idx += 1
    return chunks
