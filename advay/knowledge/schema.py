"""Typed metadata and citation contracts for ADVAY medical knowledge retrieval."""

from __future__ import annotations

from pydantic import BaseModel, Field


class KnowledgeDocument(BaseModel):
    """Source-tracked document metadata required before ingestion."""

    document_id: str
    source_name: str
    source_url: str | None = None
    local_path: str | None = None
    publisher: str
    publication_date: str | None = None
    review_date: str | None = None
    document_version: str = "1.0.0"
    topic: str = "general"
    license: str = "unverified"
    content_sha256: str


class KnowledgeChunk(BaseModel):
    """Indexed passage preserving full source provenance."""

    chunk_id: str
    document_id: str
    source_name: str
    source_url: str | None = None
    publisher: str
    publication_date: str | None = None
    review_date: str | None = None
    document_version: str
    topic: str
    license: str
    section: str = "Overview"
    content: str


class RetrievedChunk(BaseModel):
    """Ranked chunk returned from a VectorIndex query."""

    chunk: KnowledgeChunk
    score: float
    retrieval_backend: str


class Citation(BaseModel):
    """Traceable reference pointing to a specific indexed document and section."""

    document_id: str
    chunk_id: str
    source_name: str
    source_url: str | None = None
    publisher: str
    section: str
    review_date: str | None = None
    license: str
    relevance_score: float
    snippet: str = Field(..., max_length=320)
