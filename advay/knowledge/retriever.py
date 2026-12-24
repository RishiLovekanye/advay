"""Safe citation builder and prompt-injection-filtered knowledge retriever."""

from __future__ import annotations

from pathlib import Path

from advay.knowledge.index_manager import TfidfCosineIndex, VectorIndex
from advay.knowledge.ingestion import ingest_knowledge_directory
from advay.knowledge.schema import Citation, RetrievedChunk
from advay.safety.response_guard import detect_prompt_injection


def build_citations(results: list[RetrievedChunk]) -> list[Citation]:
    """Convert retrieved chunks into traceable document/section citations."""
    citations: list[Citation] = []
    for item in results:
        snippet = item.chunk.content.replace("\n", " ").strip()
        if len(snippet) > 317:
            snippet = snippet[:314].rstrip() + "..."
        citations.append(
            Citation(
                document_id=item.chunk.document_id,
                chunk_id=item.chunk.chunk_id,
                source_name=item.chunk.source_name,
                source_url=item.chunk.source_url,
                publisher=item.chunk.publisher,
                section=item.chunk.section,
                review_date=item.chunk.review_date,
                license=item.chunk.license,
                relevance_score=item.score,
                snippet=snippet,
            )
        )
    return citations


class KnowledgeRetriever:
    """Retrieves source-grounded passages and filters prompt-injection attempts."""

    def __init__(self, index: VectorIndex, knowledge_version: str = "local-v1") -> None:
        self.index = index
        self.knowledge_version = knowledge_version

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        min_score: float = 0.08,
    ) -> tuple[list[RetrievedChunk], list[Citation], list[str]]:
        """Return safe chunks, traceable citations, and any filtered-injection flags."""
        raw_hits = self.index.search(query, top_k=top_k, min_score=min_score)
        safe_hits: list[RetrievedChunk] = []
        flags: list[str] = []
        for hit in raw_hits:
            inj = detect_prompt_injection(hit.chunk.content)
            if inj:
                flags.append(f"retrieved_chunk_filtered:{hit.chunk.chunk_id}")
                continue
            safe_hits.append(hit)
        return safe_hits, build_citations(safe_hits), flags

    @classmethod
    def from_directories(
        cls,
        raw_dir: Path = Path("knowledge_base/raw"),
        index_dir: Path = Path("knowledge_base/indexes"),
    ) -> KnowledgeRetriever:
        """Load persisted JSON index, or ingest raw reviewed docs on startup if absent."""
        chunks_file = index_dir / "chunks.json"
        if chunks_file.is_file():
            index = TfidfCosineIndex.load(index_dir)
        else:
            index = ingest_knowledge_directory(raw_dir=raw_dir, index_dir=index_dir)
        version = f"{index.backend_name}:{len(index.chunks)}-chunks"
        return cls(index=index, knowledge_version=version)
