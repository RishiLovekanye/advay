"""Pluggable VectorIndex protocol and safe JSON-backed TF-IDF cosine backend."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from advay.knowledge.schema import KnowledgeChunk, RetrievedChunk


class VectorIndex(Protocol):
    """Interface allowing TF-IDF, FAISS, or Qdrant backends interchangeably."""

    backend_name: str

    def search(self, query: str, top_k: int = 4, min_score: float = 0.08) -> list[RetrievedChunk]:
        ...


class TfidfCosineIndex:
    """Zero-pickle TF-IDF cosine similarity index persisted as plain JSON metadata.

    Keeps core ADVAY lightweight (no torch/faiss binary required). FAISS and
    Sentence Transformers can be plugged in via the `VectorIndex` protocol.
    """

    backend_name = "tfidf_cosine_local"

    def __init__(self, chunks: list[KnowledgeChunk]) -> None:
        self.chunks = list(chunks)
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix: Any = None
        if self.chunks:
            corpus = [f"{c.source_name} {c.section} {c.topic} {c.content}" for c in self.chunks]
            self._vectorizer = TfidfVectorizer(
                lowercase=True,
                stop_words="english",
                ngram_range=(1, 2),
                sublinear_tf=True,
            )
            self._matrix = self._vectorizer.fit_transform(corpus)

    def search(self, query: str, top_k: int = 4, min_score: float = 0.08) -> list[RetrievedChunk]:
        cleaned = query.strip()
        if not cleaned or not self.chunks or self._vectorizer is None or self._matrix is None:
            return []
        q_vec = self._vectorizer.transform([cleaned])
        sims = np.asarray(cosine_similarity(q_vec, self._matrix)[0], dtype=np.float64)
        order = np.argsort(sims)[::-1][:top_k]
        out: list[RetrievedChunk] = []
        for idx in order:
            score = float(sims[int(idx)])
            if score < min_score:
                continue
            out.append(
                RetrievedChunk(
                    chunk=self.chunks[int(idx)],
                    score=round(score, 4),
                    retrieval_backend=self.backend_name,
                )
            )
        return out

    def save(self, index_dir: Path) -> Path:
        """Persist chunks and index manifest as safe JSON (never pickle/joblib)."""
        index_dir.mkdir(parents=True, exist_ok=True)
        out_file = index_dir / "chunks.json"
        payload = {
            "backend": self.backend_name,
            "knowledge_version": f"chunks-{len(self.chunks)}",
            "chunks": [c.model_dump(mode="json") for c in self.chunks],
        }
        out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_file

    @classmethod
    def load(cls, index_dir: Path) -> TfidfCosineIndex:
        """Load JSON chunks and build the in-memory TF-IDF matrix safely."""
        chunks_file = index_dir / "chunks.json"
        if not chunks_file.is_file():
            return cls([])
        raw = json.loads(chunks_file.read_text(encoding="utf-8"))
        chunks = [KnowledgeChunk.model_validate(item) for item in raw.get("chunks", [])]
        return cls(chunks)
