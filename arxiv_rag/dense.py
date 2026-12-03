"""Hashed word and 3-gram vector retriever (not a learned embedding; ADR 0001)."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np

from arxiv_rag.bm25 import tokenize
from arxiv_rag.models import Document, SearchResult


class DenseEmbeddingModel:
    """Deterministic hashed-feature vector generator.

    Hashes words and character 3-grams into a fixed-size vector, so partial
    word overlap still scores without a model download. It matches surface
    forms, not meaning (ADR 0001).
    """

    def __init__(self, dim: int = 128):
        self.dim = dim

    def embed_text(self, text: str) -> np.ndarray:
        tokens = tokenize(text)
        if not tokens:
            return np.zeros(self.dim, dtype=np.float32)

        vec = np.zeros(self.dim, dtype=np.float32)
        for token in tokens:
            # Word-level hashed projection
            h_val = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16)
            idx = h_val % self.dim
            sign = 1.0 if ((h_val >> 8) & 1) == 1 else -1.0
            vec[idx] += sign

            # Character 3-gram subword projections for morphology
            padded = f"<{token}>"
            for i in range(len(padded) - 2):
                ngram = padded[i : i + 3]
                h_ng = int(hashlib.sha256(ngram.encode("utf-8")).hexdigest(), 16)
                idx_ng = h_ng % self.dim
                sign_ng = 1.0 if ((h_ng >> 8) & 1) == 1 else -1.0
                vec[idx_ng] += 0.5 * sign_ng

        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec


class DenseRetriever:
    """Cosine-similarity search over hashed document vectors."""

    def __init__(self, documents: Sequence[Document], dim: int = 128):
        self.documents = list(documents)
        self.encoder = DenseEmbeddingModel(dim=dim)
        self.doc_vectors: np.ndarray = np.empty((0, dim), dtype=np.float32)
        self._build_index()

    def _build_index(self) -> None:
        if not self.documents:
            return
        vectors = [self.encoder.embed_text(d.full_text) for d in self.documents]
        self.doc_vectors = np.vstack(vectors)

    def retrieve(self, query: str, top_k: int = 5) -> list[SearchResult]:
        if len(self.documents) == 0:
            return []

        q_vec = self.encoder.embed_text(query)
        # Cosine similarity (vectors are L2-normalized)
        scores = np.dot(self.doc_vectors, q_vec)

        ranked_indices = np.argsort(-scores)[:top_k]

        results: list[SearchResult] = []
        for rank, idx in enumerate(ranked_indices, start=1):
            results.append(
                SearchResult(
                    doc_id=self.documents[idx].doc_id,
                    score=float(scores[idx]),
                    rank=rank,
                    document=self.documents[idx],
                    metadata={"retriever": "dense"},
                )
            )
        return results
