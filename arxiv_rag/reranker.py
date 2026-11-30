"""Keyword-heuristic second-stage reranker for fused candidates (ADR 0003)."""

from __future__ import annotations

import re
from collections.abc import Sequence

from arxiv_rag.bm25 import tokenize
from arxiv_rag.models import SearchResult


class CrossEncoderReranker:
    """Heuristic second-stage reranker; not a neural cross-encoder.

    Rescores each fused candidate from its RRF score plus title and abstract
    token overlap and an exact-phrase bonus. The class keeps its historical
    name as the extension point for a real cross-encoder (ADR 0003).
    """

    def __init__(self, title_weight: float = 2.0, exact_phrase_weight: float = 3.0):
        self.title_weight = title_weight
        self.exact_phrase_weight = exact_phrase_weight

    def score_pair(self, query: str, candidate: SearchResult) -> float:
        if candidate.document is None:
            return candidate.score

        doc = candidate.document
        q_tokens = tokenize(query)
        if not q_tokens:
            return candidate.score

        # 1. Base RRF signal
        score = candidate.score * 10.0

        # 2. Token overlap in Title and Abstract
        title_tokens = set(tokenize(doc.title))
        abstract_tokens = set(tokenize(doc.abstract))

        title_overlap = sum(1 for t in q_tokens if t in title_tokens)
        abstract_overlap = sum(1 for t in q_tokens if t in abstract_tokens)

        score += (title_overlap / len(q_tokens)) * self.title_weight
        score += (abstract_overlap / len(q_tokens)) * 1.5

        # 3. Exact phrase match bonus
        clean_q = re.sub(r"\s+", " ", query.lower().strip())
        if clean_q and clean_q in doc.title.lower():
            score += self.exact_phrase_weight
        elif clean_q and clean_q in doc.abstract.lower():
            score += self.exact_phrase_weight * 0.5

        return score

    def rerank(
        self, query: str, candidates: Sequence[SearchResult], top_k: int = 5
    ) -> list[SearchResult]:
        scored: list[tuple[SearchResult, float]] = []
        for cand in candidates:
            s = self.score_pair(query, cand)
            scored.append((cand, s))

        scored.sort(key=lambda item: item[1], reverse=True)

        reranked: list[SearchResult] = []
        for rank, (cand, s) in enumerate(scored[:top_k], start=1):
            reranked.append(
                SearchResult(
                    doc_id=cand.doc_id,
                    score=s,
                    rank=rank,
                    document=cand.document,
                    metadata={**cand.metadata, "reranked": True, "pre_rerank_rank": cand.rank},
                )
            )
        return reranked
