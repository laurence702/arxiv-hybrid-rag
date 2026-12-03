"""Second-stage rerankers: local cross-encoder and optional Cohere Rerank API."""

from __future__ import annotations

import json
import os
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from arxiv_rag.models import SearchResult

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

DEFAULT_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_COHERE_MODEL = "rerank-v3.5"
COHERE_RERANK_URL = "https://api.cohere.com/v2/rerank"
PairScorer = Callable[[list[tuple[str, str]]], Sequence[float]]


def get_cohere_api_key(env_path: Path | None = None) -> str | None:
    """Return COHERE_API_KEY from environment or a local .env file, if present."""
    key = os.environ.get("COHERE_API_KEY", "").strip()
    if key:
        return key
    candidate = env_path or Path(__file__).resolve().parent.parent / ".env"
    if not candidate.is_file():
        return None
    for line in candidate.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        k, v = stripped.split("=", 1)
        if k.strip() == "COHERE_API_KEY":
            val = v.strip().strip('"').strip("'")
            return val or None
    return None


class CohereReranker:
    """Production second-stage reranker using Cohere's Rerank API."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_COHERE_MODEL,
        timeout: float = 15.0,
    ):
        self.api_key = api_key or get_cohere_api_key()
        if not self.api_key:
            raise ValueError("COHERE_API_KEY is required for CohereReranker")
        self.model = model
        self.timeout = timeout

    def rerank(
        self, query: str, candidates: Sequence[SearchResult], top_k: int = 5
    ) -> list[SearchResult]:
        if not candidates or top_k <= 0:
            return []

        docs = [
            cand.document.full_text if cand.document is not None else cand.doc_id
            for cand in candidates
        ]
        payload = json.dumps(
            {
                "model": self.model,
                "query": query,
                "documents": docs,
                "top_n": min(top_k, len(docs)),
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            COHERE_RERANK_URL,
            data=payload,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))

        reranked: list[SearchResult] = []
        for rank, item in enumerate(body.get("results", [])[:top_k], start=1):
            cand = candidates[item["index"]]
            reranked.append(
                SearchResult(
                    doc_id=cand.doc_id,
                    score=float(item["relevance_score"]),
                    rank=rank,
                    document=cand.document,
                    metadata={
                        **cand.metadata,
                        "reranked": True,
                        "pre_rerank_rank": cand.rank,
                        "reranker": self.model,
                    },
                )
            )
        return reranked


class CrossEncoderReranker:
    """Second-stage semantic cross-encoder reranker.

    Scores (query, document) pairs using a pretrained cross-encoder model
    (default: ``cross-encoder/ms-marco-MiniLM-L-6-v2``) loaded lazily on first
    real use, or an injected ``scorer`` callable for offline/deterministic tests.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        scorer: PairScorer | None = None,
    ):
        self.model_name = model_name
        self._scorer = scorer
        self._model: CrossEncoder | None = None

    def _get_scorer(self) -> PairScorer:
        if self._scorer is not None:
            return self._scorer
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        return self._model.predict

    def score_pair(self, query: str, candidate: SearchResult) -> float:
        if candidate.document is None:
            return candidate.score
        scorer = self._get_scorer()
        scores = scorer([(query, candidate.document.full_text)])
        return float(scores[0])

    def rerank(
        self, query: str, candidates: Sequence[SearchResult], top_k: int = 5
    ) -> list[SearchResult]:
        if not candidates or top_k <= 0:
            return []

        doc_indices: list[int] = []
        pairs: list[tuple[str, str]] = []
        for idx, cand in enumerate(candidates):
            if cand.document is not None:
                doc_indices.append(idx)
                pairs.append((query, cand.document.full_text))

        scores_by_idx: dict[int, float] = {}
        if pairs:
            scorer = self._get_scorer()
            predicted = scorer(pairs)
            for idx, raw_score in zip(doc_indices, predicted, strict=True):
                scores_by_idx[idx] = float(raw_score)

        scored = [(cand, scores_by_idx.get(idx, cand.score)) for idx, cand in enumerate(candidates)]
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
