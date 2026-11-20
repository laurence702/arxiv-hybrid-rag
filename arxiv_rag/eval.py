"""Evaluation harness for benchmark retrieval metrics: Recall@k and MRR."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

from arxiv_rag.models import EvaluationMetrics, SearchResult


class RetrieverProtocol(Protocol):
    def retrieve(self, query: str, top_k: int = 5) -> list[SearchResult]:
        ...


class RetrievalEvaluator:
    """Computes Recall@k and Mean Reciprocal Rank (MRR) across test queries."""

    def __init__(self, benchmark_queries: Sequence[dict[str, Any]]):
        self.benchmark_queries = list(benchmark_queries)

    def evaluate(self, retriever: RetrieverProtocol, top_k: int = 5) -> EvaluationMetrics:
        if not self.benchmark_queries:
            return EvaluationMetrics(0.0, 0.0, 0.0, 0.0, 0)

        r1_hits = 0
        r3_hits = 0
        r5_hits = 0
        reciprocal_ranks: list[float] = []

        for item in self.benchmark_queries:
            query = item["query"]
            relevant = set(item["relevant_doc_ids"])

            results = retriever.retrieve(query, top_k=max(top_k, 5))
            retrieved_ids = [r.doc_id for r in results]

            # Recall@1
            if any(doc_id in relevant for doc_id in retrieved_ids[:1]):
                r1_hits += 1

            # Recall@3
            if any(doc_id in relevant for doc_id in retrieved_ids[:3]):
                r3_hits += 1

            # Recall@5
            if any(doc_id in relevant for doc_id in retrieved_ids[:5]):
                r5_hits += 1

            # Reciprocal Rank: 1 / rank of first relevant result
            rr = 0.0
            for rank, doc_id in enumerate(retrieved_ids, start=1):
                if doc_id in relevant:
                    rr = 1.0 / rank
                    break
            reciprocal_ranks.append(rr)

        n = len(self.benchmark_queries)
        return EvaluationMetrics(
            recall_at_1=r1_hits / n,
            recall_at_3=r3_hits / n,
            recall_at_5=r5_hits / n,
            mrr=sum(reciprocal_ranks) / n if n > 0 else 0.0,
            queries_evaluated=n,
        )
