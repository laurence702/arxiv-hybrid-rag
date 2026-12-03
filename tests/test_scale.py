"""Scale and latency regression checks on a synthetic corpus."""

import statistics
import time

import pytest

from arxiv_rag.dataset import load_benchmarks, load_corpus
from arxiv_rag.pipeline import HybridRAGPipeline
from scripts.benchmark import synthetic_corpus

P50_BUDGET_MS = 50.0


def _deterministic_scorer(pairs: list[tuple[str, str]]) -> list[float]:
    return [float(len(pairs) - i) for i in range(len(pairs))]


@pytest.mark.slow
def test_p50_query_latency_within_budget_at_1000_documents():
    docs = synthetic_corpus(load_corpus(), 1000)
    pipeline = HybridRAGPipeline(docs, reranker_scorer=_deterministic_scorer)
    latencies = []
    for q in load_benchmarks():
        start = time.perf_counter()
        pipeline.retrieve(q["query"], top_k=5)
        latencies.append((time.perf_counter() - start) * 1000)
    assert statistics.median(latencies) < P50_BUDGET_MS


def test_synthetic_corpus_is_deterministic_and_keeps_real_documents_first():
    base = load_corpus()
    a, b = synthetic_corpus(base, 50), synthetic_corpus(base, 50)
    assert [d.abstract for d in a] == [d.abstract for d in b]
    assert [d.doc_id for d in a[: len(base)]] == [d.doc_id for d in base]
