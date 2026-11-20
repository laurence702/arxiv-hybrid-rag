"""Ablation and scale benchmark for the hybrid retrieval pipeline.

Part 1 compares BM25, dense, RRF and RRF plus rerank on the curated benchmark
queries. Part 2 measures index build time and query latency on synthetic
corpora built by resampling the vocabulary of the real corpus.
"""

from __future__ import annotations

import argparse
import datetime as dt
import platform
import random
import statistics
import time

from arxiv_rag.dataset import load_benchmarks, load_corpus
from arxiv_rag.eval import RetrievalEvaluator
from arxiv_rag.models import Document
from arxiv_rag.pipeline import HybridRAGPipeline
from arxiv_rag.rrf import reciprocal_rank_fusion


class RRFOnly:
    def __init__(self, pipeline: HybridRAGPipeline):
        self.p = pipeline

    def retrieve(self, query: str, top_k: int = 5):
        k = max(top_k * 2, 10)
        lists = [self.p.bm25.retrieve(query, top_k=k), self.p.dense.retrieve(query, top_k=k)]
        return reciprocal_rank_fusion(lists, k=self.p.rrf_k, top_k=top_k)


def synthetic_corpus(base: list[Document], n: int, seed: int = 7) -> list[Document]:
    rng = random.Random(seed)
    vocab = sorted({w for d in base for w in d.full_text.split()})
    docs = list(base)
    for i in range(len(base), n):
        words = " ".join(rng.choices(vocab, k=60))
        docs.append(Document(doc_id=f"synthetic:{i}", title=" ".join(rng.choices(vocab, k=6)), abstract=words))
    return docs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[8, 1000, 5000])
    args = ap.parse_args()

    print(f"run_id: bench-{dt.datetime.now().strftime('%Y%m%d-%H%M%S')}")
    print(f"python {platform.python_version()} | {platform.machine()} | {platform.system()}")

    base = load_corpus()
    queries = load_benchmarks()
    pipe = HybridRAGPipeline(base)
    ev = RetrievalEvaluator(queries)
    print(f"\n[ablation] corpus={len(base)} docs, queries={len(queries)}")
    print("variant              R@1    R@3    R@5    MRR")
    for name, r in [("bm25", pipe.bm25), ("dense", pipe.dense), ("rrf", RRFOnly(pipe)), ("rrf+rerank", pipe)]:
        m = ev.evaluate(r, top_k=5)
        print(f"{name:<18} {m.recall_at_1:6.3f} {m.recall_at_3:6.3f} {m.recall_at_5:6.3f} {m.mrr:6.3f}")

    print(f"\n[scale] synthetic corpora, {len(queries)} queries x 5 repeats, hybrid pipeline")
    print("docs     build_s   p50_ms   p95_ms")
    for n in args.sizes:
        docs = synthetic_corpus(base, n)
        t0 = time.perf_counter()
        p = HybridRAGPipeline(docs)
        build = time.perf_counter() - t0
        lat = []
        for _ in range(5):
            for q in queries:
                t = time.perf_counter()
                p.retrieve(q["query"], top_k=5)
                lat.append((time.perf_counter() - t) * 1000)
        lat.sort()
        print(f"{n:<8} {build:7.2f} {statistics.median(lat):8.2f} {lat[int(len(lat) * 0.95) - 1]:8.2f}")


if __name__ == "__main__":
    main()
