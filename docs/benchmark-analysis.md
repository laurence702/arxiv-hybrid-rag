# Benchmark analysis

Source: `docs/benchmarks.md`, run `bench-20261120-104715` (18 real abstracts, 23 queries).

## Raw numbers

| Variant | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---|---|---|---|
| BM25 | 0.783 | 0.913 | 1.000 | 0.862 |
| Dense (hashed n-gram) | 0.522 | 0.870 | 0.913 | 0.685 |
| RRF (BM25 + dense) | 0.826 | 0.957 | 0.957 | 0.884 |
| RRF + heuristic rerank | 0.739 | 0.957 | 0.957 | 0.833 |

Latency (synthetic documents, p50 per query): 1,000 documents 2.95 ms, 5,000 documents 14.10 ms.

## What is and is not impressive

* **Real:** fusion improves first-hit accuracy over either retriever alone (Recall@1 0.826
  against 0.783 and 0.522), and the ablation separates the stages.
* **Real:** the heuristic reranker lowers Recall@1 and MRR on this set. Reporting that is the
  more useful result.
* **Not impressive:** the sample. One query is 4.3 points. BM25 alone has the best Recall@5.
  The margin between RRF and BM25 on Recall@1 is one query (19 against 18 of 23).
* **Not shown:** that dense retrieval helps. The vector stage is hashed text, not a learned
  model, so this benchmark says nothing about neural retrievers.
* **Not measured:** memory, and answer quality. Answers are extractive.

## For a public post

Lead with the ablation table and the reranker result. State the sample size. Do not call the
vector stage semantic or the reranker a cross-encoder. Do not quote latency without saying the
documents are synthetic.
