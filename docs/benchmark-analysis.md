# Benchmark analysis

Source: `docs/benchmarks.md`, run `bench-20261203-065530` (18 real abstracts, 23 queries).

## Raw numbers

| Variant | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---|---|---|---|
| BM25 | 0.783 | 0.913 | 1.000 | 0.862 |
| Dense (hashed n-gram) | 0.522 | 0.870 | 0.913 | 0.685 |
| RRF (BM25 + dense) | 0.826 | 0.957 | 0.957 | 0.884 |
| RRF + cross-encoder | 0.913 | 0.957 | 1.000 | 0.936 |

Latency (synthetic documents, p50 per query): 1,000 documents 69.59 ms, 5,000 documents 71.48 ms.

## What is and is not impressive

* **Real:** fusion improves first-hit accuracy over either first-stage retriever alone (Recall@1
  0.826 against 0.783 and 0.522), and the semantic cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`)
  improves it further to 0.913 Recall@1, 1.000 Recall@5, and 0.936 MRR.
* **Real tradeoff:** neural reranking over top-10 candidates dominates CPU query latency (~70 ms p50
  at 1,000–5,000 synthetic docs, vs ~3 ms with the prior heuristic).
* **Not impressive:** the sample size. One query is 4.3 points. The margin between RRF + cross-encoder
  and RRF alone on Recall@1 is two queries (21 against 19 of 23).
* **Not shown:** that dense retrieval helps on its own. The first-stage vector retriever is still
  hashed text (ADR 0001), not a learned bi-encoder.
* **Not measured:** memory, and answer quality. Answers are extractive.

## For a public post

Lead with the four-stage ablation table and the CPU latency tradeoff of adding the cross-encoder.
State the sample size. Do not call the first-stage vector retriever semantic, and do not quote
latency without saying the documents are synthetic.
