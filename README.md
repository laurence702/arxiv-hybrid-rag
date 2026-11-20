# arXiv cs.IR Hybrid RAG

A production-grade, citation-grounded Retrieval-Augmented Generation (RAG) system with a two-stage hybrid retrieval architecture evaluated over 18 real arXiv abstracts on neural and sparse retrieval (`cs.IR` and `cs.CL`).

Combines sparse lexical search (BM25Okapi) and dense semantic vector search via Reciprocal Rank Fusion (RRF) and second-stage cross-encoder re-ranking. All generation is citation-grounded with explicit fact attribution.

## Architecture

```
                       [ User Query ]
                             │
              ┌──────────────┴──────────────┐
              ▼                             ▼
       [ BM25 Retriever ]          [ Dense Retriever ]
       (Sparse Lexical)            (Dense Embeddings)
              │                             │
              └──────────────┬──────────────┘
                             ▼
                [ Reciprocal Rank Fusion ]
                  RRF(d) = Σ 1/(k + rank)
                             │
                             ▼
                 [ Cross-Encoder Reranker ]
                 (Exact phrase & title focus)
                             │
                             ▼
                 [ Citation-Grounded LLM ]
                   (Fact-attributed QA)
```

## Features

- **BM25Okapi Lexical Ranker:** Exact keyword search with term frequency saturation ($k_1=1.5$) and document length normalization ($b=0.75$).
- **Dense Vector Search:** Cosine similarity over deterministic hashed word and character 3-gram vectors (128 dimensions). It is an offline stand-in, not a learned neural embedding.
- **Reciprocal Rank Fusion (RRF):** Robust unsupervised fusion combining diverse rankers without score calibration artifacts.
- **Heuristic Reranker:** Second-stage scorer using title overlap, abstract overlap and exact-phrase bonuses. It is not a neural cross-encoder.
- **Evaluation Harness:** Built-in benchmarking calculating `Recall@1`, `Recall@3`, `Recall@5`, and `Mean Reciprocal Rank (MRR)` against ground-truth queries.
- **Offline / Fake LLM & API Interface:** Abstract `LLMClient` protocol with zero-dependency `FakeLLMClient` for offline testing, plus `APILLMClient` reading keys strictly from environment variables.

## Quick Start

```bash
# Fetch the real arXiv corpus (already committed in data/)
# .venv/bin/python scripts/fetch_corpus.py

# Setup environment
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python pytest ruff numpy

# Run the test suite (unit + integration, 100% offline)
make test

# Run retrieval benchmark evaluation (Recall@k, MRR)
make eval

# Ask a citation-grounded query
make ask
```

## Benchmark Evaluation Results

Run `bench-20261120-092552` (`scripts/benchmark.py`, Python 3.15.2, arm64 macOS). Corpus: 18 real arXiv abstracts (`data/corpus.json`, fetched by `scripts/fetch_corpus.py`, ids checked against titles). Queries: 23 hand-written paraphrases in `data/queries.json`, labelled against the abstracts by the repo author (single labeller, no inter-annotator check).

| Variant | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---|---|---|---|
| BM25 | 0.783 | 0.913 | 1.000 | 0.862 |
| Dense (hashed n-gram) | 0.522 | 0.870 | 0.913 | 0.685 |
| RRF (BM25 + dense) | 0.826 | 0.957 | 0.957 | 0.884 |
| RRF + heuristic rerank | 0.739 | 0.957 | 0.957 | 0.833 |

On this set RRF gives the best Recall@1 and MRR, and the heuristic reranker lowers both. BM25 alone has the best Recall@5. With 23 queries, one query is 4.3 points of recall, so small gaps are not significant.

Latency on synthetic corpora built from the real vocabulary (hybrid pipeline, p50 per query): 1,000 docs 2.72 ms, 5,000 docs 14.16 ms.

## Known Limitations

- Small corpus and query set. Results show behaviour on 18 documents, not on arXiv at scale.
- The dense retriever is a hashed projection, not a neural model. Swapping in a learned encoder is the main open work.
- `APILLMClient` does not call an API yet; it always returns the offline grounded summary.
- No PDF ingestion. Input is abstract metadata only.

## Security & Ethics

- API keys are never printed, hardcoded, or committed to version control.
- Tests use deterministic fake LLMs ensuring offline execution and zero leak surface.
