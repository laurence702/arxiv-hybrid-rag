# arXiv cs.IR Hybrid RAG

A production-grade, citation-grounded Retrieval-Augmented Generation (RAG) system with a two-stage hybrid retrieval architecture evaluated over arXiv Information Retrieval (`cs.IR`) abstracts.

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
- **Dense Vector Search:** Semantic cosine matching over subword and n-gram vector representations.
- **Reciprocal Rank Fusion (RRF):** Robust unsupervised fusion combining diverse rankers without score calibration artifacts.
- **Cross-Encoder Reranker:** Second-stage precision scorer prioritizing phrase matches and title prominence.
- **Evaluation Harness:** Built-in benchmarking calculating `Recall@1`, `Recall@3`, `Recall@5`, and `Mean Reciprocal Rank (MRR)` against ground-truth queries.
- **Offline / Fake LLM & API Interface:** Abstract `LLMClient` protocol with zero-dependency `FakeLLMClient` for offline testing, plus `APILLMClient` reading keys strictly from environment variables.

## Quick Start

```bash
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

Run `bench-20261120-092201` (`scripts/benchmark.py`, Python 3.15.2, arm64 macOS). Corpus: 8 curated abstracts, 7 queries.

| Variant | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---|---|---|---|
| BM25 | 1.000 | 1.000 | 1.000 | 1.000 |
| Dense | 1.000 | 1.000 | 1.000 | 1.000 |
| RRF | 1.000 | 1.000 | 1.000 | 1.000 |
| RRF + rerank | 1.000 | 1.000 | 1.000 | 1.000 |

All variants saturate on this small set, so it does not show that fusion improves retrieval. Latency on synthetic corpora (p50 per query): 1,000 docs 2.24 ms, 5,000 docs 11.61 ms.

## Security & Ethics

- API keys are never printed, hardcoded, or committed to version control.
- Tests use deterministic fake LLMs ensuring offline execution and zero leak surface.
