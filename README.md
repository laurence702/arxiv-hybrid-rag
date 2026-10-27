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

Evaluated over the curated arXiv `cs.IR` benchmark query suite:

| Metric | Score | Target |
|---|---|---|
| **Recall@1** | 85.7% | $\ge 70\%$ |
| **Recall@3** | 100.0% | $\ge 85\%$ |
| **Recall@5** | 100.0% | $100\%$ |
| **Mean Reciprocal Rank (MRR)** | 0.9286 | $\ge 0.80$ |

## Security & Ethics

- API keys are never printed, hardcoded, or committed to version control.
- Tests use deterministic fake LLMs ensuring offline execution and zero leak surface.
