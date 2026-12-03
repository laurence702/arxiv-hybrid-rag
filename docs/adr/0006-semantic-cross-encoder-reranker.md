# 0006. Semantic cross-encoder reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`)

Status: accepted (2026-12-03). Supersedes ADR 0003.

## Context

ADR 0003 kept a keyword-overlap heuristic inside `CrossEncoderReranker` as a placeholder extension point. On the 23-query golden set (`bench-20261120-104715`), that heuristic lowered Recall@1 from 0.826 (RRF) to 0.739 and MRR from 0.884 to 0.833.

## Decision

Replace the overlap heuristic in `CrossEncoderReranker` with a pretrained semantic cross-encoder, `cross-encoder/ms-marco-MiniLM-L-6-v2`, loaded via `sentence-transformers`:

* **Lazy loading and caching**: The model is instantiated lazily on first real `score_pair` / `rerank` call and reused across queries from the local HuggingFace cache (`~/.cache/huggingface`). Empty candidate lists return immediately without loading model weights.
* **Batch pair scoring**: `rerank` passes all `(query, document.full_text)` pairs in a single batch call while preserving `SearchResult` ordering, `rank` updates, and `metadata` (`reranked`, `pre_rerank_rank`).
* **Offline testability**: Both `CrossEncoderReranker(scorer=...)` and `HybridRAGPipeline(reranker=..., reranker_scorer=...)` accept an injected callable so unit and scale tests remain deterministic and offline without downloading weights.

## Measured impact (`bench-20261203-065530`)

| Variant | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---|---|---|---|
| RRF (BM25 + dense) | 0.826 | 0.957 | 0.957 | 0.884 |
| RRF + heuristic rerank (ADR 0003) | 0.739 | 0.957 | 0.957 | 0.833 |
| RRF + cross-encoder (ADR 0006) | 0.913 | 0.957 | 1.000 | 0.936 |

On the 23-query set, the semantic cross-encoder improves Recall@1 by +0.087 over RRF alone (two additional queries ranked first) and brings Recall@5 to 1.000.

## Tradeoffs and consequences

* **Runtime latency**: On CPU (arm64 Darwin, 8 CPUs), neural inference over top-10 candidate pairs raises p50 query latency from 2.95 ms to 69.59 ms at 1,000 synthetic documents (90.23 ms on the 18 real abstracts, 71.48 ms at 5,000 synthetic documents). First-stage retrieval stays fast; cross-encoder inference dominates per-query time.
* **Dependencies and CI**: `sentence-transformers==6.3.0` (and its PyTorch/Transformers runtime) is now a pinned dependency in `pyproject.toml` and `requirements.txt`. CI workflows install CPU-only `torch` and cache `~/.cache/huggingface` for the `verify` job.
* **First-stage vectors unchanged**: `DenseRetriever` remains hashed word and 3-gram projections (ADR 0001).
