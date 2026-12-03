# 0003. Heuristic second-stage reranker, kept despite a measured loss

Status: Superseded by ADR 0006 (2026-12-02). Originally accepted (2026-11-20).

## Context

A second stage that rescored the fused candidates was part of the original design. A neural
cross-encoder was out of scope for the same reasons as ADR 0001, so `CrossEncoderReranker`
scores each candidate as `10 * rrf_score + 2.0 * title_overlap + 1.5 * abstract_overlap`
plus a phrase-match bonus (3.0 in the title, 1.5 in the abstract).

## Decision

Keep the reranker in the pipeline and publish its effect. Run `bench-20261120-104715`:

| Variant | Recall@1 | MRR |
|---|---|---|
| RRF | 0.826 | 0.884 |
| RRF + heuristic rerank | 0.739 | 0.833 |

Recall@3 and Recall@5 are identical (0.957). The reranker reorders the top results and moves a
correct answer from first place to lower, in about two of 23 queries.

## What is deliberately excluded

* **Removing it**: it is the extension point for a real cross-encoder, and the ablation makes
  its cost visible. Removing it would hide the result.
* **Tuning its weights on the golden set**: with 23 queries that would fit the benchmark, not
  the task.

## Consequences

* The class keeps its historical name. Docs call it a heuristic reranker, never a neural
  cross-encoder.
* Our inference, not tested: the overlap bonuses are large next to `10 * rrf_score` (at most
  about 0.33), so they dominate the final order. Weight ablations would confirm it.
