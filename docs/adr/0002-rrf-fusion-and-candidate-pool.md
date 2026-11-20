# 0002. Reciprocal Rank Fusion over a fixed candidate pool

Status: accepted (2026-11-20)

## Context

BM25 scores and cosine similarities live on different scales, so adding them needs calibration
that a 23-query golden set cannot support.

## Decision

Each first-stage retriever returns `max(top_k * 2, 10)` candidates. Results are merged with
Reciprocal Rank Fusion, `score(d) = sum 1 / (k + rank)`, with `k = 60`. Ranks are 1-indexed and
scores are ignored, only positions are used. `k` was not tuned on this set.

## What is deliberately excluded

* **Weighted score fusion**: needs per-retriever score normalisation and weights fitted on more
  labels than exist here.
* **Learned fusion**: needs training data this repo does not have.

## Consequences

* On the golden set RRF gives the best Recall@1 (0.826) and MRR (0.884) of the four variants;
  BM25 alone has the best Recall@5 (1.000 against 0.957). With 23 queries one query moves recall
  by 4.3 points, so the margins are not significant.
* Tests pin the arithmetic: the fused score of a document ranked first by one retriever and
  second by the other is `1/61 + 1/62`.
