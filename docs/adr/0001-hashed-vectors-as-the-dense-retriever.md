# 0001. Hashed word and 3-gram vectors as the dense retriever

Status: accepted (2026-11-20)

## Context

The pipeline must run with no model download, no GPU and no API key, so CI and a fresh clone
behave identically. A learned encoder needs a multi-hundred-megabyte model and a heavy
dependency stack. The first-stage "dense" slot still needs a vector retriever so fusion has two
different rankers to merge.

## Decision

`DenseEmbeddingModel` hashes each token (md5) and each character 3-gram (sha256) into a
128-dimension signed vector and L2-normalises it. `DenseRetriever` ranks by cosine similarity.
It is deterministic and has one dependency, numpy.

## What is deliberately excluded

* **A sentence-embedding model**: the right choice for real semantic matching. It loses here on
  install size and CI time. It comes back when the corpus grows past what BM25 handles well.
* **Hosted embeddings**: need an API key and a network call per document, which breaks offline
  tests.

## Consequences

* The retriever matches on shared tokens and character n-grams, so it is closer to a fuzzy
  lexical matcher than a semantic one. On the 23 golden queries it scores Recall@1 0.522 against
  0.783 for BM25 (`docs/benchmarks.md`). Docs and posts must not call it semantic or neural.
* Swapping in a learned encoder means replacing `DenseEmbeddingModel` only; the retriever and
  fusion code do not change.
