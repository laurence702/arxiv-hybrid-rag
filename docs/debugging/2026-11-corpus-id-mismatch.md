# 2026-11: wrong arXiv ids in the corpus, and a README that did not reproduce

## Summary

The original corpus listed eight papers with hand-typed metadata. Six of the eight arXiv ids
belonged to different papers, and the README benchmark did not reproduce.

## Evidence

Each id was fetched from `https://arxiv.org/abs/<id>` on 2026-11-20.

| Id in corpus | Paper the corpus named | Paper arXiv returns for that id |
|---|---|---|
| 2010.08191 | ColBERT | RocketQA |
| 2104.08663 | BM25 probabilistic framework | BEIR |
| 2106.14807 | BEIR | A Few Brief Notes on DeepImpact, COIL, and a Conceptual Framework for Information Retrieval Techniques |
| 2201.10005 | Reciprocal Rank Fusion paper | Text and Code Embeddings by Contrastive Pre-Training |
| 2308.00401 | Cross-encoder survey | VideoPro: A Visual Analytics Approach for Interactive Video Programming |
| 2310.03214 | RAG evaluation paper | FreshLLMs: Refreshing Large Language Models with Search Engine Augmentation |

Only DPR (2004.04906) and RAG (2005.11401) matched. The README also reported Recall@1 of 85.7%,
while `make eval` on that corpus measured 100% on all metrics.

## Root cause

Ids, titles and abstracts were written by hand, and the README figures were not regenerated
from a run.

## Mitigation

* Corpus is fetched by `scripts/fetch_corpus.py`, which aborts on an id and title mismatch.
* Published numbers come from `docs/benchmarks.md`; `make verify` fails if the README does not
  cite its run id.
* Corpus integrity tests in `tests/test_corpus.py` check id format, uniqueness and that every
  label references a document in the corpus.
