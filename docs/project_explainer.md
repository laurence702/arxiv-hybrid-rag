# Project explainer

## Part 1: in plain language

When you ask a question, the system looks through a small library of 18 research-paper
summaries. It asks two different "librarians". One matches the exact words you used (BM25).
The other matches words and word pieces in a fuzzier way (hashed vectors). Each hands back a
ranked list. A merging rule (Reciprocal Rank Fusion) combines the two lists: a paper that both
librarians rank highly wins. A final reader (`cross-encoder/ms-marco-MiniLM-L-6-v2`) scores each
query–summary pair together and reorders the top candidates. The answer quotes the best summaries
and names each paper's arXiv id, so you can check the source.

## Part 2: technical framing

* **Retrieval:** BM25Okapi (k1 = 1.5, b = 0.75) and cosine over 128-dimension hashed
  word and character 3-gram vectors, 10 candidates each.
* **Fusion:** RRF with k = 60, rank-based, no score calibration (ADR 0002).
* **Rerank:** a pretrained semantic cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2` via
  `sentence-transformers`, ADR 0006), loaded lazily on first real use.
* **Answer:** extractive, with `[arXiv:...]` tags; the provider template is in a file
  (ADR 0005).
* **Evaluation:** Recall@1, 3, 5 and MRR on 23 labelled paraphrase queries, with a four-variant
  ablation and a CI gate in `make verify`.

## What it does NOT do

* No learned first-stage embeddings (the vector retriever uses hashed text, ADR 0001).
* No PDF or full-text ingestion; abstracts only.
* No generative model call; no live provider client.
* No claim about arXiv-scale performance: the corpus is 18 documents and the queries have one
  labeller.
