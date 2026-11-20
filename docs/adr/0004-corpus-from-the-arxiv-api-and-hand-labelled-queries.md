# 0004. Corpus fetched from the arXiv API, queries labelled by hand

Status: accepted (2026-11-20)

## Context

The first corpus was typed by hand. Six of its eight arXiv ids pointed to other papers
(`docs/debugging/2026-11-corpus-id-mismatch.md`), so a citation-grounded system was citing
wrong identifiers.

## Decision

`scripts/fetch_corpus.py` pairs 18 arXiv ids with a title fragment, downloads the abstracts
from the arXiv API and aborts if any returned title lacks its fragment. Output is
`data/corpus.json`. `data/queries.json` holds 23 queries written as paraphrases that avoid the
paper titles, each labelled with one to two relevant ids from the abstracts. There is one labeller and no
inter-annotator check.

## What is deliberately excluded

* **Scraping the corpus at test time**: tests must run offline, so the JSON is committed.
* **Auto-generated queries from the abstracts**: they would copy the abstract's own wording and
  inflate every retriever.

## Consequences

* The dataset is small: 18 documents, 23 queries. Results describe behaviour on this set, not on
  arXiv at scale.
* Changing a label changes the benchmark, so `make benchmark` and the README must move in the
  same commit.
