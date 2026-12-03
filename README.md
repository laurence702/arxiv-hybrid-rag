# arXiv Hybrid RAG

[![tests](https://github.com/laurence702/arxiv-hybrid-rag/actions/workflows/tests.yml/badge.svg)](https://github.com/laurence702/arxiv-hybrid-rag/actions/workflows/tests.yml)
[![quality](https://github.com/laurence702/arxiv-hybrid-rag/actions/workflows/quality.yml/badge.svg)](https://github.com/laurence702/arxiv-hybrid-rag/actions/workflows/quality.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-2.5.5-013243?logo=numpy&logoColor=white)
[![license: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A small, reproducible study of hybrid retrieval over 18 real arXiv abstracts on neural and sparse
retrieval (`cs.IR` and `cs.CL`). BM25 and a vector retriever each rank the corpus, Reciprocal Rank
Fusion merges the rankings, a semantic cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`)
reranks the top candidates, and answers quote the retrieved abstracts with their arXiv ids.

It is not a production search service and it does not call an external LLM. The first-stage vector
retriever is hashed text, not a learned embedding, the second-stage reranker is a pretrained
cross-encoder via `sentence-transformers`, and answers are extractive: no language model is called.

## The question it answers

> Does fusing a keyword ranker with a vector ranker retrieve the right paper more often than
> either alone, and does a second-stage cross-encoder reranker help?

On 23 labelled queries, fusion improved first-hit accuracy over either first-stage retriever, and
the cross-encoder reranker improved it further (Recall@1 0.913, Recall@5 1.000, MRR 0.936). With a
corpus this small, that is a behaviour study, not a result about arXiv at scale.

## Architecture

```mermaid
flowchart LR
    subgraph L1["1. Corpus and query"]
        D["18 arXiv abstracts<br/>(arXiv API, id and title checked)"] --> Q["Natural-language query"]
    end
    subgraph L2["2. First-stage retrieval"]
        B["BM25Okapi<br/>top 10"]
        V["Hashed vectors, 128-d<br/>cosine, top 10"]
    end
    subgraph L3["3. Fusion and rerank"]
        R["Reciprocal Rank Fusion<br/>k = 60"] --> H["Cross-encoder reranker<br/>ms-marco-MiniLM-L-6-v2"]
    end
    subgraph L4["4. Cited answer"]
        A["Extractive answer<br/>with arXiv id citations"]
    end
    Q -->|query| B
    Q -->|query| V
    B -->|ranked list| R
    V -->|ranked list| R
    H -->|top passages| A
```

Design decisions are recorded in [docs/adr](docs/adr).

## Benchmarks

Run `bench-20261203-065530` (Python 3.15.2, numpy 2.5.5, arm64 Darwin, 8 CPUs). 18 real abstracts,
23 hand-written paraphrase queries with one labeller. Full setup and method:
[docs/benchmarks.md](docs/benchmarks.md).

| Variant | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---|---|---|---|
| BM25 | 0.783 | 0.913 | 1.000 | 0.862 |
| Dense (hashed n-gram) | 0.522 | 0.870 | 0.913 | 0.685 |
| RRF (BM25 + dense) | 0.826 | 0.957 | 0.957 | 0.884 |
| RRF + cross-encoder | 0.913 | 0.957 | 1.000 | 0.936 |

RRF + cross-encoder has the best Recall@1 (0.913), Recall@5 (1.000), and MRR (0.936). One query is
4.3 points of recall, so small gaps are not significant.

Latency on synthetic corpora built from the real vocabulary (full hybrid pipeline, p50 per query):
1,000 documents 69.59 ms, 5,000 documents 71.48 ms. Memory was not measured. Analysis:
[docs/benchmark-analysis.md](docs/benchmark-analysis.md).

## Run locally

```bash
git clone https://github.com/laurence702/arxiv-hybrid-rag
cd arxiv-hybrid-rag
make bootstrap
make verify
```

`make ask` runs an example query; `make eval` prints Recall@k and MRR; `make help` lists targets.

## Test commands

```bash
make lint        # ruff check and format check
make test-fast   # 18 unit tests, under a second (offline fake scorer)
make test        # 19 tests including the scale check
make verify      # lint, all tests, retrieval gate, README matches the benchmark run
```

`make verify` is the done-check and writes `verify-report/summary.md`. The retrieval gate fails
if the full pipeline drops below Recall@1 0.70, Recall@3 0.90, Recall@5 0.90 or MRR 0.80.

## Data flow

1. `scripts/fetch_corpus.py` downloads the abstracts and aborts on an id and title mismatch.
2. BM25 and the vector retriever each return 10 candidates.
3. RRF merges them by rank only, so no score calibration is needed.
4. The cross-encoder reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`) rescores the fused
   `(query, document)` pairs and returns the top results.
5. The answer quotes the top abstracts and lists their ids as citations. With nothing retrieved,
   it says so and cites nothing.

## Quality guarantees

- Corpus ids are checked against arXiv titles at fetch time, and `tests/test_corpus.py` checks id
  format, uniqueness and that every query label points at a document in the corpus.
- The fusion arithmetic is pinned by test: first in one list and second in the other scores
  `1/61 + 1/62`.
- The README must cite the run id in `docs/benchmarks.md`, or `make verify` fails.
- Dependencies are pinned in `requirements.txt` and `requirements-dev.txt`.

## Known limitations

- 18 documents and 23 queries, one labeller. Results describe this set only.
- The first-stage vector stage is hashed words and 3-grams, not a learned embedding (ADR 0001).
- The cross-encoder reranker runs on CPU (~70–90 ms p50 per query over 10 candidate pairs) and
  downloads `cross-encoder/ms-marco-MiniLM-L-6-v2` on first real use (ADR 0006).
- Answers are extractive. There is no live language-model client; the provider template is in
  `arxiv_rag/templates/` (ADR 0005).
- Abstracts only, no PDF ingestion.
- Latency figures use synthetic documents and were measured on one machine.

## Roadmap

- Replace the hashed vectors with a learned encoder behind the same interface.
- Grow the corpus and add a second labeller to check agreement.

## Repository layout

```text
arxiv_rag/    retrieval, fusion, rerank, evaluation, answers, answer template
data/         corpus.json (fetched) and queries.json (golden set)
scripts/      fetch_corpus, benchmark, verify
tests/        unit, corpus integrity and scale tests
docs/         benchmarks, analysis, explainer, ADRs, debugging notes
```

## Licence

MIT. See [LICENSE](LICENSE).
