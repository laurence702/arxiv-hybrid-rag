"""Corpus and benchmark loaders.

The corpus is real arXiv abstract metadata fetched by `scripts/fetch_corpus.py`
into `data/corpus.json`. Benchmark queries in `data/queries.json` are hand-written
paraphrases labelled against those abstracts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from arxiv_rag.models import Document

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_corpus(path: Path | None = None) -> list[Document]:
    raw = json.loads((path or DATA_DIR / "corpus.json").read_text(encoding="utf-8"))
    return [Document(**item) for item in raw]


def load_benchmarks(path: Path | None = None) -> list[dict[str, Any]]:
    return json.loads((path or DATA_DIR / "queries.json").read_text(encoding="utf-8"))
