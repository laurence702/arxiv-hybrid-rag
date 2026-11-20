"""Download real arXiv abstracts for a fixed list of cs.IR / cs.CL papers.

Each entry pairs an arXiv id with a title fragment. The script aborts if the
title returned by the arXiv API does not contain the fragment, so a wrong id
cannot enter the corpus silently.
"""

from __future__ import annotations

import json
import re
import sys
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

API = "https://export.arxiv.org/api/query?max_results=100&id_list="
NS = {"a": "http://www.w3.org/2005/Atom"}
OUT = Path(__file__).resolve().parent.parent / "data" / "corpus.json"

PAPERS = [
    ("2004.04906", "Dense Passage Retrieval"),
    ("2004.12832", "ColBERT"),
    ("2104.08663", "BEIR"),
    ("2005.11401", "Retrieval-Augmented Generation"),
    ("2010.08191", "RocketQA"),
    ("1901.04085", "Passage Re-ranking with BERT"),
    ("1910.14424", "Multi-Stage Document Ranking with BERT"),
    ("2007.00808", "Approximate Nearest Neighbor Negative Contrastive"),
    ("2112.01488", "ColBERTv2"),
    ("2112.09118", "Unsupervised Dense Information Retrieval"),
    ("2002.08909", "REALM"),
    ("2109.10086", "SPLADE v2"),
    ("2005.00181", "Sparse, Dense, and Attentional Representations"),
    ("2104.05740", "Replication Study of Dense Passage Retriever"),
    ("2309.15217", "Ragas"),
    ("1904.08375", "Document Expansion by Query Prediction"),
    ("2003.06713", "Document Ranking with a Pretrained Sequence-to-Sequence"),
    ("2004.13969", "Complementing Lexical Retrieval"),
]


def main() -> int:
    ids = ",".join(i for i, _ in PAPERS)
    req = urllib.request.Request(API + ids, headers={"User-Agent": "arxiv-hybrid-rag-corpus-fetch"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        root = ET.fromstring(resp.read())

    by_id = {}
    for e in root.findall("a:entry", NS):
        raw = e.find("a:id", NS).text
        aid = re.sub(r"v\d+$", "", raw.rsplit("/abs/", 1)[1])
        by_id[aid] = {
            "doc_id": f"arXiv:{aid}",
            "title": " ".join(e.find("a:title", NS).text.split()),
            "abstract": " ".join(e.find("a:summary", NS).text.split()),
            "authors": [a.find("a:name", NS).text for a in e.findall("a:author", NS)],
            "categories": [c.get("term") for c in e.findall("a:category", NS)],
            "published": e.find("a:published", NS).text[:10],
        }

    docs, bad = [], []
    for aid, frag in PAPERS:
        d = by_id.get(aid)
        if d is None or frag.lower() not in d["title"].lower():
            bad.append((aid, frag, d and d["title"]))
        else:
            docs.append(d)
    if bad:
        for b in bad:
            print("MISMATCH", b, file=sys.stderr)
        return 1
    OUT.write_text(json.dumps(docs, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {len(docs)} documents to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
