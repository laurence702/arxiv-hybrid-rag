"""BM25Okapi lexical retriever implementation."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

from arxiv_rag.models import Document, SearchResult

# fmt: off
STOP_WORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can", "can't", "cannot", "could",
    "couldn't", "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down",
    "during", "each", "few", "for", "from", "further", "had", "hadn't", "has",
    "hasn't", "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her",
    "here", "here's", "hers", "herself", "him", "himself", "his", "how", "how's",
    "i", "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it",
    "it's", "its", "itself", "let's", "me", "more", "most", "mustn't", "my",
    "myself", "no", "nor", "not", "of", "off", "on", "once", "only", "or",
    "other", "ought", "our", "ours", "ourselves", "out", "over", "own", "same",
    "shan't", "she", "she'd", "she'll", "she's", "should", "shouldn't", "so",
    "some", "such", "than", "that", "that's", "the", "their", "theirs", "them",
    "themselves", "then", "there", "there's", "these", "they", "they'd", "they'll",
    "they're", "they've", "this", "those", "through", "to", "too", "under",
    "until", "up", "very", "was", "wasn't", "we", "we'd", "we'll", "we're",
    "we've", "were", "weren't", "what", "what's", "when", "when's", "where",
    "where's", "which", "while", "who", "who's", "whom", "why", "why's", "with",
    "won't", "would", "wouldn't", "you", "you'd", "you'll", "you're", "you've",
    "your", "yours", "yourself", "yourselves",
}
# fmt: on

TOKEN_RE = re.compile(r"[a-z0-9_]+")


def tokenize(text: str) -> list[str]:
    """Normalize text into lowercase alphanumeric tokens, stripping English stopwords."""
    tokens = TOKEN_RE.findall(text.lower())
    return [t for t in tokens if t not in STOP_WORDS]


class BM25Retriever:
    """Okapi BM25 lexical ranker for exact and sparse keyword matching."""

    def __init__(self, documents: Sequence[Document], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.documents = list(documents)
        self.doc_len: list[int] = []
        self.avg_doc_len: float = 0.0
        self.doc_freqs: dict[str, int] = Counter()
        self.term_freqs: list[dict[str, int]] = []
        self.idf: dict[str, float] = {}

        self._build_index()

    def _build_index(self) -> None:
        total_len = 0
        for doc in self.documents:
            tokens = tokenize(doc.full_text)
            length = len(tokens)
            self.doc_len.append(length)
            total_len += length

            tf = Counter(tokens)
            self.term_freqs.append(tf)
            for token in tf:
                self.doc_freqs[token] += 1

        n_docs = len(self.documents)
        self.avg_doc_len = total_len / n_docs if n_docs > 0 else 1.0

        for term, freq in self.doc_freqs.items():
            # Standard Lucene/BM25Okapi IDF with smoothing
            self.idf[term] = math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)

    def score(self, query: str, doc_index: int) -> float:
        query_tokens = tokenize(query)
        doc_tf = self.term_freqs[doc_index]
        doc_len = self.doc_len[doc_index]
        score = 0.0

        len_norm = 1.0 - self.b + self.b * (doc_len / self.avg_doc_len)

        for token in query_tokens:
            if token not in doc_tf:
                continue
            tf = doc_tf[token]
            idf = self.idf.get(token, 0.0)
            numerator = tf * (self.k1 + 1.0)
            denominator = tf + self.k1 * len_norm
            score += idf * (numerator / denominator)

        return score

    def retrieve(self, query: str, top_k: int = 5) -> list[SearchResult]:
        scores: list[tuple[int, float]] = []
        for idx in range(len(self.documents)):
            s = self.score(query, idx)
            scores.append((idx, s))

        scores.sort(key=lambda item: item[1], reverse=True)

        results: list[SearchResult] = []
        for rank, (idx, s) in enumerate(scores[:top_k], start=1):
            results.append(
                SearchResult(
                    doc_id=self.documents[idx].doc_id,
                    score=float(s),
                    rank=rank,
                    document=self.documents[idx],
                    metadata={"retriever": "bm25"},
                )
            )
        return results
