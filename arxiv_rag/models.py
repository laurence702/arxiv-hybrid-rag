"""Data models for arXiv cs.IR hybrid retrieval and RAG pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Document:
    """Represents a scientific paper abstract in the arXiv corpus."""

    doc_id: str
    title: str
    abstract: str
    authors: list[str] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)
    published: str = ""

    @property
    def full_text(self) -> str:
        return f"{self.title}\n{self.abstract}"


@dataclass
class SearchResult:
    """A scored document candidate from a retriever or reranker."""

    doc_id: str
    score: float
    rank: int = 0
    document: Document | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluationMetrics:
    """Retrieval benchmark metrics across test queries."""

    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    mrr: float
    queries_evaluated: int

    def summary(self) -> str:
        return (
            f"Queries: {self.queries_evaluated} | "
            f"R@1: {self.recall_at_1:.3f} | "
            f"R@3: {self.recall_at_3:.3f} | "
            f"R@5: {self.recall_at_5:.3f} | "
            f"MRR: {self.mrr:.3f}"
        )


@dataclass
class GroundedAnswer:
    """Generated answer with explicit citations back to retrieved context."""

    query: str
    answer: str
    citations: list[str]
    retrieved_docs: list[SearchResult]
    grounded: bool
