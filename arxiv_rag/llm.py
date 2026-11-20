"""LLM interface, grounded-prompt builder and the offline grounded-answer client."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from arxiv_rag.models import GroundedAnswer, SearchResult


class LLMClient(Protocol):
    """Abstract interface for LLM synthesis and citation grounding."""

    def generate_grounded_answer(
        self, query: str, context_docs: list[SearchResult]
    ) -> GroundedAnswer: ...


class FakeLLMClient:
    """Deterministic, offline fake LLM client for testing and local pipelines."""

    def generate_grounded_answer(
        self, query: str, context_docs: list[SearchResult]
    ) -> GroundedAnswer:
        if not context_docs:
            return GroundedAnswer(
                query=query,
                answer="No relevant documentation was retrieved to ground an answer.",
                citations=[],
                retrieved_docs=[],
                grounded=False,
            )

        top_doc = context_docs[0].document
        if top_doc is None:
            return GroundedAnswer(
                query=query,
                answer="Retrieved candidate lacked document body.",
                citations=[],
                retrieved_docs=context_docs,
                grounded=False,
            )

        citations = [context_docs[0].doc_id]
        if len(context_docs) > 1 and context_docs[1].document:
            citations.append(context_docs[1].doc_id)

        answer_body = (
            f"Based on [{top_doc.doc_id}] ('{top_doc.title}'), {top_doc.abstract[:220]}... "
        )
        if len(citations) > 1 and context_docs[1].document:
            second_doc = context_docs[1].document
            answer_body += (
                f"Furthermore, [{second_doc.doc_id}] establishes that "
                f"{second_doc.abstract[:140]}..."
            )

        return GroundedAnswer(
            query=query,
            answer=answer_body,
            citations=citations,
            retrieved_docs=context_docs,
            grounded=True,
        )


TEMPLATE_PATH = Path(__file__).resolve().parent / "templates" / "grounded_answer.txt"


def build_grounded_prompt(query: str, context_docs: list[SearchResult]) -> str:
    """Render the grounded-answer prompt with each context tagged by its arXiv id."""
    blocks = [
        f"[{res.doc_id}] {res.document.title}\n{res.document.abstract}"
        for res in context_docs
        if res.document
    ]
    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    return template.format(contexts="\n\n".join(blocks), query=query)
