"""Integrity checks for the fetched corpus and the labelled query set."""

import re

from arxiv_rag.dataset import load_benchmarks, load_corpus
from arxiv_rag.llm import build_grounded_prompt
from arxiv_rag.models import SearchResult

ID_PATTERN = re.compile(r"^arXiv:(\d{4}\.\d{4,5}|[a-z\-]+/\d{7})$")


def test_corpus_ids_are_well_formed_and_unique():
    ids = [d.doc_id for d in load_corpus()]
    assert len(ids) == len(set(ids))
    assert all(ID_PATTERN.match(i) for i in ids)


def test_every_document_has_text():
    for doc in load_corpus():
        assert doc.title.strip()
        assert len(doc.abstract.split()) >= 30


def test_queries_reference_documents_in_the_corpus():
    ids = {d.doc_id for d in load_corpus()}
    for item in load_benchmarks():
        assert item["query"].strip()
        assert item["relevant_doc_ids"]
        assert set(item["relevant_doc_ids"]) <= ids


def test_every_document_is_the_answer_to_some_query_or_a_distractor():
    labelled = {i for q in load_benchmarks() for i in q["relevant_doc_ids"]}
    corpus_ids = {d.doc_id for d in load_corpus()}
    assert len(labelled) >= len(corpus_ids) - 3


def test_grounded_prompt_tags_each_context_with_its_id():
    docs = load_corpus()[:2]
    results = [
        SearchResult(doc_id=d.doc_id, score=1.0, rank=i, document=d) for i, d in enumerate(docs)
    ]
    prompt = build_grounded_prompt("what is dense retrieval?", results)
    for d in docs:
        assert f"[{d.doc_id}]" in prompt
    assert "what is dense retrieval?" in prompt
    assert "ONLY" in prompt
