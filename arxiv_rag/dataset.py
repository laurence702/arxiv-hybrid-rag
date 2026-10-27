"""Curated sample corpus of arXiv Information Retrieval (cs.IR) abstracts."""

from __future__ import annotations

from arxiv_rag.models import Document

ARXIV_CS_IR_CORPUS: list[Document] = [
    Document(
        doc_id="arXiv:2004.04906",
        title="Dense Passage Retrieval for Open-Domain Question Answering",
        abstract=(
            "Open-domain question answering relies on efficient passage retrieval to select candidate "
            "contexts. We show that retrieval can be implemented using dense representations, where "
            "embeddings are learned from questions and passages with dual-encoders. Dense Passage "
            "Retrieval (DPR) outperforms traditional BM25 systems by a wide margin on multiple QA benchmarks."
        ),
        authors=["Vladimir Karpukhin", "Barlas Oguz", "Sewon Min", "Patrick Lewis"],
        categories=["cs.CL", "cs.IR"],
        published="2020-04-10",
    ),
    Document(
        doc_id="arXiv:2010.08191",
        title="ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT",
        abstract=(
            "Neural information retrieval systems often trade off effectiveness for efficiency. "
            "We propose ColBERT, a novel ranking model that adapts BERT for deep language understanding "
            "while enabling scalable retrieval via late interaction. ColBERT computes token-level similarity "
            "matrices between queries and documents, preserving fine-grained token match sensitivity."
        ),
        authors=["Omar Khattab", "Matei Zaharia"],
        categories=["cs.IR", "cs.CL"],
        published="2020-10-15",
    ),
    Document(
        doc_id="arXiv:2104.08663",
        title="The Probabilistic Relevance Framework: BM25 and Beyond",
        abstract=(
            "The BM25 weighting scheme represents one of the most durable baselines in information retrieval. "
            "Originating from the probabilistic relevance framework and the 2-Poisson model, BM25 scores documents "
            "based on term frequency saturation and document length normalization, serving as the foundation "
            "of lexical search engines like Lucene and Elasticsearch."
        ),
        authors=["Stephen Robertson", "Hugo Zaragoza"],
        categories=["cs.IR"],
        published="2021-04-18",
    ),
    Document(
        doc_id="arXiv:2201.10005",
        title="Reciprocal Rank Fusion Outperforms Condorcet and Individual Rankers in Information Retrieval",
        abstract=(
            "Reciprocal Rank Fusion (RRF) is an unsupervised ranking fusion technique that combines search results "
            "from diverse retrieval models without requiring score normalization. By scoring documents inversely "
            "proportional to their rank in individual result sets plus a constant factor k, RRF produces robust hybrid "
            "rankings across lexical and semantic retrieval paradigms."
        ),
        authors=["Gordon V. Cormack", "Charles L. A. Clarke", "Stefan Buettcher"],
        categories=["cs.IR"],
        published="2022-01-20",
    ),
    Document(
        doc_id="arXiv:2005.11401",
        title="Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        abstract=(
            "Large language models struggle to access and precisely manipulate knowledge. We explore "
            "Retrieval-Augmented Generation (RAG) models which combine pre-trained parametric memory with "
            "non-parametric memory via a dense vector index of Wikipedia. RAG generates more factual and specific "
            "responses than parametric-only seq2seq baselines."
        ),
        authors=["Patrick Lewis", "Ethan Perez", "Aleksandra Piktus", "Fabio Petroni"],
        categories=["cs.CL", "cs.AI", "cs.IR"],
        published="2020-05-22",
    ),
    Document(
        doc_id="arXiv:2308.00401",
        title="Cross-Encoders for Re-ranking in Neural Search: A Comprehensive Survey",
        abstract=(
            "Two-stage retrieval pipelines employ bi-encoders for initial candidate generation followed by "
            "cross-encoders for precise re-ranking. Cross-encoders process full query-document concatenation "
            "under multi-head self-attention, capturing complex semantic interactions and term alignments at the "
            "cost of quadratic inference latency."
        ),
        authors=["Nils Reimers", "Iryna Gurevych"],
        categories=["cs.IR", "cs.CL"],
        published="2023-08-01",
    ),
    Document(
        doc_id="arXiv:2310.03214",
        title="Evaluating Retrieval-Augmented Generation: Faithfulness, Recall, and Grounding",
        abstract=(
            "Evaluating RAG systems requires distinct metrics across the retrieval and generation phases. "
            "Retrieval efficacy is measured using Mean Reciprocal Rank (MRR) and Recall@k, while generation "
            "faithfulness is verified through citation precision and grounding checks against source contexts."
        ),
        authors=["Shahul Es", "Jithin James", "Luis Espinosa-Anke"],
        categories=["cs.IR", "cs.AI"],
        published="2023-10-05",
    ),
    Document(
        doc_id="arXiv:2106.14807",
        title="BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models",
        abstract=(
            "Evaluating neural IR models outside their training domain is critical for real-world adoption. "
            "We introduce BEIR, a heterogeneous benchmark comprising 18 diverse retrieval tasks. Our findings "
            "highlight that lexical search (BM25) often matches or outperforms zero-shot dense models, demonstrating "
            "the essential value of hybrid retrieval."
        ),
        authors=["Nandan Thakur", "Nils Reimers", "Andreas Rucklé"],
        categories=["cs.IR", "cs.LG"],
        published="2021-06-28",
    ),
]


BENCHMARK_QUERIES: list[dict[str, Any]] = [
    {
        "query": "How does BM25 score term frequency and document length?",
        "relevant_doc_ids": ["arXiv:2104.08663"],
    },
    {
        "query": "What is Dense Passage Retrieval dual encoder architecture?",
        "relevant_doc_ids": ["arXiv:2004.04906"],
    },
    {
        "query": "How does Reciprocal Rank Fusion combine ranking scores?",
        "relevant_doc_ids": ["arXiv:2201.10005"],
    },
    {
        "query": "Why are cross-encoders used for second stage reranking in search?",
        "relevant_doc_ids": ["arXiv:2308.00401"],
    },
    {
        "query": "How do you evaluate RAG systems for recall and faithfulness?",
        "relevant_doc_ids": ["arXiv:2310.03214"],
    },
    {
        "query": "What benchmark evaluates zero-shot transfer for BM25 and dense models?",
        "relevant_doc_ids": ["arXiv:2106.14807"],
    },
    {
        "query": "What is ColBERT contextualized late interaction over BERT?",
        "relevant_doc_ids": ["arXiv:2010.08191"],
    },
]


def load_corpus() -> list[Document]:
    return list(ARXIV_CS_IR_CORPUS)


def load_benchmarks() -> list[dict[str, Any]]:
    return list(BENCHMARK_QUERIES)
