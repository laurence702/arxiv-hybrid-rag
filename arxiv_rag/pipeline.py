"""Hybrid retrieval pipeline: BM25, hashed vectors, RRF, cross-encoder rerank, cited answer."""

from __future__ import annotations

from collections.abc import Sequence

from arxiv_rag.bm25 import BM25Retriever
from arxiv_rag.dense import DenseRetriever
from arxiv_rag.llm import FakeLLMClient, LLMClient
from arxiv_rag.models import Document, GroundedAnswer, SearchResult
from arxiv_rag.reranker import (
    CohereReranker,
    CrossEncoderReranker,
    PairScorer,
    get_cohere_api_key,
)
from arxiv_rag.rrf import reciprocal_rank_fusion


class HybridRAGPipeline:
    """Combines BM25 and hashed-vector retrieval with RRF and cross-encoder reranking."""

    def __init__(
        self,
        documents: Sequence[Document],
        llm_client: LLMClient | None = None,
        rrf_k: int = 60,
        reranker: CrossEncoderReranker | CohereReranker | None = None,
        reranker_scorer: PairScorer | None = None,
    ):
        self.documents = list(documents)
        self.bm25 = BM25Retriever(self.documents)
        self.dense = DenseRetriever(self.documents)
        if reranker is not None:
            self.reranker: CrossEncoderReranker | CohereReranker = reranker
        elif reranker_scorer is not None:
            self.reranker = CrossEncoderReranker(scorer=reranker_scorer)
        elif cohere_key := get_cohere_api_key():
            self.reranker = CohereReranker(api_key=cohere_key)
        else:
            self.reranker = CrossEncoderReranker()
        self.llm = llm_client or FakeLLMClient()
        self.rrf_k = rrf_k

    def retrieve(self, query: str, top_k: int = 5) -> list[SearchResult]:
        # 1. First-stage retrieval: BM25 and hashed vectors
        candidate_k = max(top_k * 2, 10)
        bm25_results = self.bm25.retrieve(query, top_k=candidate_k)
        dense_results = self.dense.retrieve(query, top_k=candidate_k)

        # 2. Hybrid fusion: Reciprocal Rank Fusion
        fused = reciprocal_rank_fusion(
            [bm25_results, dense_results], k=self.rrf_k, top_k=candidate_k
        )

        # 3. Second-stage re-ranking
        reranked = self.reranker.rerank(query, fused, top_k=top_k)
        return reranked

    def answer(self, query: str, top_k: int = 3) -> GroundedAnswer:
        retrieved_docs = self.retrieve(query, top_k=top_k)
        return self.llm.generate_grounded_answer(query, retrieved_docs)
