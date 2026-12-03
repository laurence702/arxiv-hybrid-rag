"""Unit and integration test suite for arXiv cs.IR Hybrid RAG Pipeline."""

from __future__ import annotations

import json
import unittest
from unittest.mock import MagicMock, patch

from arxiv_rag.bm25 import BM25Retriever, tokenize
from arxiv_rag.dataset import load_benchmarks, load_corpus
from arxiv_rag.dense import DenseRetriever
from arxiv_rag.eval import RetrievalEvaluator
from arxiv_rag.llm import FakeLLMClient
from arxiv_rag.models import Document, SearchResult
from arxiv_rag.pipeline import HybridRAGPipeline
from arxiv_rag.reranker import CohereReranker, CrossEncoderReranker
from arxiv_rag.rrf import reciprocal_rank_fusion


class TestBM25Retriever(unittest.TestCase):
    def setUp(self):
        self.corpus = load_corpus()
        self.retriever = BM25Retriever(self.corpus)

    def test_tokenization_and_stopword_removal(self):
        tokens = tokenize("The BM25 retrieval model is an effective baseline!")
        self.assertIn("bm25", tokens)
        self.assertIn("retrieval", tokens)
        self.assertNotIn("the", tokens)
        self.assertNotIn("is", tokens)

    def test_bm25_retrieves_exact_matches(self):
        results = self.retriever.retrieve("ColBERT late interaction", top_k=3)
        self.assertTrue(len(results) > 0)
        top_ids = [r.doc_id for r in results[:2]]
        self.assertIn("arXiv:2004.12832", top_ids)


class TestDenseRetriever(unittest.TestCase):
    def setUp(self):
        self.corpus = load_corpus()
        self.retriever = DenseRetriever(self.corpus)

    def test_dense_retrieval_returns_scored_candidates(self):
        results = self.retriever.retrieve("dual encoder dense passage questions", top_k=3)
        self.assertEqual(len(results), 3)
        self.assertGreater(results[0].score, 0.0)
        self.assertIn("arXiv:2004.04906", [r.doc_id for r in results])


class TestReciprocalRankFusion(unittest.TestCase):
    def test_rrf_scoring_order(self):
        list_a = [
            SearchResult(doc_id="doc_1", score=10.0, rank=1),
            SearchResult(doc_id="doc_2", score=8.0, rank=2),
        ]
        list_b = [
            SearchResult(doc_id="doc_2", score=5.0, rank=1),
            SearchResult(doc_id="doc_1", score=3.0, rank=2),
        ]
        fused = reciprocal_rank_fusion([list_a, list_b], k=60, top_k=2)
        self.assertEqual(len(fused), 2)
        # S(doc_1) = 1/61 + 1/62 = 0.01639 + 0.01612 = 0.03252
        # S(doc_2) = 1/62 + 1/61 = 0.03252 (equal)
        self.assertAlmostEqual(fused[0].score, 1 / 61 + 1 / 62, places=4)


def _fake_overlap_scorer(pairs: list[tuple[str, str]]) -> list[float]:
    """Deterministic offline scorer based on token overlap."""
    scores: list[float] = []
    for query, doc_text in pairs:
        q_tokens = set(tokenize(query))
        d_tokens = set(tokenize(doc_text))
        scores.append(float(len(q_tokens & d_tokens)) / max(len(q_tokens), 1))
    return scores


class TestCrossEncoderReranker(unittest.TestCase):
    def setUp(self):
        self.doc_a = Document("doc_a", "BM25 Baselines in Search", "Overview of lexical ranking.")
        self.doc_b = Document("doc_b", "Neural Search Networks", "Deep learning approaches.")
        self.doc_c = Document("doc_c", "Dense Retrieval Survey", "Bi-encoders and MIPS.")

    def test_reranker_pair_construction_and_score_ordering(self):
        seen_pairs: list[tuple[str, str]] = []

        def fake_scorer(pairs: list[tuple[str, str]]) -> list[float]:
            seen_pairs.extend(pairs)
            return [0.2 if "Neural" in doc else 0.9 for _, doc in pairs]

        reranker = CrossEncoderReranker(scorer=fake_scorer)
        candidates = [
            SearchResult("doc_b", score=0.03, rank=1, document=self.doc_b),
            SearchResult("doc_a", score=0.02, rank=2, document=self.doc_a),
        ]
        reranked = reranker.rerank("BM25 Baselines", candidates, top_k=2)

        self.assertEqual(
            seen_pairs,
            [
                ("BM25 Baselines", self.doc_b.full_text),
                ("BM25 Baselines", self.doc_a.full_text),
            ],
        )
        self.assertEqual([r.doc_id for r in reranked], ["doc_a", "doc_b"])
        self.assertEqual([r.rank for r in reranked], [1, 2])
        self.assertGreater(reranked[0].score, reranked[1].score)

    def test_reranker_preserves_metadata_and_pre_rerank_rank(self):
        reranker = CrossEncoderReranker(scorer=lambda pairs: [0.1, 0.8])
        candidates = [
            SearchResult(
                "doc_b", score=0.03, rank=1, document=self.doc_b, metadata={"source": "rrf"}
            ),
            SearchResult(
                "doc_a", score=0.02, rank=2, document=self.doc_a, metadata={"source": "rrf"}
            ),
        ]
        reranked = reranker.rerank("BM25 Baselines", candidates, top_k=2)
        self.assertEqual(reranked[0].metadata["reranked"], True)
        self.assertEqual(reranked[0].metadata["pre_rerank_rank"], 2)
        self.assertEqual(reranked[0].metadata["source"], "rrf")
        self.assertEqual(reranked[1].metadata["pre_rerank_rank"], 1)

    def test_reranker_top_k_limits_results(self):
        reranker = CrossEncoderReranker(scorer=lambda pairs: [0.1, 0.9, 0.5])
        candidates = [
            SearchResult("doc_b", score=0.03, rank=1, document=self.doc_b),
            SearchResult("doc_a", score=0.02, rank=2, document=self.doc_a),
            SearchResult("doc_c", score=0.01, rank=3, document=self.doc_c),
        ]
        reranked = reranker.rerank("BM25", candidates, top_k=2)
        self.assertEqual(len(reranked), 2)
        self.assertEqual([r.doc_id for r in reranked], ["doc_a", "doc_c"])

    def test_reranker_empty_candidates_skips_scorer(self):
        def fail_scorer(pairs: list[tuple[str, str]]) -> list[float]:
            raise AssertionError("scorer should not be called on empty candidates")

        reranker = CrossEncoderReranker(scorer=fail_scorer)
        self.assertEqual(reranker.rerank("BM25", [], top_k=5), [])

    def test_reranker_handles_candidate_without_document(self):
        reranker = CrossEncoderReranker(scorer=lambda pairs: [0.2])
        candidates = [
            SearchResult("doc_b", score=0.03, rank=1, document=self.doc_b),
            SearchResult("doc_missing", score=0.5, rank=2, document=None),
        ]
        reranked = reranker.rerank("BM25", candidates, top_k=2)
        self.assertEqual(reranked[0].doc_id, "doc_missing")
        self.assertEqual(reranked[0].score, 0.5)

    def test_cohere_reranker_orders_and_preserves_metadata(self):
        mock_resp = MagicMock()
        mock_resp.read.return_value = json.dumps(
            {
                "results": [
                    {"index": 1, "relevance_score": 0.95},
                    {"index": 0, "relevance_score": 0.12},
                ]
            }
        ).encode("utf-8")
        mock_resp.__enter__.return_value = mock_resp

        reranker = CohereReranker(api_key="test-key")
        candidates = [
            SearchResult(
                "doc_b", score=0.03, rank=1, document=self.doc_b, metadata={"source": "rrf"}
            ),
            SearchResult(
                "doc_a", score=0.02, rank=2, document=self.doc_a, metadata={"source": "rrf"}
            ),
        ]
        with patch("urllib.request.urlopen", return_value=mock_resp) as mock_open:
            reranked = reranker.rerank("BM25 Baselines", candidates, top_k=2)

        mock_open.assert_called_once()
        self.assertEqual([r.doc_id for r in reranked], ["doc_a", "doc_b"])
        self.assertEqual([r.rank for r in reranked], [1, 2])
        self.assertEqual(reranked[0].metadata["pre_rerank_rank"], 2)
        self.assertEqual(reranked[0].metadata["reranker"], "rerank-v3.5")


class TestEvaluationHarness(unittest.TestCase):
    def setUp(self):
        self.corpus = load_corpus()
        self.benchmarks = load_benchmarks()
        self.pipeline = HybridRAGPipeline(self.corpus, reranker_scorer=_fake_overlap_scorer)
        self.evaluator = RetrievalEvaluator(self.benchmarks)

    def test_evaluator_metrics(self):
        metrics = self.evaluator.evaluate(self.pipeline, top_k=5)
        self.assertEqual(metrics.queries_evaluated, len(self.benchmarks))
        # High-precision retrieval check across benchmark suite
        self.assertGreaterEqual(metrics.recall_at_1, 0.70)
        self.assertGreaterEqual(metrics.recall_at_3, 0.90)
        self.assertGreaterEqual(metrics.recall_at_5, 0.90)
        self.assertGreaterEqual(metrics.mrr, 0.80)


class TestCitationGroundedQA(unittest.TestCase):
    def setUp(self):
        self.corpus = load_corpus()
        self.pipeline = HybridRAGPipeline(
            self.corpus,
            llm_client=FakeLLMClient(),
            reranker_scorer=_fake_overlap_scorer,
        )

    def test_citation_grounded_answer(self):
        answer = self.pipeline.answer("open-domain question answering with dense passage retrieval")
        self.assertTrue(answer.grounded)
        self.assertIn("arXiv:2004.04906", answer.citations)
        self.assertIn("[arXiv:2004.04906]", answer.answer)

    def test_unsupported_query_returns_safe_message(self):
        empty_pipeline = HybridRAGPipeline([], reranker_scorer=_fake_overlap_scorer)
        answer = empty_pipeline.answer("What is the speed of light?")
        self.assertFalse(answer.grounded)
        self.assertEqual(len(answer.citations), 0)


if __name__ == "__main__":
    unittest.main()
