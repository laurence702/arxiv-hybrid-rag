"""Command-line interface for evaluating retrieval and generating grounded answers."""

from __future__ import annotations

import argparse
import sys

from arxiv_rag.dataset import load_benchmarks, load_corpus
from arxiv_rag.eval import RetrievalEvaluator
from arxiv_rag.pipeline import HybridRAGPipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="arxiv-rag", description="arXiv cs.IR Hybrid RAG Pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # eval command
    subparsers.add_parser("eval", help="Run Recall@k and MRR evaluation on benchmark queries")

    # ask command
    ask_parser = subparsers.add_parser("ask", help="Retrieve context and generate grounded answer")
    ask_parser.add_argument("query", type=str, help="Research query or question")
    ask_parser.add_argument("--top-k", type=int, default=3, help="Number of context passages")

    args = parser.parse_args(argv)
    corpus = load_corpus()
    pipeline = HybridRAGPipeline(corpus)

    if args.command == "eval":
        benchmarks = load_benchmarks()
        evaluator = RetrievalEvaluator(benchmarks)
        metrics = evaluator.evaluate(pipeline, top_k=5)
        print("=== arXiv cs.IR Hybrid Retrieval Benchmark ===")
        print(metrics.summary())
        print(f"Recall@1: {metrics.recall_at_1 * 100:.1f}%")
        print(f"Recall@3: {metrics.recall_at_3 * 100:.1f}%")
        print(f"Recall@5: {metrics.recall_at_5 * 100:.1f}%")
        print(f"MRR:      {metrics.mrr:.4f}")
        return 0

    if args.command == "ask":
        answer = pipeline.answer(args.query, top_k=args.top_k)
        print(f"Query: {answer.query}\n")
        print(f"Answer:\n{answer.answer}\n")
        print(f"Citations: {', '.join(answer.citations) if answer.citations else 'None'}")
        print("\nRetrieved Evidence:")
        for res in answer.retrieved_docs:
            if res.document:
                print(f" - [{res.doc_id}] (Score: {res.score:.3f}): {res.document.title}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
