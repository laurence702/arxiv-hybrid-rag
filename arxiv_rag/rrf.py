"""Reciprocal Rank Fusion (RRF) for combining multiple ranked search lists."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from arxiv_rag.models import Document, SearchResult


def reciprocal_rank_fusion(
    ranked_lists: Sequence[list[SearchResult]],
    k: int = 60,
    top_k: int = 5,
) -> list[SearchResult]:
    """Combines multiple ranked lists using Reciprocal Rank Fusion.

    RRF score for document d is defined as:
        RRF_score(d) = sum_{m in models} 1 / (k + rank_m(d))
    where rank_m(d) is 1-indexed.
    """
    rrf_scores: dict[str, float] = defaultdict(float)
    doc_registry: dict[str, Document | None] = {}
    doc_metadata: dict[str, dict] = defaultdict(dict)

    for list_idx, result_list in enumerate(ranked_lists):
        for rank, res in enumerate(result_list, start=1):
            doc_id = res.doc_id
            rrf_scores[doc_id] += 1.0 / (k + rank)
            if res.document is not None:
                doc_registry[doc_id] = res.document
            retriever_name = res.metadata.get("retriever", f"ranker_{list_idx}")
            doc_metadata[doc_id][f"{retriever_name}_rank"] = rank
            doc_metadata[doc_id][f"{retriever_name}_score"] = res.score

    # Sort descending by RRF score
    sorted_docs = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)

    fused_results: list[SearchResult] = []
    for rank, (doc_id, score) in enumerate(sorted_docs[:top_k], start=1):
        fused_results.append(
            SearchResult(
                doc_id=doc_id,
                score=score,
                rank=rank,
                document=doc_registry.get(doc_id),
                metadata={"fusion": "rrf", **doc_metadata[doc_id]},
            )
        )

    return fused_results
