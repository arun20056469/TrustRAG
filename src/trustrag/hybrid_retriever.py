"""Hybrid retrieval using Reciprocal Rank Fusion (RRF).

FAISS and BM25 produce scores on incomparable scales, so we fuse *rankings*
rather than raw scores:

    score(d) = sum_i 1 / (k + rank_i(d))

where ``rank_i`` is the 0-based rank of ``d`` in retriever ``i`` and ``k`` is a
smoothing constant. The fused score is a ranking signal only; the evidence gate
uses the calibrated semantic (cosine) similarity instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .embeddings import EmbeddingModel
from .keyword_retriever import KeywordRetriever
from .models import Document, RetrievedDocument
from .vector_store import VectorStore


@dataclass
class RetrievalOutcome:
    """Fused results plus the diagnostics the UI/evaluation layers need."""

    results: list[RetrievedDocument]
    best_semantic_score: float = 0.0
    faiss_candidates: list[RetrievedDocument] = field(default_factory=list)
    bm25_candidates: list[RetrievedDocument] = field(default_factory=list)

    def diagnostics(self) -> dict:
        return {
            "num_fused": len(self.results),
            "num_faiss_candidates": len(self.faiss_candidates),
            "num_bm25_candidates": len(self.bm25_candidates),
            "best_semantic_score": round(self.best_semantic_score, 6),
        }


def reciprocal_rank_fusion(
    ranked_lists: list[list[RetrievedDocument]],
    k: int = 60,
    top_k: int | None = None,
) -> list[RetrievedDocument]:
    """Fuse multiple ranked lists into one list ordered by RRF score."""
    fused_scores: dict[str, float] = {}
    documents: dict[str, Document] = {}

    for ranked in ranked_lists:
        for rank, item in enumerate(ranked):
            doc_id = item.document.doc_id
            documents[doc_id] = item.document
            fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + 1.0 / (k + rank)

    ordered = sorted(fused_scores.items(), key=lambda kv: kv[1], reverse=True)
    fused: list[RetrievedDocument] = []
    for rank, (doc_id, score) in enumerate(ordered):
        fused.append(
            RetrievedDocument(
                document=documents[doc_id],
                score=score,
                retriever="hybrid",
                rank=rank,
            )
        )
    if top_k is not None:
        fused = fused[:top_k]
    return fused


class HybridRetriever:
    """Orchestrates FAISS + BM25 retrieval and RRF fusion."""

    def __init__(
        self,
        vector_store: VectorStore,
        embedding_model: EmbeddingModel,
        keyword_retriever: KeywordRetriever,
        rrf_k: int = 60,
        candidate_pool: int = 20,
        enable_hybrid: bool = True,
    ) -> None:
        self.vector_store = vector_store
        self.embedding_model = embedding_model
        self.keyword_retriever = keyword_retriever
        self.rrf_k = rrf_k
        self.candidate_pool = candidate_pool
        self.enable_hybrid = enable_hybrid

    def retrieve(self, query: str, top_k: int = 5) -> RetrievalOutcome:
        query_vector = self.embedding_model.encode_query(query)
        faiss_results = self.vector_store.search(query_vector, top_k=self.candidate_pool)
        best_semantic = faiss_results[0].score if faiss_results else 0.0

        if not self.enable_hybrid:
            return RetrievalOutcome(
                results=faiss_results[:top_k],
                best_semantic_score=best_semantic,
                faiss_candidates=faiss_results,
                bm25_candidates=[],
            )

        bm25_results = self.keyword_retriever.search(query, top_k=self.candidate_pool)
        fused = reciprocal_rank_fusion(
            [faiss_results, bm25_results], k=self.rrf_k, top_k=top_k
        )
        return RetrievalOutcome(
            results=fused,
            best_semantic_score=best_semantic,
            faiss_candidates=faiss_results,
            bm25_candidates=bm25_results,
        )
