"""Optional Cross-Encoder reranking.

Reranking is intentionally bounded to a shortlist because cross-encoders are
expensive. It is disabled by default and should only be enabled when evaluation
shows a real precision/latency trade-off worth keeping (see plan.md Phase 6).
"""

from __future__ import annotations

from typing import Any

from .models import RetrievedDocument


class CrossEncoderReranker:
    """Wrap a sentence-transformers ``CrossEncoder`` for reranking candidates."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", model: Any | None = None) -> None:
        self.model_name = model_name
        self._model = model

    def _ensure_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedDocument],
        top_k: int | None = None,
    ) -> list[RetrievedDocument]:
        """Reorder candidates by cross-encoder relevance, preserving documents."""
        if not candidates:
            return []

        model = self._ensure_model()
        pairs = [(query, c.document.text) for c in candidates]
        scores = model.predict(pairs)

        reranked: list[RetrievedDocument] = []
        for rank, (candidate, score) in enumerate(
            sorted(zip(candidates, scores), key=lambda x: float(x[1]), reverse=True)
        ):
            reranked.append(
                RetrievedDocument(
                    document=candidate.document,
                    score=float(score),
                    retriever="rerank",
                    rank=rank,
                )
            )
        return reranked[:top_k] if top_k is not None else reranked
