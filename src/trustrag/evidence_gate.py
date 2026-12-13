"""Evidence gate: decide whether retrieval is strong enough to answer.

A similarity score is a ranking signal, not a probability of correctness. The
gate therefore applies a configurable, calibrated threshold on the *semantic*
score and can also require that at least one candidate exists. When the gate is
closed, the chatbot returns the exact fallback without calling the LLM.
"""

from __future__ import annotations

from dataclasses import dataclass

from .models import RetrievedDocument


@dataclass
class GateDecision:
    sufficient: bool
    reason: str
    best_score: float

    def to_dict(self) -> dict:
        return {
            "sufficient": self.sufficient,
            "reason": self.reason,
            "best_score": round(self.best_score, 6),
        }


class EvidenceGate:
    """Threshold-based evidence sufficiency check."""

    def __init__(self, threshold: float = 0.30, min_candidates: int = 1) -> None:
        self.threshold = threshold
        self.min_candidates = min_candidates

    def evaluate(self, candidates: list[RetrievedDocument], best_semantic_score: float) -> GateDecision:
        if len(candidates) < self.min_candidates:
            return GateDecision(
                sufficient=False,
                reason="no_candidates",
                best_score=best_semantic_score,
            )
        if best_semantic_score < self.threshold:
            return GateDecision(
                sufficient=False,
                reason="below_threshold",
                best_score=best_semantic_score,
            )
        return GateDecision(
            sufficient=True,
            reason="sufficient_evidence",
            best_score=best_semantic_score,
        )
