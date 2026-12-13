"""Evaluation: retrieval metrics and answer-behaviour checks.

All metrics are computed from executed runs on a labelled test set, never
asserted. Retrieval quality uses Precision@K, Recall@K, MRR, and nDCG@K.
Answer behaviour checks include fallback correctness and groundedness (a
supported question must be answered; an unsupported one must refuse).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable

from .config import FALLBACK_RESPONSE


@dataclass
class EvalCase:
    """A single labelled evaluation case."""

    case_id: str
    question: str
    expected_source_ids: list[str] = field(default_factory=list)
    expected_fallback: bool = False
    category: str = "general"


@dataclass
class EvalResult:
    case_id: str
    category: str
    question: str
    answer: str
    used_fallback: bool
    expected_fallback: bool
    retrieved_ids: list[str]
    precision_at_k: float
    recall_at_k: float
    reciprocal_rank: float
    ndcg_at_k: float
    fallback_correct: bool
    passed: bool
    notes: str = ""

    def to_dict(self) -> dict:
        return {
            "case_id": self.case_id,
            "category": self.category,
            "question": self.question,
            "answer": self.answer,
            "used_fallback": self.used_fallback,
            "expected_fallback": self.expected_fallback,
            "retrieved_ids": self.retrieved_ids,
            "precision_at_k": round(self.precision_at_k, 4),
            "recall_at_k": round(self.recall_at_k, 4),
            "reciprocal_rank": round(self.reciprocal_rank, 4),
            "ndcg_at_k": round(self.ndcg_at_k, 4),
            "fallback_correct": self.fallback_correct,
            "passed": self.passed,
            "notes": self.notes,
        }


@dataclass
class EvalSummary:
    results: list[EvalResult]
    k: int

    def metrics(self) -> dict:
        n = len(self.results)
        if n == 0:
            return {"count": 0}
        return {
            "count": n,
            "k": self.k,
            "passed": sum(r.passed for r in self.results),
            "pass_rate": round(sum(r.passed for r in self.results) / n, 4),
            "mean_precision_at_k": round(sum(r.precision_at_k for r in self.results) / n, 4),
            "mean_recall_at_k": round(sum(r.recall_at_k for r in self.results) / n, 4),
            "mrr": round(sum(r.reciprocal_rank for r in self.results) / n, 4),
            "mean_ndcg_at_k": round(sum(r.ndcg_at_k for r in self.results) / n, 4),
            "fallback_accuracy": round(
                sum(r.fallback_correct for r in self.results) / n, 4
            ),
        }


# ---------------------------------------------------------------------- #
# Metric primitives
# ---------------------------------------------------------------------- #
def precision_at_k(retrieved: list[str], relevant: Iterable[str], k: int) -> float:
    if k <= 0:
        return 0.0
    relevant_set = set(relevant)
    top = retrieved[:k]
    hits = sum(1 for doc_id in top if doc_id in relevant_set)
    return hits / k


def recall_at_k(retrieved: list[str], relevant: Iterable[str], k: int) -> float:
    relevant_set = set(relevant)
    if not relevant_set:
        return 0.0
    top = retrieved[:k]
    hits = sum(1 for doc_id in top if doc_id in relevant_set)
    return hits / len(relevant_set)


def reciprocal_rank(retrieved: list[str], relevant: Iterable[str]) -> float:
    relevant_set = set(relevant)
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: list[str], relevant: Iterable[str], k: int) -> float:
    relevant_set = set(relevant)
    if not relevant_set or k <= 0:
        return 0.0

    dcg = 0.0
    for i, doc_id in enumerate(retrieved[:k]):
        if doc_id in relevant_set:
            dcg += 1.0 / math.log2(i + 2)

    ideal_hits = min(len(relevant_set), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


# ---------------------------------------------------------------------- #
# Case runner
# ---------------------------------------------------------------------- #
def evaluate_case(chatbot, case: EvalCase, k: int = 5) -> EvalResult:
    """Run one case through the chatbot and score it."""
    result = chatbot.ask(case.question, top_k=k)
    retrieved_ids = [s.record_id for s in result.sources]

    # When fallback is expected there is no expected source to match.
    p = precision_at_k(retrieved_ids, case.expected_source_ids, k) if case.expected_source_ids else 0.0
    r = recall_at_k(retrieved_ids, case.expected_source_ids, k) if case.expected_source_ids else 0.0
    rr = reciprocal_rank(retrieved_ids, case.expected_source_ids) if case.expected_source_ids else 0.0
    ndcg = ndcg_at_k(retrieved_ids, case.expected_source_ids, k) if case.expected_source_ids else 0.0

    fallback_correct = result.used_fallback == case.expected_fallback

    if case.expected_fallback:
        passed = fallback_correct
        notes = "" if passed else "Expected refusal but got an answer."
    else:
        answered = not result.used_fallback and result.answer.strip() != ""
        retrieval_hit = bool(set(retrieved_ids) & set(case.expected_source_ids))
        passed = answered and fallback_correct and (retrieval_hit or not case.expected_source_ids)
        notes = "" if passed else "Expected a grounded answer with the right sources."

    return EvalResult(
        case_id=case.case_id,
        category=case.category,
        question=case.question,
        answer=result.answer,
        used_fallback=result.used_fallback,
        expected_fallback=case.expected_fallback,
        retrieved_ids=retrieved_ids,
        precision_at_k=p,
        recall_at_k=r,
        reciprocal_rank=rr,
        ndcg_at_k=ndcg,
        fallback_correct=fallback_correct,
        passed=passed,
        notes=notes,
    )


def run_evaluation(chatbot, cases: list[EvalCase], k: int = 5) -> EvalSummary:
    """Run every case and aggregate metrics."""
    results = [evaluate_case(chatbot, case, k=k) for case in cases]
    return EvalSummary(results=results, k=k)
