"""Tests for retrieval metrics and the evaluation runner."""

from __future__ import annotations

from dataclasses import replace

from trustrag.chatbot import TrustRAGChatbot
from trustrag.evaluation import (
    EvalCase,
    ndcg_at_k,
    precision_at_k,
    reciprocal_rank,
    recall_at_k,
    run_evaluation,
)

from conftest import FakeLLM


def test_precision_at_k():
    assert precision_at_k(["a", "b", "c"], {"a", "c"}, k=3) == 2 / 3
    assert precision_at_k(["a", "b"], {"a"}, k=2) == 0.5


def test_recall_at_k():
    assert recall_at_k(["a", "b"], {"a", "z"}, k=2) == 0.5


def test_reciprocal_rank():
    assert reciprocal_rank(["b", "a", "c"], {"a"}) == 0.5
    assert reciprocal_rank(["x", "y"], {"a"}) == 0.0


def test_ndcg_at_k_bounds():
    assert ndcg_at_k(["a"], {"a"}, k=1) == 1.0
    assert ndcg_at_k(["x"], {"a"}, k=1) == 0.0


def _make_bot(documents, config, embedding_model):
    cfg = replace(config, evidence_threshold=0.2)
    return TrustRAGChatbot.from_documents(
        documents, config=cfg, llm=FakeLLM(), embedding_model=embedding_model
    )


def test_run_evaluation_summary(documents, config, embedding_model):
    bot = _make_bot(documents, config, embedding_model)
    cases = [
        EvalCase("c1", "How do I reset my password?", ["rec-0000"], False, "direct"),
        EvalCase("c2", "quantum chromodynamics", [], True, "out_of_dataset"),
    ]
    summary = run_evaluation(bot, cases, k=3)
    metrics = summary.metrics()

    assert metrics["count"] == 2
    assert set(metrics).issuperset(
        {"mrr", "mean_precision_at_k", "mean_recall_at_k", "fallback_accuracy"}
    )
    # Both cases should pass: one grounded answer, one correct refusal.
    assert metrics["passed"] == 2
