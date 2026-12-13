"""Tests for BM25 keyword retrieval and RRF hybrid fusion."""

from __future__ import annotations

import numpy as np

from trustrag.hybrid_retriever import HybridRetriever, reciprocal_rank_fusion
from trustrag.keyword_retriever import KeywordRetriever, tokenize
from trustrag.models import Document, RetrievedDocument
from trustrag.vector_store import VectorStore


def test_tokenize_keeps_identifiers():
    assert tokenize("ERR-503 reset API") == ["err", "503", "reset", "api"]


def test_bm25_finds_keyword_match(documents):
    retriever = KeywordRetriever(documents)
    results = retriever.search("refund policy", top_k=3)
    assert results
    assert results[0].record_id == "rec-0001"


def test_bm25_returns_empty_for_unrelated(documents):
    retriever = KeywordRetriever(documents)
    assert retriever.search("quantum chromodynamics", top_k=3) == []


def _rd(record_id, score, retriever, rank):
    return RetrievedDocument(
        document=Document(record_id=record_id, text=record_id),
        score=score,
        retriever=retriever,
        rank=rank,
    )


def test_rrf_prefers_docs_in_both_lists():
    faiss = [_rd("rec-0001", 0.9, "faiss", 0), _rd("rec-0000", 0.8, "faiss", 1)]
    bm25 = [_rd("rec-0000", 5.0, "bm25", 0), _rd("rec-0002", 1.0, "bm25", 1)]
    fused = reciprocal_rank_fusion([faiss, bm25], k=60, top_k=3)
    # rec-0000 appears in both lists, so it should rank first.
    assert fused[0].record_id == "rec-0000"
    assert fused[0].retriever == "hybrid"


def test_hybrid_retriever_outcome(documents, embedding_model):
    vectors = embedding_model.encode_documents([d.text for d in documents])
    store = VectorStore()
    store.build(documents, vectors, embedding_model.model_name)
    keyword = KeywordRetriever(documents)
    retriever = HybridRetriever(store, embedding_model, keyword, rrf_k=60, candidate_pool=10)

    outcome = retriever.retrieve("refund policy", top_k=2)
    assert outcome.results
    assert outcome.best_semantic_score >= 0.0
    assert outcome.faiss_candidates
    assert "num_fused" in outcome.diagnostics()


def test_hybrid_disabled_returns_semantic_only(documents, embedding_model):
    vectors = embedding_model.encode_documents([d.text for d in documents])
    store = VectorStore()
    store.build(documents, vectors, embedding_model.model_name)
    keyword = KeywordRetriever(documents)
    retriever = HybridRetriever(store, embedding_model, keyword, enable_hybrid=False)

    outcome = retriever.retrieve("refund policy", top_k=2)
    assert outcome.bm25_candidates == []
    assert all(r.retriever == "faiss" for r in outcome.results)
