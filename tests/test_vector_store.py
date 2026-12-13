"""Tests for the FAISS vector store: build, search, persistence, staleness."""

from __future__ import annotations

import numpy as np

from trustrag.vector_store import dataset_fingerprint, VectorStore


def _docs():
    from trustrag.models import Document

    return [
        Document(record_id="rec-0000", text="alpha beta gamma"),
        Document(record_id="rec-0001", text="delta epsilon zeta"),
    ]


def test_build_and_search_returns_correct_record():
    docs = _docs()
    vectors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype="float32")
    store = VectorStore()
    store.build(docs, vectors, "test-model")

    results = store.search(np.array([1.0, 0.0], dtype="float32"), top_k=1)
    assert len(results) == 1
    assert results[0].record_id == "rec-0000"


def test_save_and_load_roundtrip(tmp_path):
    docs = _docs()
    vectors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype="float32")
    store = VectorStore()
    store.build(docs, vectors, "test-model")

    index_path = tmp_path / "faiss.index"
    meta_path = tmp_path / "meta.json"
    store.save(index_path, meta_path)
    assert index_path.exists() and meta_path.exists()

    loaded = VectorStore.load(index_path, meta_path)
    assert len(loaded) == 2
    assert loaded.model_name == "test-model"
    assert loaded.fingerprint == store.fingerprint
    assert loaded.documents[0].record_id == "rec-0000"


def test_staleness_detection():
    docs = _docs()
    vectors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype="float32")
    store = VectorStore()
    store.build(docs, vectors, "test-model")

    assert not store.is_stale(docs, "test-model")
    assert store.is_stale(docs, "different-model")

    changed = _docs()
    changed[0].text = "totally different text"
    assert store.is_stale(changed, "test-model")


def test_fingerprint_is_deterministic():
    docs = _docs()
    assert dataset_fingerprint(docs, "m") == dataset_fingerprint(list(docs), "m")
