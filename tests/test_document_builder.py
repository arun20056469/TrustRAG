"""Tests for document creation, stable ids, and chunking."""

from __future__ import annotations

import pandas as pd

from trustrag.data_loader import ColumnMapping
from trustrag.document_builder import build_documents


def test_documents_have_stable_mapping():
    df = pd.DataFrame(
        {
            "category": ["A", "B"],
            "question": ["Q1", "Q2"],
            "answer": ["A1", "A2"],
        }
    )
    docs = build_documents(df, ColumnMapping(extra_text_columns=("category",)))
    assert docs[0].record_id == "rec-0000"
    assert docs[1].record_id == "rec-0001"
    assert docs[0].chunk_id == 0
    assert "Q1" in docs[0].text and "A1" in docs[0].text
    assert docs[0].metadata["category"] == "A"
    assert docs[0].metadata["row_number"] == 0


def test_long_text_is_chunked_with_parent_id():
    long_answer = "word " * 500
    df = pd.DataFrame({"question": ["Q"], "answer": [long_answer]})
    docs = build_documents(df, max_chars=200, overlap=20)
    assert len(docs) > 1
    assert all(d.record_id == "rec-0000" for d in docs)
    assert [d.chunk_id for d in docs] == list(range(len(docs)))
    assert len({d.doc_id for d in docs}) == len(docs)


def test_empty_text_rows_skipped():
    df = pd.DataFrame({"question": ["", "Q2"], "answer": ["", "A2"]})
    docs = build_documents(df)
    assert len(docs) == 1
    assert docs[0].record_id == "rec-0001"
