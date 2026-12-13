"""Tests for dataset loading and column mapping."""

from __future__ import annotations

import json

import pytest

from trustrag.data_loader import ColumnMapping, DataValidationError, load_dataset


def test_load_csv_success(sample_csv):
    df = load_dataset(sample_csv)
    assert len(df) == 5
    assert {"question", "answer"}.issubset(df.columns)


def test_load_json_success(tmp_path):
    path = tmp_path / "data.json"
    path.write_text(
        json.dumps(
            [
                {"q": "Hello?", "a": "World"},
                {"q": "Second?", "a": "Answer"},
            ]
        ),
        encoding="utf-8",
    )
    df = load_dataset(path, ColumnMapping(question="q", answer="a"))
    assert len(df) == 2


def test_missing_file_raises(tmp_path):
    with pytest.raises(DataValidationError):
        load_dataset(tmp_path / "nope.csv")


def test_empty_file_raises(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("", encoding="utf-8")
    with pytest.raises(DataValidationError):
        load_dataset(path)


def test_unsupported_type_raises(tmp_path):
    path = tmp_path / "data.txt"
    path.write_text("question,answer\n", encoding="utf-8")
    with pytest.raises(DataValidationError):
        load_dataset(path)


def test_missing_required_column_raises(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("foo,bar\n1,2\n", encoding="utf-8")
    with pytest.raises(DataValidationError):
        load_dataset(path)


def test_custom_mapping_resolves_columns(sample_csv):
    df = load_dataset(sample_csv, ColumnMapping(question="question", answer="answer"))
    assert "question" in df.columns
