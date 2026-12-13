"""Tests for dataset quality analysis."""

from __future__ import annotations

import pandas as pd
import pytest

from trustrag.data_loader import DataValidationError
from trustrag.data_quality import analyze_quality, ensure_indexable


def test_quality_detects_duplicates_and_malformed():
    df = pd.DataFrame(
        {
            "question": ["Q1", "Q1", "", "Q3"],
            "answer": ["A1", "A1", "A2", ""],
        }
    )
    report = analyze_quality(df)
    assert report.total_rows == 4
    assert report.duplicate_rows >= 1
    assert report.malformed_rows == 2
    assert report.valid_rows == 2
    assert report.warnings


def test_missing_values_counted():
    df = pd.DataFrame({"question": ["Q1", None, ""], "answer": ["A1", "A2", "A3"]})
    report = analyze_quality(df)
    assert report.missing_value_counts["question"] == 2


def test_clean_dataset_has_no_warnings():
    df = pd.DataFrame({"question": ["Q1", "Q2"], "answer": ["A1", "A2"]})
    report = analyze_quality(df)
    assert report.warnings == []
    assert report.malformed_rows == 0
    assert report.valid_rows == 2


def test_ensure_indexable_raises_when_empty():
    report = analyze_quality(pd.DataFrame({"question": [""], "answer": [""]}))
    with pytest.raises(DataValidationError):
        ensure_indexable(report)
