"""Text normalization and dataset cleaning utilities."""

from __future__ import annotations

import re

import pandas as pd

from .data_loader import ColumnMapping, validate_mapping

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(text: object) -> str:
    """Collapse whitespace and strip, preserving factual meaning.

    Never lowercases or removes punctuation: those can carry meaning for
    identifiers, codes, and acronyms used in keyword lookup.
    """
    if text is None:
        return ""
    if isinstance(text, float) and pd.isna(text):
        return ""
    return _WHITESPACE_RE.sub(" ", str(text)).strip()


def clean_dataframe(df: pd.DataFrame, mapping: ColumnMapping | None = None) -> pd.DataFrame:
    """Return a cleaned copy: normalized text, blanks dropped, duplicates removed.

    Rows with a blank question or answer are removed (they cannot be indexed)
    and exact duplicate rows are dropped. The original DataFrame is not mutated.
    """
    mapping = mapping or ColumnMapping()
    validate_mapping(df, mapping)

    cleaned = df.copy()

    for col in mapping.all_text_columns():
        cleaned[col] = cleaned[col].map(normalize_text)

    # Drop rows where a required field ends up blank.
    required = [mapping.question, mapping.answer]
    non_blank = cleaned[required].apply(
        lambda row: all(str(v).strip() != "" for v in row), axis=1
    )
    cleaned = cleaned[non_blank]

    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    return cleaned
