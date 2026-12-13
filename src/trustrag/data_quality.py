"""Dataset quality analysis.

Reports missing values, exact duplicate rows, and malformed records without
silently discarding anything. The report is deterministic so it can be shown in
the UI and asserted in tests.
"""

from __future__ import annotations

import pandas as pd

from .data_loader import ColumnMapping, DataValidationError, validate_mapping
from .models import QualityReport


def _is_blank(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and pd.isna(value):
        return True
    if isinstance(value, str):
        return value.strip() == ""
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def analyze_quality(df: pd.DataFrame, mapping: ColumnMapping | None = None) -> QualityReport:
    """Analyze a loaded DataFrame and return a :class:`QualityReport`."""
    mapping = mapping or ColumnMapping()
    validate_mapping(df, mapping)

    total_rows = int(len(df))
    warnings: list[str] = []

    # Missing-value counts for every mapped column.
    missing_value_counts: dict[str, int] = {}
    for col in mapping.all_text_columns():
        count = int(df[col].map(_is_blank).sum())
        missing_value_counts[col] = count
        if count:
            warnings.append(f"Column '{col}' has {count} blank/missing value(s).")

    # Exact duplicate rows across the full dataset.
    duplicate_rows = int(df.duplicated().sum())
    if duplicate_rows:
        warnings.append(f"Found {duplicate_rows} exact duplicate row(s).")

    # Malformed rows: required fields blank on an otherwise present row.
    required_cols = [mapping.question, mapping.answer]
    malformed_mask = df[required_cols].apply(
        lambda row: any(_is_blank(v) for v in row), axis=1
    )
    malformed_rows = int(malformed_mask.sum())
    if malformed_rows:
        warnings.append(
            f"Found {malformed_rows} row(s) missing a required question/answer value."
        )

    valid_rows = total_rows - malformed_rows

    return QualityReport(
        total_rows=total_rows,
        valid_rows=max(valid_rows, 0),
        missing_value_counts=missing_value_counts,
        duplicate_rows=duplicate_rows,
        malformed_rows=malformed_rows,
        warnings=warnings,
    )


def ensure_indexable(report: QualityReport) -> None:
    """Raise if a dataset has no indexable rows at all."""
    if report.valid_rows <= 0:
        raise DataValidationError(
            "Dataset has no valid rows to index after quality checks."
        )
