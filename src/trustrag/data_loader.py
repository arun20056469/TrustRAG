"""Load and validate CSV/JSON datasets for indexing.

The loader is deliberately strict: it fails with actionable errors instead of
silently producing a half-broken dataset. Column names are resolved through an
explicit mapping so callers can adapt arbitrary schemas.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


class DataValidationError(ValueError):
    """Raised when a dataset cannot be loaded or does not meet requirements."""


@dataclass
class ColumnMapping:
    """Maps logical fields to concrete dataset column names."""

    question: str = "question"
    answer: str = "answer"
    # Extra columns merged into the searchable text and preserved in metadata.
    extra_text_columns: tuple[str, ...] = ()

    def all_text_columns(self) -> list[str]:
        return [self.question, self.answer, *self.extra_text_columns]


def _read_csv(path: Path) -> pd.DataFrame:
    # utf-8-sig transparently handles a BOM if present.
    return pd.read_csv(path, encoding="utf-8-sig")


def _read_json(path: Path) -> pd.DataFrame:
    try:
        return pd.read_json(path)
    except ValueError:
        # Fall back to a JSON-lines style file.
        return pd.read_json(path, lines=True)


def load_dataset(
    path: str | Path,
    mapping: ColumnMapping | None = None,
) -> pd.DataFrame:
    """Load a CSV or JSON dataset into a DataFrame.

    Parameters
    ----------
    path:
        Filesystem path to a ``.csv`` or ``.json`` file.
    mapping:
        Optional :class:`ColumnMapping`. Defaults to ``question``/``answer``.

    Raises
    ------
    DataValidationError
        If the file is missing, empty, an unsupported type, or is missing any
        of the required mapped columns.
    """
    path = Path(path)
    mapping = mapping or ColumnMapping()

    if not path.exists():
        raise DataValidationError(f"Dataset file not found: {path}")
    if path.stat().st_size == 0:
        raise DataValidationError(f"Dataset file is empty: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = _read_csv(path)
    elif suffix == ".json":
        df = _read_json(path)
    else:
        raise DataValidationError(
            f"Unsupported file type '{suffix}'. Only .csv and .json are supported."
        )

    if df.empty:
        raise DataValidationError(f"Dataset contains no rows: {path}")

    required = [mapping.question, mapping.answer]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise DataValidationError(
            f"Missing required column(s) {missing}. "
            f"Available columns: {list(df.columns)}. "
            "Provide a ColumnMapping to point at the right fields."
        )

    return df


def validate_mapping(df: pd.DataFrame, mapping: ColumnMapping) -> None:
    """Ensure every text column referenced by the mapping exists."""
    missing = [c for c in mapping.all_text_columns() if c not in df.columns]
    if missing:
        raise DataValidationError(
            f"Mapping references missing column(s): {missing}. "
            f"Available columns: {list(df.columns)}"
        )
