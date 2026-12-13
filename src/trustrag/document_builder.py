"""Build searchable :class:`Document` objects from a cleaned DataFrame.

Every document keeps a stable ``record_id`` that maps back to the original row,
plus a ``chunk_id`` for long records. Short FAQ rows become a single document.
"""

from __future__ import annotations

import pandas as pd

from .data_loader import ColumnMapping, validate_mapping
from .models import Document


def _compose_text(row: pd.Series, mapping: ColumnMapping) -> str:
    parts: list[str] = []
    for col in mapping.all_text_columns():
        value = row.get(col)
        if value is None:
            continue
        text = str(value).strip()
        if text:
            parts.append(text)
    return " ".join(parts)


def _chunk_text(text: str, max_chars: int, overlap: int) -> list[str]:
    """Split text into chunks of at most ``max_chars`` with small overlap."""
    if max_chars <= 0 or len(text) <= max_chars:
        return [text]
    overlap = max(0, min(overlap, max_chars - 1))
    chunks: list[str] = []
    start = 0
    step = max_chars - overlap
    while start < len(text):
        end = min(start + max_chars, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start += step
    return chunks or [text]


def build_documents(
    df: pd.DataFrame,
    mapping: ColumnMapping | None = None,
    max_chars: int = 1000,
    overlap: int = 100,
) -> list[Document]:
    """Convert a cleaned DataFrame into a list of :class:`Document` objects."""
    mapping = mapping or ColumnMapping()
    validate_mapping(df, mapping)

    documents: list[Document] = []
    for position, (_, row) in enumerate(df.iterrows()):
        record_id = f"rec-{position:04d}"
        text = _compose_text(row, mapping)
        if not text:
            continue

        metadata: dict = {
            "row_number": position,
            "question": str(row.get(mapping.question, "")).strip(),
            "answer": str(row.get(mapping.answer, "")).strip(),
        }
        # Preserve extra columns for display/diagnostics.
        for col in mapping.extra_text_columns:
            metadata[col] = str(row.get(col, "")).strip()

        chunks = _chunk_text(text, max_chars=max_chars, overlap=overlap)
        for chunk_id, chunk in enumerate(chunks):
            documents.append(
                Document(
                    record_id=record_id,
                    chunk_id=chunk_id,
                    text=chunk,
                    metadata=dict(metadata),
                )
            )

    return documents
