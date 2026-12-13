"""Shared dataclasses used across the TrustRAG pipeline.

Keeping these in one place avoids circular imports and gives every layer a
single, documented contract for the data it passes around.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Document:
    """A single searchable unit derived from one dataset row.

    ``record_id`` always maps back to the original dataset row. ``chunk_id``
    identifies the chunk within that record (``0`` for un-chunked short rows).
    """

    record_id: str
    text: str
    chunk_id: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def doc_id(self) -> str:
        """A stable, unique id for this document/chunk."""
        return f"{self.record_id}#{self.chunk_id}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "text": self.text,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Document":
        return cls(
            record_id=str(data["record_id"]),
            text=data["text"],
            chunk_id=int(data.get("chunk_id", 0)),
            metadata=data.get("metadata", {}) or {},
        )


@dataclass
class RetrievedDocument:
    """A document returned from retrieval with its score and provenance."""

    document: Document
    score: float
    retriever: str = "hybrid"
    rank: int = 0

    @property
    def record_id(self) -> str:
        return self.document.record_id

    def to_debug_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.document.doc_id,
            "record_id": self.document.record_id,
            "score": round(self.score, 6),
            "retriever": self.retriever,
            "rank": self.rank,
        }


@dataclass
class QualityReport:
    """Outcome of dataset quality analysis."""

    total_rows: int
    valid_rows: int
    missing_value_counts: dict[str, int] = field(default_factory=dict)
    duplicate_rows: int = 0
    malformed_rows: int = 0
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_rows": self.total_rows,
            "valid_rows": self.valid_rows,
            "missing_value_counts": self.missing_value_counts,
            "duplicate_rows": self.duplicate_rows,
            "malformed_rows": self.malformed_rows,
            "warnings": list(self.warnings),
        }


@dataclass
class ChatResult:
    """The full result of one question/answer turn."""

    answer: str
    sources: list[RetrievedDocument] = field(default_factory=list)
    used_fallback: bool = False
    error: str | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "sources": [s.to_debug_dict() for s in self.sources],
            "used_fallback": self.used_fallback,
            "error": self.error,
            "diagnostics": self.diagnostics,
        }
