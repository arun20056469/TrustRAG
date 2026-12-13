"""Answer validation: ensure cited sources were actually retrieved.

This is a deterministic, cheap check. It does not try to prove the answer is
correct (LLM-as-judge is imperfect), but it *does* catch fabricated citations by
rejecting any cited source id that was not in the retrieved evidence.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .models import Document

_CITATION_RE = re.compile(r"\[(rec-\d+)\]", re.IGNORECASE)


@dataclass
class ValidationResult:
    valid: bool
    cited_ids: set[str] = field(default_factory=set)
    unknown_ids: set[str] = field(default_factory=set)
    reason: str = ""

    def to_dict(self) -> dict:
        return {
            "valid": self.valid,
            "cited_ids": sorted(self.cited_ids),
            "unknown_ids": sorted(self.unknown_ids),
            "reason": self.reason,
        }


def extract_citations(answer: str) -> set[str]:
    """Return the lowercased record ids cited in ``answer``."""
    return {match.lower() for match in _CITATION_RE.findall(answer or "")}


def validate_answer(answer: str, retrieved: list[Document]) -> ValidationResult:
    """Validate that every cited source id was actually retrieved.

    A citation to an id that was *not* retrieved makes the answer invalid
    (possible fabrication). No citations is allowed but flagged in the reason so
    the UI can still display the retrieved sources.
    """
    retrieved_ids = {doc.record_id.lower() for doc in retrieved}
    cited_ids = extract_citations(answer)
    unknown_ids = cited_ids - retrieved_ids

    if unknown_ids:
        return ValidationResult(
            valid=False,
            cited_ids=cited_ids,
            unknown_ids=unknown_ids,
            reason="cited_source_not_retrieved",
        )

    if not cited_ids:
        return ValidationResult(
            valid=True,
            cited_ids=set(),
            unknown_ids=set(),
            reason="no_citations_present",
        )

    return ValidationResult(
        valid=True,
        cited_ids=cited_ids,
        unknown_ids=set(),
        reason="citations_valid",
    )
