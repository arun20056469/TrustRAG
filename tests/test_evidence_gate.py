"""Tests for the evidence gate and answer validator."""

from __future__ import annotations

from trustrag.answer_validator import extract_citations, validate_answer
from trustrag.evidence_gate import EvidenceGate
from trustrag.models import Document, RetrievedDocument


def _candidates():
    return [
        RetrievedDocument(document=Document(record_id="rec-0000", text="x"), score=0.8, rank=0)
    ]


def test_gate_opens_above_threshold():
    gate = EvidenceGate(threshold=0.30)
    decision = gate.evaluate(_candidates(), best_semantic_score=0.75)
    assert decision.sufficient is True


def test_gate_closes_below_threshold():
    gate = EvidenceGate(threshold=0.30)
    decision = gate.evaluate(_candidates(), best_semantic_score=0.10)
    assert decision.sufficient is False
    assert decision.reason == "below_threshold"


def test_gate_closes_with_no_candidates():
    gate = EvidenceGate(threshold=0.30)
    decision = gate.evaluate([], best_semantic_score=0.0)
    assert decision.sufficient is False
    assert decision.reason == "no_candidates"


def test_extract_citations():
    assert extract_citations("Answer [rec-0001] and [REC-0002].") == {"rec-0001", "rec-0002"}


def test_validate_valid_citation():
    docs = [Document(record_id="rec-0000", text="x")]
    result = validate_answer("Use X [rec-0000].", docs)
    assert result.valid is True
    assert result.reason == "citations_valid"


def test_validate_unknown_citation_fails():
    docs = [Document(record_id="rec-0000", text="x")]
    result = validate_answer("Use X [rec-9999].", docs)
    assert result.valid is False
    assert "rec-9999" in result.unknown_ids


def test_validate_no_citation_allowed():
    docs = [Document(record_id="rec-0000", text="x")]
    result = validate_answer("Use X.", docs)
    assert result.valid is True
    assert result.reason == "no_citations_present"
