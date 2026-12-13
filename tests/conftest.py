"""Shared pytest fixtures.

Tests must run fast and offline. Instead of downloading a real
Sentence-Transformer or calling Groq, we inject a deterministic hashed
bag-of-words embedding model and lightweight fake LLMs. The hashed model gives
sane lexical similarity (enough to exercise retrieval/gating), and the fakes let
us assert exact behaviour of the orchestration layer.
"""

from __future__ import annotations

import hashlib
import re

import numpy as np
import pytest

from trustrag.config import AppConfig
from trustrag.models import Document

TOKEN_RE = re.compile(r"[a-z0-9]+")


class HashEmbeddingModel:
    """Deterministic hashed bag-of-words embedding model (offline, fast)."""

    model_name = "hash-test"

    def __init__(self, dim: int = 2048) -> None:
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype="float32")
        for token in TOKEN_RE.findall(str(text).lower()):
            idx = int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dim
            vector[idx] += 1.0
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector /= norm
        return vector

    def encode_documents(self, texts):
        texts = list(texts)
        if not texts:
            return np.zeros((0, self.dim), dtype="float32")
        return np.vstack([self._vec(t) for t in texts])

    def encode_query(self, text: str) -> np.ndarray:
        return self._vec(text)

    # Signature-compatible with SentenceTransformer for EmbeddingModel injection.
    def encode(self, texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False):
        return self.encode_documents(texts)

    def get_sentence_embedding_dimension(self) -> int:
        return self.dim


class FakeLLM:
    """Echoes the top evidence record's answer with its source id."""

    name = "fake"

    def __init__(self) -> None:
        self.calls = 0

    def generate(self, question, documents):
        self.calls += 1
        top = documents[0]
        answer = top.metadata.get("answer") or top.text
        return f"{answer} [{top.record_id}]"


class RaisingLLM:
    name = "raising"

    def __init__(self) -> None:
        self.calls = 0

    def generate(self, question, documents):
        self.calls += 1
        from trustrag.llm import LLMError

        raise LLMError("simulated provider failure")


class BadCitationLLM:
    name = "badcitation"

    def generate(self, question, documents):
        return "Here is an answer [rec-9999]."


@pytest.fixture
def documents() -> list[Document]:
    return [
        Document(
            record_id="rec-0000",
            text="password reset settings security email link",
            metadata={"question": "How do I reset my password?", "answer": "Use Settings > Security."},
        ),
        Document(
            record_id="rec-0001",
            text="refund policy annual subscription money back days",
            metadata={"question": "What is the refund policy?", "answer": "Refund within 14 days."},
        ),
        Document(
            record_id="rec-0002",
            text="shipping international countries customs duties",
            metadata={"question": "Do you ship internationally?", "answer": "Yes to 40+ countries."},
        ),
        Document(
            record_id="rec-0003",
            text="support hours monday friday p1 incident",
            metadata={"question": "What are support hours?", "answer": "Mon-Fri 9 to 6 IST."},
        ),
    ]


@pytest.fixture
def config() -> AppConfig:
    return AppConfig(
        embedding_model="hash-test",
        top_k=5,
        rrf_k=60,
        evidence_threshold=0.30,
        candidate_pool=10,
        enable_hybrid=True,
        enable_reranker=False,
    )


@pytest.fixture
def embedding_model() -> HashEmbeddingModel:
    return HashEmbeddingModel()


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def sample_csv(tmp_path):
    path = tmp_path / "sample.csv"
    path.write_text(
        "category,question,answer\n"
        'A,"How do I reset my password?","Use Settings > Security."\n'
        'B,"Do you ship internationally?","Yes to 40+ countries."\n'
        'B,"Do you ship internationally?","Yes to 40+ countries."\n'
        'C,"","Missing answer text."\n'
        'D,"What is the refund policy?","Refund within 14 days."\n',
        encoding="utf-8",
    )
    return path
