"""Sentence-Transformer embedding wrapper.

The model is loaded lazily because loading is slow and requires the weights to
be available. Normalized vectors are produced so inner-product (FAISS
``IndexFlatIP``) equals cosine similarity. A pre-built ``model`` can be injected
for fast, network-free tests.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np


class EmbeddingModel:
    """Thin wrapper around a sentence-transformers model."""

    def __init__(self, model_name: str, model: Any | None = None) -> None:
        self.model_name = model_name
        self._model = model
        self._dim: int | None = None
        if model is not None:
            self._dim = self._infer_dim(model)

    @staticmethod
    def _infer_dim(model: Any) -> int | None:
        # Newer sentence-transformers renamed this method; support both.
        for attr in ("get_embedding_dimension", "get_sentence_embedding_dimension"):
            dim = getattr(model, attr, None)
            if callable(dim):
                try:
                    return int(dim())
                except Exception:  # pragma: no cover - best effort
                    continue
        return None

    def _ensure_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
            self._dim = self._infer_dim(self._model)
        return self._model

    @property
    def dim(self) -> int:
        if self._dim is None:
            self._ensure_model()
        assert self._dim is not None, "Embedding dimension could not be determined."
        return self._dim

    def _encode(self, texts: Sequence[str], normalize: bool) -> np.ndarray:
        model = self._ensure_model()
        vectors = model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=normalize,
            show_progress_bar=False,
        )
        vectors = np.asarray(vectors, dtype="float32")
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        return vectors

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Encode documents into a normalized ``(n, dim)`` float32 matrix."""
        if not texts:
            return np.zeros((0, self.dim), dtype="float32")
        return self._encode(texts, normalize=True)

    def encode_query(self, text: str) -> np.ndarray:
        """Encode a single query into a normalized ``(dim,)`` float32 vector."""
        vector = self._encode([text], normalize=True)
        return vector[0]

    def is_loaded(self) -> bool:
        return self._model is not None
