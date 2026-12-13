"""FAISS-backed vector store with persistence.

Vectors are assumed to be L2-normalized (see :mod:`embeddings`), so the index
uses inner product which is equivalent to cosine similarity. The store persists
the FAISS index, the document metadata, the embedding model name, and a dataset
fingerprint so stale indexes can be detected and rebuilt.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import faiss
import numpy as np

from .models import Document, RetrievedDocument


def dataset_fingerprint(documents: list[Document], model_name: str) -> str:
    """Deterministic hash of document contents + embedding model name."""
    hasher = hashlib.sha256()
    hasher.update(model_name.encode("utf-8"))
    for doc in documents:
        hasher.update(doc.doc_id.encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(doc.text.encode("utf-8"))
        hasher.update(b"\x01")
    return hasher.hexdigest()


class VectorStore:
    """In-memory FAISS index plus the documents it indexes."""

    def __init__(self) -> None:
        self.index: faiss.Index | None = None
        self.documents: list[Document] = []
        self.model_name: str = ""
        self.fingerprint: str = ""

    def build(self, documents: list[Document], embeddings: np.ndarray, model_name: str) -> None:
        """Build a fresh index from documents and their embeddings."""
        if len(documents) != len(embeddings):
            raise ValueError(
                f"Document count ({len(documents)}) does not match embedding rows "
                f"({len(embeddings)})."
            )
        if len(documents) == 0:
            raise ValueError("Cannot build an index from zero documents.")

        embeddings = np.asarray(embeddings, dtype="float32")
        dim = embeddings.shape[1]

        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)

        self.index = index
        self.documents = list(documents)
        self.model_name = model_name
        self.fingerprint = dataset_fingerprint(documents, model_name)

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> list[RetrievedDocument]:
        """Return the top-K semantically similar documents."""
        if self.index is None:
            raise RuntimeError("Vector store is empty. Build or load an index first.")
        query = np.asarray(query_vector, dtype="float32").reshape(1, -1)
        top_k = max(1, min(top_k, len(self.documents)))
        scores, indices = self.index.search(query, top_k)

        results: list[RetrievedDocument] = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx < 0:
                continue
            results.append(
                RetrievedDocument(
                    document=self.documents[int(idx)],
                    score=float(score),
                    retriever="faiss",
                    rank=rank,
                )
            )
        return results

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save(self, index_path: str | Path, metadata_path: str | Path) -> None:
        if self.index is None:
            raise RuntimeError("Nothing to save: index has not been built.")
        index_path = Path(index_path)
        metadata_path = Path(metadata_path)
        index_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.parent.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(index_path))
        payload = {
            "model_name": self.model_name,
            "fingerprint": self.fingerprint,
            "dim": self.index.d,
            "count": len(self.documents),
            "documents": [doc.to_dict() for doc in self.documents],
        }
        metadata_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, index_path: str | Path, metadata_path: str | Path) -> "VectorStore":
        index_path = Path(index_path)
        metadata_path = Path(metadata_path)
        if not index_path.exists() or not metadata_path.exists():
            raise FileNotFoundError(
                f"Index or metadata not found ({index_path}, {metadata_path})."
            )

        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        store = cls()
        store.index = faiss.read_index(str(index_path))
        store.documents = [Document.from_dict(d) for d in payload["documents"]]
        store.model_name = payload.get("model_name", "")
        store.fingerprint = payload.get("fingerprint", "")
        return store

    def is_stale(self, documents: list[Document], model_name: str) -> bool:
        """Return True when a freshly-built index would differ from this one."""
        return dataset_fingerprint(documents, model_name) != self.fingerprint

    def __len__(self) -> int:
        return len(self.documents)
