"""High-level pipeline: dataset file -> quality report -> documents -> chatbot.

This is the glue the Streamlit app and CLI scripts use. It handles index
persistence and rebuild-on-change using the dataset fingerprint stored in the
vector index metadata.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .chatbot import TrustRAGChatbot
from .config import AppConfig, get_config
from .data_loader import ColumnMapping, load_dataset
from .data_quality import analyze_quality, ensure_indexable
from .document_builder import build_documents
from .embeddings import EmbeddingModel
from .models import Document, QualityReport
from .preprocessing import clean_dataframe
from .vector_store import VectorStore


@dataclass
class Pipeline:
    config: AppConfig
    documents: list[Document]
    quality: QualityReport
    chatbot: TrustRAGChatbot
    vector_store: VectorStore


def ingest(
    data_path: str | Path,
    mapping: ColumnMapping | None = None,
) -> tuple[list[Document], QualityReport]:
    """Load, qualify, clean, and build documents from a dataset file."""
    df = load_dataset(data_path, mapping)
    report = analyze_quality(df, mapping)
    ensure_indexable(report)
    cleaned = clean_dataframe(df, mapping)
    documents = build_documents(cleaned, mapping)
    if not documents:
        raise ValueError("No documents were produced from the dataset.")
    return documents, report


def load_or_build_store(
    documents: list[Document],
    config: AppConfig,
    force_rebuild: bool = False,
) -> VectorStore:
    """Load a persisted index if it matches the dataset, else rebuild and save."""
    index_path = config.index_path()
    meta_path = config.metadata_path()

    if not force_rebuild and index_path.exists() and meta_path.exists():
        try:
            store = VectorStore.load(index_path, meta_path)
            if not store.is_stale(documents, config.embedding_model):
                return store
        except Exception:  # noqa: BLE001 - corrupt index -> rebuild
            pass

    embedding_model = EmbeddingModel(config.embedding_model)
    vectors = embedding_model.encode_documents([d.text for d in documents])
    store = VectorStore()
    store.build(documents, vectors, config.embedding_model)
    store.save(index_path, meta_path)
    return store


def build_pipeline(
    data_path: str | Path,
    mapping: ColumnMapping | None = None,
    config: AppConfig | None = None,
    llm: object | None = None,
    force_rebuild: bool = False,
) -> Pipeline:
    """Build a ready-to-use chatbot pipeline from a dataset file."""
    config = config or get_config()
    documents, report = ingest(data_path, mapping)
    store = load_or_build_store(documents, config, force_rebuild=force_rebuild)
    chatbot = TrustRAGChatbot.from_vector_store(store, config=config, llm=llm)
    return Pipeline(
        config=config,
        documents=documents,
        quality=report,
        chatbot=chatbot,
        vector_store=store,
    )
