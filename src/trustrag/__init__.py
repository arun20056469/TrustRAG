"""TrustRAG package: an evidence-driven RAG dataset chatbot.

Public entry points are re-exported here for convenience. Individual modules
remain importable for testing and composition.
"""

from __future__ import annotations

__version__ = "0.1.0"

from .config import AppConfig, get_config  # noqa: E402

__all__ = ["AppConfig", "get_config", "__version__"]
