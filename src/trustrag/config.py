"""Central configuration for TrustRAG.

Values come from environment variables (optionally loaded from a local ``.env``)
with safe defaults so the pipeline can be imported and tested without secrets.
The Groq API key is the only value that is *required* at generation time; it is
never logged or exposed by this module.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # python-dotenv is optional at import time
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - dependency declared in requirements
    load_dotenv = None  # type: ignore[assignment]

# Repo root = two levels up from this file (src/trustrag/config.py -> repo root)
REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv_once() -> None:
    if load_dotenv is None:
        return
    env_file = REPO_ROOT / ".env"
    if env_file.exists():
        load_dotenv(env_file, override=False)


def _get_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


# The exact refusal string required by the assignment. Do not paraphrase it.
FALLBACK_RESPONSE = "I could not find this information in the provided dataset."

# Distinct message for provider/API failures. These must NOT be shown as the
# dataset-unavailable fallback (they are service errors, not missing evidence).
SERVICE_ERROR_MESSAGE = (
    "The answer service is temporarily unavailable. Please try again shortly."
)


@dataclass
class AppConfig:
    """Runtime configuration resolved from environment variables."""

    groq_api_key: str = field(default="", repr=False)
    groq_model: str = "llama-3.3-70b-versatile"

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    top_k: int = 5
    rrf_k: int = 60
    evidence_threshold: float = 0.30
    candidate_pool: int = 20

    enable_hybrid: bool = True
    enable_reranker: bool = False

    index_dir: Path = REPO_ROOT / "indexes"
    data_dir: Path = REPO_ROOT / "data"

    # Standard refusal message, kept on the config for a single source of truth.
    fallback_response: str = FALLBACK_RESPONSE

    def require_api_key(self) -> str:
        """Return the API key or raise a clear error if it is missing."""
        if not self.groq_api_key:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Copy .env.example to .env and add your "
                "Groq API key before generating answers."
            )
        return self.groq_api_key

    def index_path(self, name: str = "faiss") -> Path:
        return self.index_dir / f"{name}.index"

    def metadata_path(self, name: str = "faiss") -> Path:
        return self.index_dir / f"{name}_meta.json"


def get_config() -> AppConfig:
    """Build an :class:`AppConfig` from the current environment."""
    _load_dotenv_once()
    index_dir = Path(os.getenv("INDEX_DIR", str(REPO_ROOT / "indexes")))
    data_dir = Path(os.getenv("DATA_DIR", str(REPO_ROOT / "data")))
    if not index_dir.is_absolute():
        index_dir = REPO_ROOT / index_dir
    if not data_dir.is_absolute():
        data_dir = REPO_ROOT / data_dir

    return AppConfig(
        groq_api_key=os.getenv("GROQ_API_KEY", ""),
        groq_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        embedding_model=os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ),
        top_k=_get_int("TOP_K", 5),
        rrf_k=_get_int("RRF_K", 60),
        evidence_threshold=_get_float("EVIDENCE_THRESHOLD", 0.30),
        candidate_pool=_get_int("CANDIDATE_POOL", 20),
        enable_hybrid=_get_bool("ENABLE_HYBRID", True),
        enable_reranker=_get_bool("ENABLE_RERANKER", False),
        index_dir=index_dir,
        data_dir=data_dir,
    )
