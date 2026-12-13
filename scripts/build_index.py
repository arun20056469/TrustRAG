"""Build and persist the FAISS index for a dataset.

Usage:
    python scripts/build_index.py [--data PATH] [--question COL] [--answer COL] [--force]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from trustrag.config import get_config  # noqa: E402
from trustrag.data_loader import ColumnMapping  # noqa: E402
from trustrag.pipeline import build_pipeline  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the TrustRAG FAISS index.")
    parser.add_argument("--data", default=str(ROOT / "data" / "raw" / "company_faq.csv"))
    parser.add_argument("--question", default="question")
    parser.add_argument("--answer", default="answer")
    parser.add_argument("--force", action="store_true", help="Force a full rebuild.")
    args = parser.parse_args()

    config = get_config()
    mapping = ColumnMapping(question=args.question, answer=args.answer)
    pipeline = build_pipeline(
        data_path=args.data, mapping=mapping, config=config, force_rebuild=args.force
    )

    q = pipeline.quality
    print("Dataset quality:")
    print(f"  total rows     : {q.total_rows}")
    print(f"  valid rows     : {q.valid_rows}")
    print(f"  duplicate rows : {q.duplicate_rows}")
    print(f"  malformed rows : {q.malformed_rows}")
    print(f"Indexed documents: {len(pipeline.documents)}")
    print(f"Index saved to   : {config.index_path()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
