"""Run the labelled evaluation suite and write a reproducible report.

Usage:
    python scripts/run_evaluation.py [--cases PATH] [--offline]

By default it uses the Groq LLM if GROQ_API_KEY is set; otherwise it falls back
to the offline extractive answerer so metrics can still be produced.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from trustrag.config import get_config  # noqa: E402
from trustrag.data_loader import ColumnMapping  # noqa: E402
from trustrag.evaluation import EvalCase, run_evaluation  # noqa: E402
from trustrag.llm import build_llm  # noqa: E402
from trustrag.pipeline import build_pipeline  # noqa: E402


def _load_cases(path: Path) -> tuple[list[EvalCase], str, str, str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    cases = [
        EvalCase(
            case_id=c["case_id"],
            question=c["question"],
            expected_source_ids=c.get("expected_source_ids", []),
            expected_fallback=c.get("expected_fallback", False),
            category=c.get("category", "general"),
        )
        for c in payload["cases"]
    ]
    dataset = payload.get("dataset", "data/raw/company_faq.csv")
    qcol = payload.get("question_column", "question")
    acol = payload.get("answer_column", "answer")
    return cases, dataset, qcol, acol


def _write_markdown(summary, meta: dict, out_path: Path) -> None:
    metrics = summary.metrics()
    lines = ["# TrustRAG Evaluation Report", ""]
    lines.append(f"Generated: {meta['generated_at']}")
    lines.append(f"Answer engine: {meta['engine']}")
    lines.append(f"Dataset: {meta['dataset']} · K={summary.k}")
    lines.append("")
    lines.append("## Summary metrics")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---|")
    for key, value in metrics.items():
        lines.append(f"| {key} | {value} |")
    lines.append("")
    lines.append("## Per-case results")
    lines.append("")
    lines.append("| Case | Category | Pass | Fallback | P@K | R@K | RR | nDCG | Retrieved |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for r in summary.results:
        lines.append(
            f"| {r.case_id} | {r.category} | {'✅' if r.passed else '❌'} | "
            f"{'yes' if r.used_fallback else 'no'} | {r.precision_at_k:.3f} | "
            f"{r.recall_at_k:.3f} | {r.reciprocal_rank:.3f} | {r.ndcg_at_k:.3f} | "
            f"{', '.join(r.retrieved_ids) or '-'} |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run TrustRAG evaluation suite.")
    parser.add_argument("--cases", default=str(ROOT / "data" / "eval_cases.json"))
    parser.add_argument("--offline", action="store_true", help="Force offline answerer.")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    cases, dataset, qcol, acol = _load_cases(Path(args.cases))
    config = get_config()
    allow_offline = args.offline or not config.groq_api_key
    llm = build_llm(config, allow_offline=allow_offline)
    engine = getattr(llm, "name", getattr(llm, "model", "groq"))

    dataset_path = ROOT / dataset if not Path(dataset).is_absolute() else Path(dataset)
    pipeline = build_pipeline(
        data_path=dataset_path,
        mapping=ColumnMapping(question=qcol, answer=acol),
        config=config,
        llm=llm,
    )

    summary = run_evaluation(pipeline.chatbot, cases, k=args.k)
    metrics = summary.metrics()

    reports_dir = ROOT / "reports"
    reports_dir.mkdir(exist_ok=True)
    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "engine": engine,
        "dataset": dataset,
    }

    payload = {"meta": meta, "metrics": metrics, "results": [r.to_dict() for r in summary.results]}
    (reports_dir / "eval_report.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _write_markdown(summary, meta, reports_dir / "eval_report.md")

    print("Evaluation summary:")
    for key, value in metrics.items():
        print(f"  {key:>20}: {value}")
    print(f"\nReport written to {reports_dir / 'eval_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
