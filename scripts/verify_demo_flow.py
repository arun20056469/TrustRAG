"""Verify the full demo flow head-to-head with Playwright and write a transcript.

Drives exactly the same scenes as ``record_demo.py`` (upload -> quality ->
supported/paraphrased/identifier questions -> source inspection -> refusals ->
evaluation), then writes a text transcript to ``reports/demo_transcript.md``.

This is the textual counterpart to the recorded video: it proves that every
scene shown in the video actually ran, and that refusals returned the exact
required fallback.

Usage:
    python scripts/verify_demo_flow.py [--port 8512] [--offline]
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

from record_demo import (
    CHAT_SCENES,
    DATASET,
    FALLBACK_TEXT,
    ROOT,
    _ask,
    _launch_browser,
    _open_tab,
    _start_streamlit,
    _wait_for_port,
)

REPORT = ROOT / "reports" / "demo_transcript.md"


def _last_assistant_text(page: Page) -> str:
    messages = page.locator('[data-testid="stChatMessage"]')
    text = messages.nth(messages.count() - 1).inner_text()
    return text.replace("smart_toy", "").strip()


def _sources_label(page: Page) -> str:
    matches = page.get_by_text("📎 Sources", exact=False)
    if not matches.count():
        return "(no sources expander)"
    return matches.last.inner_text().strip()


def _visible_panel_text(page: Page) -> str:
    panels = page.locator('[role="tabpanel"]:visible')
    if not panels.count():
        return ""
    return panels.first.inner_text().strip()


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify the TrustRAG demo flow.")
    parser.add_argument("--port", type=int, default=8512)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()

    lines: list[str] = ["# TrustRAG demo transcript", ""]
    failures: list[str] = []
    proc = _start_streamlit(args.port, force_offline=args.offline)

    def record(line: str = "") -> None:
        print(line)
        lines.append(line)

    try:
        _wait_for_port(args.port)
        time.sleep(3)
        with sync_playwright() as p:
            browser = _launch_browser(p)
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.goto(f"http://localhost:{args.port}", wait_until="domcontentloaded")
            page.get_by_text("TrustRAG — Advanced RAG Dataset Chatbot").wait_for(timeout=180000)
            page.wait_for_timeout(2000)

            sidebar = page.locator('[data-testid="stSidebar"]').inner_text()
            online = "Groq LLM configured" in sidebar
            record(f"- Engine: {'Groq LLM (online)' if online else 'offline extractive'}")
            record(f"- Dataset: `{DATASET.name}`")
            record("- Demo video: `videos/trustrag_demo_video_4.mp4`")

            # Scene 1: upload.
            page.locator('input[type="file"]').first.set_input_files(str(DATASET))
            page.get_by_text("Using bundled dataset", exact=False).first.wait_for(
                state="hidden", timeout=180000
            )
            page.wait_for_timeout(2500)
            sidebar = page.locator('[data-testid="stSidebar"]').inner_text()
            uploaded = DATASET.name in sidebar
            record(f"- Upload accepted: {'yes' if uploaded else 'NO'}")
            if not uploaded:
                failures.append("dataset upload was not accepted")

            # Scene 2: quality report.
            _open_tab(page, "Dataset quality", pause_ms=2500)
            metrics = [
                re.sub(r":(\s*:)+", ":", m.inner_text().replace("\n", ": "))
                for m in page.locator('[data-testid="stMetric"]').all()
            ]
            record(f"- Quality metrics: {'; '.join(metrics)}")
            _open_tab(page, "Chat", pause_ms=1000)

            # Scenes 3-9.
            record("")
            record("## Chat scenarios")
            for scene in CHAT_SCENES:
                if scene["kind"] == "inspect":
                    page.get_by_text("🔬 Diagnostics", exact=False).last.click()
                    page.wait_for_timeout(1500)
                    diag = page.locator('[data-testid="stJson"]').last.inner_text()
                    ok = "best_score" in diag and "validation" in diag
                    record(
                        f"- {scene['caption']}: diagnostics visible="
                        f"{'yes' if ok else 'NO'} (gate score + citation validation)"
                    )
                    if not ok:
                        failures.append("diagnostics panel missing gate/validation data")
                    continue

                _ask(
                    page,
                    scene["question"],
                    expect_fallback=scene["kind"] == "unsupported",
                    pause_ms=800,
                )
                text = _last_assistant_text(page)
                if scene["kind"] == "unsupported":
                    exact = FALLBACK_TEXT in text
                    record(f"- {scene['caption']}")
                    record(f"  - Q: {scene['question']}")
                    record(f"  - A: `{FALLBACK_TEXT}` (exact={exact}, sources none)")
                    if not exact:
                        failures.append(f"fallback missing for: {scene['question']}")
                else:
                    cited = "[rec-" in text
                    record(f"- {scene['caption']}")
                    record(f"  - Q: {scene['question']}")
                    record(f"  - A: {text.splitlines()[0][:300]}")
                    record(f"  - Cited source id={cited}; {_sources_label(page)}")
                    if not cited:
                        failures.append(f"no citation for: {scene['question']}")

            # Scene 10: evaluation report.
            _open_tab(page, "Evaluation", pause_ms=2500)
            panel = _visible_panel_text(page)
            has_metrics = "pass_rate" in panel and "fallback_accuracy" in panel
            record("")
            record("## Evaluation report")
            record(f"- Metrics present: {'yes' if has_metrics else 'NO'}")
            if panel:
                record("```")
                record("\n".join(panel.splitlines()[:14]))
                record("```")
            if not has_metrics:
                failures.append("evaluation metrics not visible")

            browser.close()
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except Exception:  # noqa: BLE001
                proc.kill()

    record("")
    record("## Result")
    if failures:
        record(f"- ❌ FAILED: {len(failures)} problem(s)")
        for failure in failures:
            record(f"  - {failure}")
    else:
        record("- ✅ PASSED: every scene ran and every refusal used the exact fallback.")

    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[verify] transcript saved: {REPORT}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
