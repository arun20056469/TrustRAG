"""Capture README screenshots from the running app with Playwright.

Produces:
    screenshots/01_dataset_quality.png
    screenshots/02_supported_answer.png
    screenshots/03_unsupported_fallback.png
"""

from __future__ import annotations

import time
from pathlib import Path

from playwright.sync_api import sync_playwright

from record_demo import (
    ROOT,
    _ask,
    _open_tab,
    _start_streamlit,
    _wait_for_port,
)

SHOTS_DIR = ROOT / "screenshots"


def main() -> int:
    port = 8506
    SHOTS_DIR.mkdir(exist_ok=True)
    proc = _start_streamlit(port, force_offline=True)
    try:
        _wait_for_port(port)
        time.sleep(3)
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.goto(f"http://localhost:{port}", wait_until="domcontentloaded")
            page.get_by_text("TrustRAG — Advanced RAG Dataset Chatbot").wait_for(timeout=180000)
            page.wait_for_timeout(2500)

            _open_tab(page, "Dataset quality", pause_ms=2500)
            page.screenshot(path=str(SHOTS_DIR / "01_dataset_quality.png"))
            _open_tab(page, "Chat", pause_ms=1000)

            _ask(page, "How do I reset my password?", expect_fallback=False, pause_ms=2000)
            page.screenshot(path=str(SHOTS_DIR / "02_supported_answer.png"))

            _ask(page, "Who won the 2022 FIFA World Cup?", expect_fallback=True, pause_ms=2000)
            page.screenshot(path=str(SHOTS_DIR / "03_unsupported_fallback.png"))

            browser.close()
        print(f"[shots] saved to {SHOTS_DIR}")
        return 0
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except Exception:  # noqa: BLE001
                proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
