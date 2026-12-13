"""End-to-end Playwright test for the four-scene TrustRAG demo.

Excluded from the default test run (marker: e2e). Run explicitly with:

    python -m playwright install chromium
    python -m pytest -m e2e
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import record_demo as demo  # noqa: E402


@pytest.mark.e2e
def test_four_scene_demo_flow():
    port = 8510
    proc = demo._start_streamlit(port, force_offline=True)
    try:
        demo._wait_for_port(port)
        time.sleep(2)
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.goto(f"http://localhost:{port}", wait_until="domcontentloaded")
            page.get_by_text("TrustRAG — Advanced RAG Dataset Chatbot").wait_for(
                timeout=180000
            )
            page.wait_for_timeout(1500)

            # Scene 1: supported question -> grounded answer.
            demo._ask(page, "How do I reset my password?", expect_fallback=False, pause_ms=500)
            # Scene 2: unsupported question -> exact fallback.
            demo._ask(page, "Who won the 2022 FIFA World Cup?", expect_fallback=True, pause_ms=500)

            assert page.get_by_text(demo.FALLBACK_TEXT, exact=False).count() >= 1
            assert page.locator('[data-testid="stChatMessage"]').count() >= 4
            browser.close()
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except Exception:  # noqa: BLE001
                proc.kill()
