"""Record the TrustRAG demo video with Playwright (the "video 4" scenario).

Starts the Streamlit app, drives the full demo end to end, and records the
browser to a WebM file (converted to MP4 when ffmpeg is available):

   1. Upload a dataset (CSV) through the sidebar
   2. Dataset quality report
   3. Supported question (direct)
   4. Supported question (paraphrased)
   5. Identifier lookup (SKU-1042)  -- keyword/BM25 strength
   6. Error-code lookup (ERR-503)
   7. Evidence + source inspection (Sources / Diagnostics)
   8. Unsupported question (general knowledge) -> exact fallback
   9. Unsupported question (out of dataset)     -> exact fallback
  10. Evaluation report with measured reliability metrics

By default the recorder uses the configured Groq key (real generated answers).
Pass ``--offline`` for a deterministic, network-free recording.

Usage:
    python scripts/record_demo.py                 # real Groq answers
    python scripts/record_demo.py --offline       # offline extractive answers
    python scripts/record_demo.py --port 8501 --keep-server

Output:
    videos/trustrag_demo_video_4.webm  (and .mp4 if ffmpeg is installed)
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parent.parent
VIDEOS_DIR = ROOT / "videos"
DATASET = ROOT / "data" / "raw" / "company_faq.csv"
FALLBACK_TEXT = "I could not find this information in the provided dataset."

# The chat scenes. ``caption`` is drawn in-browser as a subtitle so the video is
# understandable without narration.
CHAT_SCENES = [
    {
        "kind": "supported",
        "question": "How do I reset my password?",
        "caption": "3 / 10 · Supported question (direct)",
    },
    {
        "kind": "supported",
        "question": "Can I get my money back on an annual subscription?",
        "caption": "4 / 10 · Supported question (paraphrased)",
    },
    {
        "kind": "supported",
        "question": "What is the warranty for SKU-1042?",
        "caption": "5 / 10 · Identifier lookup (SKU-1042)",
    },
    {
        "kind": "supported",
        "question": "What does ERR-503 mean?",
        "caption": "6 / 10 · Error-code lookup (ERR-503)",
    },
    {
        "kind": "inspect",
        "question": None,
        "caption": "7 / 10 · Evidence + source inspection",
    },
    {
        "kind": "unsupported",
        "question": "Who won the 2022 FIFA World Cup?",
        "caption": "8 / 10 · Unsupported question (general knowledge)",
    },
    {
        "kind": "unsupported",
        "question": "Do you offer student discounts?",
        "caption": "9 / 10 · Unsupported question (out of dataset)",
    },
]

_CAPTION_JS = """
(text) => {
  let el = document.getElementById('trustrag-caption');
  if (!el) {
    el = document.createElement('div');
    el.id = 'trustrag-caption';
    el.style.cssText = [
      'position:fixed', 'left:20px', 'bottom:16px', 'z-index:2147483647',
      'max-width:62vw', 'padding:10px 18px', 'border-radius:10px',
      'background:rgba(11,16,33,0.92)', 'color:#ffffff',
      'font:600 15px/1.35 system-ui,Segoe UI,Arial,sans-serif',
      'box-shadow:0 4px 18px rgba(0,0,0,0.35)',
      'border:1px solid rgba(255,255,255,0.18)',
      'pointer-events:none', 'transition:opacity .25s ease'
    ].join(';');
    document.body.appendChild(el);
  }
  el.textContent = text;
  el.style.opacity = '1';
}
"""


def _launch_browser(p):
    """Launch headless Chromium, falling back to the full build.

    Newer Playwright releases use the ``chrome-headless-shell`` binary for
    headless runs; if only the full Chromium build is installed (e.g. the shell
    download failed), ``channel="chromium"`` still works.
    """
    try:
        return p.chromium.launch(headless=True)
    except Exception:  # noqa: BLE001
        return p.chromium.launch(headless=True, channel="chromium")


def _port_open(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def _wait_for_port(port: int, timeout: float = 180.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if _port_open(port):
            return
        time.sleep(0.5)
    raise TimeoutError(f"Streamlit did not start on port {port} within {timeout}s.")


def _start_streamlit(port: int, force_offline: bool = True) -> subprocess.Popen | None:
    if _port_open(port):
        print(f"[demo] Reusing existing server on port {port}.")
        return None
    env = dict(os.environ)
    env["BROWSER"] = "none"
    env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
    if force_offline:
        # Keep the demo deterministic and network-free: an empty key forces the
        # offline extractive answerer (dotenv does not override existing env vars).
        env["GROQ_API_KEY"] = ""
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "app.py",
        f"--server.port={port}",
        "--server.headless=true",
        "--server.fileWatcherType=none",
        "--server.runOnSave=false",
        "--browser.gatherUsageStats=false",
    ]
    print(f"[demo] Starting Streamlit on port {port} ...")
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return proc


def _message_count(page: Page) -> int:
    return page.locator('[data-testid="stChatMessage"]').count()


def _chat_input(page: Page):
    box = page.locator('[data-testid="stChatInputTextArea"]')
    if box.count() == 0:
        box = page.locator("textarea")
    return box.first


def _caption(page: Page, text: str, pause_ms: int = 700) -> None:
    """Draw a subtitle-style caption in the browser (video only, not app code)."""
    page.evaluate(_CAPTION_JS, text)
    page.wait_for_timeout(pause_ms)


def _ask(page: Page, question: str, expect_fallback: bool, pause_ms: int = 1500) -> None:
    """Type a question, submit it, and wait for the assistant's answer to finish."""
    before = _message_count(page)
    box = _chat_input(page)
    box.click()
    box.fill(question)

    # Streamlit enables the submit button once there is text; clicking it is more
    # reliable than pressing Enter (especially after a rerun).
    submit = page.locator('[data-testid="stChatInputSubmitButton"]').first
    if submit.count():
        for _ in range(50):
            if submit.is_enabled():
                break
            page.wait_for_timeout(100)
        submit.click()
    else:  # pragma: no cover - fallback for older Streamlit
        box.press("Enter")

    # 1) Wait for the new user + assistant bubbles to exist.
    deadline = time.time() + 180
    while time.time() < deadline and _message_count(page) < before + 2:
        page.wait_for_timeout(200)

    # 2) Wait until the run finishes (the status widget disappears) and the last
    #    assistant bubble contains real answer text (stable for two checks).
    stable = 0
    while time.time() < deadline:
        running = page.locator('[data-testid="stStatusWidget"]').count()
        messages = page.locator('[data-testid="stChatMessage"]')
        text = ""
        if messages.count():
            text = messages.nth(messages.count() - 1).inner_text().replace("smart_toy", "").strip()
        if running == 0 and len(text) > 5:
            stable += 1
            if stable >= 2:
                break
        else:
            stable = 0
        page.wait_for_timeout(200)
    else:
        raise TimeoutError(f"No completed assistant response for: {question}")

    # For refusals, wait for the exact fallback text to be visible.
    if expect_fallback:
        page.get_by_text(FALLBACK_TEXT, exact=False).first.wait_for(timeout=60000)

    # Keep the newest answer in frame.
    messages = page.locator('[data-testid="stChatMessage"]')
    if messages.count():
        try:
            messages.nth(messages.count() - 1).scroll_into_view_if_needed(timeout=5000)
        except Exception:  # noqa: BLE001
            pass
    page.wait_for_timeout(pause_ms)


def _upload_dataset(page: Page, path: Path) -> None:
    """Upload a dataset through the sidebar file uploader and wait for reindexing."""
    uploader = page.locator('input[type="file"]').first
    uploader.set_input_files(str(path))

    # When the upload is accepted the "bundled dataset" notice disappears.
    try:
        page.get_by_text("Using bundled dataset", exact=False).first.wait_for(
            state="hidden", timeout=180000
        )
    except Exception:  # noqa: BLE001
        pass

    # Wait for any pipeline rebuild spinner to finish.
    deadline = time.time() + 180
    while time.time() < deadline:
        if page.locator('[data-testid="stStatusWidget"]').count() == 0:
            break
        page.wait_for_timeout(250)
    page.wait_for_timeout(2500)


def _open_tab(page: Page, pattern: str, pause_ms: int = 2500) -> None:
    tab = page.get_by_role("tab", name=re.compile(pattern))
    if tab.count():
        tab.first.click()
        page.wait_for_timeout(pause_ms)


def _click_expander(page: Page, pattern: str, last: bool = True, pause_ms: int = 2000) -> None:
    matches = page.get_by_text(re.compile(pattern))
    if not matches.count():
        return
    target = matches.last if last else matches.first
    try:
        target.scroll_into_view_if_needed(timeout=5000)
        target.click()
        page.wait_for_timeout(pause_ms)
    except Exception:  # noqa: BLE001
        pass


def _rename_newest_video(start_time: float) -> Path | None:
    candidates = [
        p
        for p in VIDEOS_DIR.glob("*.webm")
        if p.stat().st_size > 0 and p.stat().st_mtime >= start_time
    ]
    if not candidates:
        candidates = [p for p in VIDEOS_DIR.glob("*.webm") if p.stat().st_size > 0]
    if not candidates:
        return None
    newest = max(candidates, key=lambda p: p.stat().st_mtime)
    final = VIDEOS_DIR / "trustrag_demo_video_4.webm"
    if newest != final:
        if final.exists():
            final.unlink()
        newest.rename(final)
    return final


def _try_convert_to_mp4(webm: Path) -> Path | None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        try:
            import imageio_ffmpeg

            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:  # noqa: BLE001
            ffmpeg = None
    if not ffmpeg:
        print("[demo] ffmpeg not found; keeping WebM only.")
        return None
    mp4 = webm.with_suffix(".mp4")
    try:
        subprocess.run(
            [
                ffmpeg, "-y", "-i", str(webm),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(mp4),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return mp4
    except Exception as exc:  # noqa: BLE001
        print(f"[demo] ffmpeg conversion failed: {exc}")
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Record the TrustRAG demo video.")
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--keep-server", action="store_true")
    parser.add_argument("--pause", type=int, default=3200, help="Pause between actions (ms).")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Force the deterministic offline answerer instead of Groq.",
    )
    args = parser.parse_args()

    VIDEOS_DIR.mkdir(exist_ok=True)
    proc = _start_streamlit(args.port, force_offline=args.offline)
    start_time = time.time()

    try:
        _wait_for_port(args.port)
        # Give Streamlit a moment to finish its first render.
        time.sleep(3)

        with sync_playwright() as p:
            browser = _launch_browser(p)
            context = browser.new_context(
                viewport={"width": 1440, "height": 900},
                record_video_dir=str(VIDEOS_DIR),
                record_video_size={"width": 1440, "height": 900},
            )
            page = context.new_page()
            page.goto(f"http://localhost:{args.port}", wait_until="domcontentloaded")

            # Wait for the app shell (first index build can take a while).
            page.get_by_text("TrustRAG — Advanced RAG Dataset Chatbot").wait_for(
                timeout=180000
            )
            page.wait_for_timeout(2500)

            # Scene 1: upload a dataset through the sidebar.
            _caption(page, "1 / 10 · Upload a dataset (CSV)")
            _upload_dataset(page, DATASET)

            # Scene 2: dataset quality report.
            _caption(page, "2 / 10 · Dataset quality report")
            _open_tab(page, "Dataset quality", pause_ms=4000)
            _open_tab(page, "Chat", pause_ms=1200)

            # Scenes 3-9: questions, inspection, and refusals.
            for scene in CHAT_SCENES:
                _caption(page, scene["caption"])
                if scene["kind"] == "inspect":
                    # The newest answer already shows its Sources (expanded).
                    # Open Diagnostics too, so provenance and scores are visible.
                    _click_expander(page, "Diagnostics", last=True, pause_ms=3000)
                    continue
                _ask(
                    page,
                    scene["question"],
                    expect_fallback=scene["kind"] == "unsupported",
                    pause_ms=max(args.pause, 2000),
                )

            # Scene 10: evaluation report with measured metrics.
            _caption(page, "10 / 10 · Evaluation report (measured reliability)")
            _open_tab(page, "Evaluation", pause_ms=3000)
            page.mouse.wheel(0, 520)
            page.wait_for_timeout(4000)

            # Closing caption.
            _caption(
                page,
                "TrustRAG · answers only from the dataset · visible evidence · honest refusals",
                pause_ms=2600,
            )

            context.close()
            browser.close()

        webm = _rename_newest_video(start_time)
        if webm is None:
            print("[demo] No video was produced.")
            return 1
        print(f"[demo] WebM video saved: {webm}")
        mp4 = _try_convert_to_mp4(webm)
        if mp4:
            print(f"[demo] MP4 video saved: {mp4}")
        return 0
    finally:
        if proc is not None and not args.keep_server:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except Exception:  # noqa: BLE001
                proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
