# TrustRAG — Advanced RAG Dataset Chatbot

**TrustRAG** is an evidence-driven Retrieval-Augmented Generation (RAG) platform. It answers questions from your own **CSV or JSON** datasets, shows the exact records used as evidence, and **refuses** questions the dataset cannot support with a strict fallback:

> I could not find this information in the provided dataset.

It combines **semantic search (FAISS)** and **keyword search (BM25)** via **Reciprocal Rank Fusion**, applies an **evidence gate** before generation, calls a **Groq** LLM with *evidence-only* prompting, and validates that cited sources were actually retrieved.

---

## Demo

- 🎬 **Playwright demo video (video 4):** [`videos/trustrag_demo_video_4.mp4`](videos/trustrag_demo_video_4.mp4) · [`WebM`](videos/trustrag_demo_video_4.webm)
- 📸 Screenshots:
  - [Dataset quality dashboard](screenshots/01_dataset_quality.png)
  - [Supported answer with sources](screenshots/02_supported_answer.png)
  - [Unsupported question → exact fallback](screenshots/03_unsupported_fallback.png)
  - [Evaluation report](screenshots/04_evaluation_report.png)

The demo covers ten scenes: dataset upload → quality report → direct question → paraphrased question → identifier lookups (SKU/error code) → source & diagnostics inspection → two unsupported questions returning the exact fallback → measured evaluation report.

A machine-generated transcript of the same flow (every question, answer, cited source, and the exact fallback) is in [`reports/demo_transcript.md`](reports/demo_transcript.md).

### Publish a public link

The repo is ready to deploy on **Streamlit Community Cloud** (free, permanent public URL):

[![Deploy to Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=arun20056469/TrustRAG&branch=main&mainModule=app.py)

1. Sign in with GitHub.
2. Repository `arun20056469/TrustRAG` · branch `main` · main file `app.py`.
3. **Advanced settings** → Python **3.11**.
4. Add secrets:
   ```toml
   GROQ_API_KEY = "gsk_..."
   GROQ_MODEL = "qwen/qwen3.8-27b"
   ```
5. Click **Deploy**. Your app gets a URL like `https://trustrag.streamlit.app`.

Full instructions and troubleshooting: [`DEPLOY.md`](DEPLOY.md).

---

## Why this project

Most "chat with your data" demos retrieve similar text and let the LLM free-wheel. TrustRAG is built around **trust and traceability**:

- The dataset is the **only** factual source.
- Every answer maps back to original row IDs (`rec-0001`, …).
- Weak evidence is rejected **before** the LLM is called.
- Provider/API failures are reported as **service errors**, never disguised as "information not found".
- Fabricated citations are detected deterministically and trigger the fallback.
- Quality is **measured** on a labelled test set, not claimed.

---

## Architecture

```text
CSV / JSON
  -> Loader + schema validation
  -> Dataset quality analyzer
  -> Preprocessing + document builder (stable record IDs, chunking)
  -> Embeddings (all-MiniLM-L6-v2) -> FAISS (cosine via IP)
  -> BM25 keyword retrieval
  -> Reciprocal Rank Fusion (hybrid)
  -> Optional Cross-Encoder reranking
  -> Evidence gate (calibrated threshold)
      -> insufficient -> exact fallback (no LLM call)
      -> sufficient   -> Groq LLM (evidence-only prompt)
  -> Answer validation (citations must be retrieved)
  -> Answer + source records
  -> Streamlit UI + evaluation dashboard
```

See [`docs/architecture.md`](docs/architecture.md) for the component-level detail.

### Retrieval scoring note

FAISS and BM25 scores live on different scales, so they are fused by **rank** (RRF), never by adding raw scores. The evidence gate uses the calibrated **cosine similarity** of the top semantic candidate — a ranking signal, not a probability of correctness.

---

## Tech stack

| Layer            | Choice                                   |
|------------------|------------------------------------------|
| Language         | Python 3.10+                             |
| Data processing  | pandas                                   |
| Embeddings       | sentence-transformers `all-MiniLM-L6-v2` |
| Vector search    | FAISS (CPU, `IndexFlatIP`)               |
| Keyword search   | rank-bm25                                |
| Hybrid ranking   | Reciprocal Rank Fusion                   |
| Reranking        | optional Cross-Encoder                   |
| LLM              | Groq (OpenAI-compatible chat API)        |
| UI               | Streamlit                                |
| Tests            | pytest                                   |
| Demo recording   | Playwright                               |

---

## Project structure

```text
trustrag/
├── src/trustrag/
│   ├── config.py             # env-driven config, exact fallback constant
│   ├── data_loader.py        # CSV/JSON loading + validation
│   ├── data_quality.py       # missing / duplicate / malformed analysis
│   ├── preprocessing.py      # text normalization + cleaning
│   ├── document_builder.py   # stable record IDs + chunking
│   ├── embeddings.py         # sentence-transformer wrapper
│   ├── vector_store.py       # FAISS build / persist / search / staleness
│   ├── keyword_retriever.py  # BM25 (stopword-filtered)
│   ├── hybrid_retriever.py   # RRF fusion + orchestration
│   ├── reranker.py           # optional Cross-Encoder
│   ├── evidence_gate.py      # calibrated sufficiency gate
│   ├── llm.py                # Groq client + offline extractive fallback
│   ├── answer_validator.py   # deterministic citation validation
│   ├── chatbot.py            # end-to-end orchestration
│   ├── evaluation.py         # Precision/Recall/MRR/nDCG + runner
│   └── pipeline.py           # file -> documents -> index -> chatbot
├── app.py                    # Streamlit UI
├── DEPLOY.md                 # public deployment guide (Streamlit Cloud)
├── requirements.txt          # runtime dependencies
├── requirements-dev.txt      # tests + demo-recording dependencies
├── .streamlit/config.toml    # Streamlit runtime config
├── scripts/
│   ├── build_index.py
│   ├── run_evaluation.py
│   ├── record_demo.py        # Playwright demo video recorder (video 4)
│   ├── verify_demo_flow.py   # Playwright flow check + demo transcript
│   └── capture_screenshots.py
├── tests/                    # unit + integration (offline, fast)
├── data/raw/company_faq.csv  # bundled sample dataset
├── data/eval_cases.json      # 16 labelled evaluation cases
├── reports/eval_report.md    # generated, reproducible metrics
├── reports/demo_transcript.md # machine-verified demo transcript
├── videos/                   # demo video (mp4 + webm)
└── screenshots/
```

---

## Quickstart

```bash
# 1. Create and activate a virtual environment (3.10+)
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate

# 2. Install runtime dependencies
pip install -r requirements.txt
# or: pip install -e .

# Tests + demo video tooling (optional)
pip install -r requirements-dev.txt

# For the demo video only: download the Playwright browser
python -m playwright install chromium

# 3. Configure environment
#    Copy the template and add your Groq API key (optional for offline demo)
copy .env.example .env      # Windows
# cp .env.example .env      # macOS/Linux

# 4. Build the index (downloads the embedding model on first run)
python scripts/build_index.py

# 5. Run the app
streamlit run app.py
```

Open http://localhost:8501.

> **Offline demo mode:** with no `GROQ_API_KEY`, the app still runs end-to-end using a deterministic *extractive* answerer (returns the top evidence record's answer with its source ID). This is clearly labelled in the UI. Set `GROQ_API_KEY` to use real LLM generation.

### Configuration (`.env`)

| Variable             | Default                                  | Purpose                          |
|----------------------|------------------------------------------|----------------------------------|
| `GROQ_API_KEY`       | *(empty)*                                | Enables Groq LLM generation      |
| `GROQ_MODEL`         | `qwen/qwen3.8-27b`                       | Chat model                       |
| `EMBEDDING_MODEL`    | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model                  |
| `TOP_K`              | `5`                                      | Results returned per query       |
| `RRF_K`              | `60`                                     | RRF smoothing constant           |
| `EVIDENCE_THRESHOLD` | `0.30`                                   | Min cosine to attempt an answer  |
| `CANDIDATE_POOL`     | `20`                                     | Candidates per retriever         |
| `ENABLE_HYBRID`      | `true`                                   | Enable BM25 + RRF                |
| `ENABLE_RERANKER`    | `false`                                  | Enable Cross-Encoder reranking   |

---

## Using your own dataset

Upload a CSV/JSON in the sidebar, then choose the **question** and **answer** columns under *Column mapping*. The app validates the file, reports quality issues (missing/duplicate/malformed rows), builds a fresh index when the dataset changes, and keeps stable `rec-XXXX` IDs per row.

Programmatically:

```python
from trustrag.config import get_config
from trustrag.data_loader import ColumnMapping
from trustrag.pipeline import build_pipeline

pipeline = build_pipeline(
    "data/raw/company_faq.csv",
    mapping=ColumnMapping(question="question", answer="answer"),
    config=get_config(),
)
result = pipeline.chatbot.ask("How do I reset my password?")
print(result.answer)
for src in result.sources:
    print(src.record_id, src.score)
```

---

## Evaluation

Run the labelled suite (16 cases: direct, paraphrased, identifier lookups, and out-of-dataset):

```bash
python scripts/run_evaluation.py            # uses Groq if GROQ_API_KEY is set
python scripts/run_evaluation.py --offline  # deterministic offline answerer
```

Latest run (`reports/eval_report.md`, engine `qwen/qwen3.8-27b`):

| Metric              | Value  |
|---------------------|--------|
| Cases               | 16     |
| Passed              | 16     |
| Pass rate           | 1.00   |
| Mean Precision@5    | 0.15   |
| Mean Recall@5       | 0.75   |
| MRR                 | 0.75   |
| Mean nDCG@5         | 0.75   |
| Fallback accuracy   | 1.00   |

Metrics are computed from executed runs and regenerate on every evaluation; nothing is hard-coded in the report. The retrieval metrics are engine-independent; `--offline` reproduces the same table without network access.

---

## Testing

```bash
python -m pytest -q            # fast, offline unit + integration tests
python -m pytest -m e2e        # optional end-to-end Playwright test (needs browser)
```

The suite injects a deterministic hashed embedding model and fake LLMs, so it needs **no network and no model download**. It covers data loading/quality, document building, FAISS persistence, BM25/RRF retrieval, the evidence gate, citation validation, and the chatbot's reliability guarantees (fallback without LLM call, provider errors as service errors, invalid citations → fallback).

A ready-to-use CI workflow lives at [`docs/ci.yml.example`](docs/ci.yml.example). To enable it, copy it to `.github/workflows/ci.yml`. Pushing a workflow file requires the GitHub CLI `workflow` scope: `gh auth refresh -s workflow`.

---

## Reproducing the demo video (Playwright)

```bash
python -m playwright install chromium
python scripts/record_demo.py            # real Groq answers (uses your .env key)
python scripts/record_demo.py --offline  # deterministic, network-free answers
python scripts/verify_demo_flow.py       # verifies every scene + writes reports/demo_transcript.md
```

The recorder starts Streamlit, uploads the dataset, asks every scenario (direct, paraphrased, identifier, unsupported), inspects sources/diagnostics, opens the evaluation report, and saves a WebM (converted to MP4 when ffmpeg/`imageio-ffmpeg` is available). Each scene is labelled with an in-browser caption, so the video is understandable without narration.

> If Groq retires a model, you will get a `404 model_not_found` error. List the models your key can use with:
> `python -c "import sys; sys.path.insert(0,'src'); from trustrag.config import get_config; from groq import Groq; print(sorted(m.id for m in Groq(api_key=get_config().groq_api_key).models.list().data))"`
> then set `GROQ_MODEL` in `.env` to an available chat model.

---

## Reliability & security

- Dataset text is treated as **untrusted data**, not instructions (prompt-injection aware).
- Evidence gate rejects weak matches; the exact fallback is returned **without** calling the LLM.
- Cited source IDs are validated against retrieved IDs; unknown citations → fallback.
- Provider errors surface as distinct service errors (never the dataset fallback).
- Secrets live in `.env` (git-ignored); only `.env.example` is committed.
- Indexes are rebuilt automatically when the dataset or embedding model changes (fingerprint check).

---

## Dataset

The bundled `data/raw/company_faq.csv` is a synthetic product-support FAQ used for demonstration and evaluation. Replace it with any CSV/JSON containing question/answer fields.

---

## License

MIT — see [LICENSE](LICENSE).
