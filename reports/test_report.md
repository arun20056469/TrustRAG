# TrustRAG Test & Evaluation Report

## Unit + integration tests

- **Command:** `python -m pytest -q`
- **Result:** **42 passed**, exit code 0
- **Environment:** Python 3.14.6 · Windows (x86-64)
- **Network:** none required (deterministic hashed embeddings + fake LLMs)

### Coverage by module

| Area | What is verified |
|---|---|
| `data_loader` | CSV/JSON loading, missing file, empty file, unsupported type, missing columns, custom mapping |
| `data_quality` | missing values, exact duplicates, malformed rows, `ensure_indexable` guards |
| `document_builder` | stable `rec-XXXX` IDs, chunking with parent IDs, empty-row skipping |
| `vector_store` | FAISS build/search correctness, save/load roundtrip, staleness detection, deterministic fingerprint |
| `keyword_retriever` / `hybrid_retriever` | identifier-safe tokenizer, BM25 hits, empty results for unrelated queries, RRF ordering, hybrid on/off |
| `evidence_gate` / `answer_validator` | threshold open/close, no-candidate case, citation extraction, unknown-citation rejection |
| `chatbot` | grounded answer + sources, refusal without LLM call, provider error → service error, invalid citation → fallback, empty question, LLM-reported fallback |
| `evaluation` | Precision@K, Recall@K, MRR, nDCG@K, summary aggregation |

### Reliability guarantees asserted by tests

1. Unsupported question → **exact** fallback string, and the LLM is **not called**.
2. Provider failure → service-error message, **not** the dataset fallback.
3. Fabricated citation (`[rec-9999]`) → fallback.
4. Empty question → fallback.

Raw pytest output: [`reports/pytest_output.txt`](pytest_output.txt).

## Labelled evaluation run

- **Command:** `python scripts/run_evaluation.py --offline`
- **Engine:** offline extractive answerer (reproducible, no API key required)
- **Dataset:** `data/raw/company_faq.csv` (27 rows) · K = 5
- **Cases:** 16 (direct, paraphrased, identifier, out-of-dataset)

| Metric | Value |
|---|---|
| Cases | 16 |
| Passed | 16 |
| Pass rate | 1.00 |
| Mean Precision@5 | 0.15 |
| Mean Recall@5 | 0.75 |
| MRR | 0.75 |
| Mean nDCG@5 | 0.75 |
| Fallback accuracy | 1.00 |

> Precision@5 is low because only cited/used sources are reported (usually one), while the denominator is K. Recall/MRR/nDCG and fallback accuracy are the more informative metrics for this design.

Full per-case breakdown: [`reports/eval_report.md`](eval_report.md) · machine-readable: [`reports/eval_report.json`](eval_report.json).

## Optional end-to-end demo test

- **Command:** `python -m pytest -m e2e` (requires Chromium: `python -m playwright install chromium`)
- Drives the real Streamlit app through a supported question and an unsupported question, asserting the exact fallback and rendered chat bubbles.
