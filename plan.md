# TrustRAG --- Advanced RAG Dataset Chatbot

## Project direction

**Selected scope:** Advanced\
**Primary goal:** Complete the assignment successfully and create an
impressive AI/software engineering portfolio project.

TrustRAG is an evidence-driven Retrieval-Augmented Generation (RAG)
platform. It answers questions from user-provided CSV or JSON datasets,
provides traceable source evidence, and refuses unsupported questions.
The project will first deliver a complete, testable assignment-ready RAG
system, then add advanced retrieval, validation, and evaluation
capabilities.

## 1. Product vision

Build a dataset chatbot that does more than retrieve similar text and
ask an LLM to summarize it. TrustRAG should: - Load and validate
structured datasets. - Preserve links to original records. - Retrieve
evidence using semantic and keyword search. - Combine retrieval rankings
and optionally rerank candidates. - Generate answers using retrieved
evidence only. - Return the required fallback when evidence is
insufficient. - Show the records supporting each answer. - Measure
retrieval and answer quality with repeatable tests. - Offer a clear
Streamlit interface.

**Required fallback response**

> I could not find this information in the provided dataset.

The system must not claim that prompts alone eliminate hallucinations.
Reliability will come from retrieval controls, evidence checks, answer
validation, source traceability, and evaluation.

## 2. Delivery strategy

### Release 1 --- Assignment-ready foundation

Complete this release before advanced enhancements: 1. CSV/JSON loading
and validation. 2. Cleaning of missing, empty, and duplicate records. 3.
Document creation with stable source IDs and metadata. 4. Sentence
Transformer embeddings. 5. FAISS vector index with persistence. 6. Top-K
retrieval and calibrated similarity threshold. 7. One LLM provider
(Groq) with evidence-only prompting. 8. Required fallback behavior. 9.
Streamlit chat interface and source display. 10. At least 10 executed
test cases, README, screenshots, and GitHub submission.

### Release 2 --- Advanced TrustRAG capabilities

After Release 1 passes its acceptance tests: 1. BM25 keyword retrieval.
2. Hybrid retrieval using Reciprocal Rank Fusion (RRF). 3. Optional
Cross-Encoder reranking. 4. Evidence and answer validation. 5. Dataset
quality analyzer. 6. Evaluation dashboard. 7. Query rewriting and
adaptive retrieval, only if evaluation shows a benefit. 8. Multi-dataset
upload and selection, after single-dataset reliability is proven.

## 3. Technology decisions

  -----------------------------------------------------------------------
  Layer                   Initial choice          Role
  ----------------------- ----------------------- -----------------------
  Language                Python                  Application logic

  Data processing         Pandas                  CSV/JSON loading and
                                                  cleaning

  Embeddings              Sentence Transformers,  Convert text and
                          `all-MiniLM-L6-v2`      queries to vectors

  Vector search           FAISS CPU               Semantic
                                                  nearest-neighbor
                                                  retrieval

  Keyword search          BM25 (e.g. `rank-bm25`) Exact terms,
                                                  identifiers, and
                                                  lexical matching

  Hybrid ranking          Reciprocal Rank Fusion  Combine semantic and
                                                  keyword rankings

  Reranking               Sentence Transformers   Reorder candidate
                          Cross-Encoder           passages using
                                                  query-passage relevance

  LLM                     Groq API, one currently Evidence-grounded
                          available model         answer generation

  UI                      Streamlit               Chat and evaluation
                                                  interface

  Configuration           python-dotenv           Local environment
                                                  configuration

  Tests                   Pytest                  Unit and integration
                                                  tests

  Evaluation              Custom metrics first;   Measure retrieval and
                          optional RAGAS later    answer quality

  Version control         Git/GitHub              Source history and
                                                  submission
  -----------------------------------------------------------------------

Use a compatible, tested Python version (start with Python 3.10--3.12
unless package compatibility checks indicate otherwise). Pin versions
after the environment works. A GPU is not required for the initial
FAQ-scale implementation.

## 4. System architecture

``` text
                  DATA INGESTION
              CSV / JSON upload or file
                        |
                        v
              DATASET QUALITY CHECKS
          schema, empty rows, duplicates, types
                        |
                        v
              PREPROCESS + DOCUMENTS
         stable record IDs, chunks, metadata
                        |
             +----------+----------+
             |                     |
             v                     v
      SENTENCE EMBEDDINGS       BM25 INDEX
             |                     |
             v                     v
          FAISS              KEYWORD SEARCH
             |                     |
             +----------+----------+
                        |
                        v
               HYBRID RANKING (RRF)
                        |
                        v
              OPTIONAL CROSS-ENCODER
                   RERANKING
                        |
                        v
               EVIDENCE / RELEVANCE GATE
                  /             \
          insufficient          sufficient
              |                     |
              v                     v
       REQUIRED FALLBACK       GROQ LLM
                                    |
                                    v
                           ANSWER VALIDATION
                                    |
                                    v
                         ANSWER + SOURCE RECORDS
                                    |
                                    v
                              STREAMLIT UI
                                    |
                                    v
                         EVALUATION DASHBOARD
```

### Key design rules

-   The dataset is the only factual source for answers.
-   Retrieved records must preserve their original source IDs.
-   The LLM receives only the question and retrieved evidence as factual
    context.
-   If evidence is insufficient, return the exact fallback without
    calling the LLM.
-   A similarity score is a ranking signal, not proof that the answer is
    supported.
-   API/provider failures must be shown as service errors, not as
    dataset-unavailable answers.
-   The evaluation dashboard must report measured results, not invented
    performance claims.

## 5. Repository structure

``` text
trustrag/
├── data/
│   ├── raw/
│   └── processed/
├── indexes/
│   └── .gitkeep
├── src/
│   └── trustrag/
│       ├── __init__.py
│       ├── config.py
│       ├── data_loader.py
│       ├── data_quality.py
│       ├── preprocessing.py
│       ├── document_builder.py
│       ├── embeddings.py
│       ├── vector_store.py
│       ├── keyword_retriever.py
│       ├── hybrid_retriever.py
│       ├── reranker.py
│       ├── evidence_gate.py
│       ├── llm.py
│       ├── answer_validator.py
│       ├── chatbot.py
│       └── evaluation.py
├── tests/
│   ├── test_data_loader.py
│   ├── test_data_quality.py
│   ├── test_document_builder.py
│   ├── test_vector_store.py
│   ├── test_retrieval.py
│   ├── test_evidence_gate.py
│   └── test_chatbot.py
├── reports/
│   └── test_report.md
├── screenshots/
│   └── .gitkeep
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── plan.md
└── docs/
    └── architecture.md
```

## 6. Detailed implementation phases

### Phase 0 --- Project setup

-   Confirm Python version and create a virtual environment.
-   Create the repository and folder structure.
-   Install the minimum dependency set.
-   Create `.env.example` and `.gitignore`.
-   Verify imports and record tested package versions.

**Exit criteria:** clean environment; required packages import; no
credentials in source control.

### Phase 1 --- Dataset ingestion and quality

-   Support CSV and JSON input.
-   Validate file type, encoding, required fields, and empty datasets.
-   Allow explicit mapping of question, answer, and optional metadata
    columns.
-   Detect missing values, exact duplicates, and malformed records.
-   Report duplicate/invalid counts; do not silently discard ambiguous
    records.
-   Assign stable IDs to retained records.

**Exit criteria:** valid records load with stable IDs; invalid input
returns actionable errors; quality summary is available.

### Phase 2 --- Document creation

-   Normalize whitespace without changing factual meaning.
-   Combine relevant fields into searchable text.
-   Keep original row data and metadata separately.
-   Treat short FAQ rows as one document.
-   Chunk long text only when needed, retaining parent record ID and
    chunk ID.

**Exit criteria:** every document/chunk maps to its original row.

### Phase 3 --- Embeddings and FAISS

-   Load one embedding model.
-   Generate normalized document embeddings.
-   Embed user queries with the same model.
-   Validate vector dimensions and numeric values.
-   Build a FAISS index with a metric consistent with normalization.
-   Persist index, metadata, model name, and dataset fingerprint.
-   Rebuild when the dataset or model changes.

**Exit criteria:** save/load succeeds and vector positions map to
correct source records.

### Phase 4 --- Baseline semantic retrieval

-   Implement Top-K search.
-   Return text, metadata, source IDs, and scores.
-   Test direct, paraphrased, ambiguous, and unrelated questions.
-   Calibrate the threshold on a labelled validation set.

**Exit criteria:** retrieval tests pass at an agreed baseline; threshold
choice is documented.

### Phase 5 --- Hybrid retrieval

-   Add BM25 over the same documents.
-   Retrieve candidate lists from FAISS and BM25.
-   Combine ranked lists using RRF.
-   Preserve each retriever's rank and final fused rank for debugging.
-   Compare hybrid results with the semantic-only baseline.

**Exit criteria:** hybrid retrieval improves or usefully complements
baseline results on the test set. Keep it only if measured results
justify the added complexity.

### Phase 6 --- Optional reranking

-   Add a Cross-Encoder only after hybrid retrieval works.
-   Rerank a bounded candidate set, not the entire dataset.
-   Compare precision@K / MRR and latency before and after.
-   Keep a configuration switch to disable reranking.

**Exit criteria:** measurable retrieval benefit without unacceptable
latency or resource use.

### Phase 7 --- Evidence gate and grounded generation

-   Apply relevance checks before generation.
-   Send the question and retrieved passages to Groq.
-   Require concise answers and source IDs.
-   Instruct the model to use only supplied evidence and not fill gaps.
-   Validate that cited source IDs were actually retrieved.
-   Check answer claims against evidence where practical.
-   If evidence is insufficient or validation fails, return the required
    fallback.
-   Handle provider errors separately.

**Exit criteria:** supported questions are grounded; unsupported
questions receive the exact fallback; source references are traceable.

### Phase 8 --- Streamlit application

-   Create a clean chat interface.
-   Maintain session chat history.
-   Show answer sources in an expandable section.
-   Display retrieval scores and evidence-quality status as diagnostics,
    not guaranteed probabilities.
-   Add clear-chat and helpful error states.
-   Keep secrets out of the interface and logs.

**Exit criteria:** a user can ask follow-up questions and inspect the
evidence for each response.

### Phase 9 --- Dataset quality and evaluation dashboard

-   Display dataset row counts, missing values, duplicates, and invalid
    rows.
-   Track retrieval metrics: Precision@K, Recall@K, MRR, and optionally
    nDCG.
-   Track answer evaluation: groundedness/faithfulness, correctness
    against expected answers, fallback correctness, and latency.
-   Store test questions, expected source IDs, expected behavior, actual
    outputs, and pass/fail.
-   Use custom deterministic checks first; consider RAGAS as an optional
    evaluation aid.

**Exit criteria:** dashboard values come from executed tests and can be
reproduced.

### Phase 10 --- Documentation and submission

-   Write installation, configuration, indexing, run, and
    troubleshooting instructions.
-   Include dataset provenance/license.
-   Capture screenshots of supported, paraphrased, unsupported, and
    source-inspection cases.
-   Run tests from a clean environment.
-   Inspect repository and Git history for secrets.
-   Push the final repository.

**Exit criteria:** another developer can clone, configure, run, and test
the project by following the README.

## 7. Evaluation plan

Create at least 10 tests for the assignment; target 20--30 labelled
cases for meaningful tuning if the dataset permits.

Include: - Direct factual questions. - Paraphrased questions. - Exact
identifier/code lookups. - Multi-record questions. - Questions with
partial evidence. - Out-of-dataset questions. - Ambiguous questions. -
Empty/invalid input. - Dataset quality edge cases. - LLM provider
failure.

Record for each test: - Test ID and category. - User question. -
Expected answer behavior. - Expected source record IDs. - Retrieved
source IDs and scores. - Actual answer. - Grounded? (yes/no). - Fallback
correct? (yes/no). - Pass/fail and notes.

Compare these retrieval variants: 1. FAISS semantic retrieval. 2. BM25
keyword retrieval. 3. Hybrid RRF retrieval. 4. Hybrid plus Cross-Encoder
reranking (optional).

Do not claim improved accuracy until the same labelled test set
demonstrates the improvement.

## 8. Security and reliability

-   Store API keys in `.env`; add `.env` to `.gitignore`.
-   Commit only `.env.example` with placeholder values.
-   Validate file type and size for uploaded datasets.
-   Do not execute uploaded content or treat dataset text as
    instructions.
-   Treat retrieved dataset text as untrusted input; defend against
    prompt injection embedded in records.
-   Do not expose raw secrets in logs or error messages.
-   Handle API timeouts, rate limits, and authentication failures.
-   Limit upload size, document count, and query length as appropriate.
-   Keep user datasets isolated by session/workspace if multi-user
    support is introduced.
-   Document that an LLM-based verifier can itself be wrong; retain
    human-review and evaluation paths.

## 9. Definition of done

### Assignment requirements

-   [ ] CSV/JSON dataset loads and is validated.
-   [ ] Missing/duplicate records are handled transparently.
-   [ ] Documents retain source IDs.
-   [ ] Embeddings and FAISS index are created and persisted.
-   [ ] Top-K retrieval works.
-   [ ] One LLM provider is integrated.
-   [ ] Evidence-only prompt and exact fallback work.
-   [ ] Streamlit chat UI works.
-   [ ] At least 10 actual test cases are documented.
-   [ ] README, requirements, screenshots, and GitHub repository are
    complete.

### Advanced portfolio requirements

-   [ ] BM25 keyword retrieval works.
-   [ ] RRF hybrid retrieval is evaluated against semantic-only
    retrieval.
-   [ ] Cross-Encoder reranking is included only if evaluation justifies
    it.
-   [ ] Source citations map to retrieved original records.
-   [ ] Evidence/answer validation is tested.
-   [ ] Dataset quality summary is available.
-   [ ] Evaluation dashboard reports measured metrics.
-   [ ] Security and error handling are documented.

## 10. Build order and working rule

Build one component at a time. Each phase must have a small test or
observable proof before the next phase begins. Do not build the advanced
features before the Release 1 pipeline works end to end.

**First milestone:** environment setup, dataset selection, data loading,
cleaning, and stable source IDs.
