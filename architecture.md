# TrustRAG Architecture

## High-level flow

``` text
CSV/JSON
  -> Loader and schema validation
  -> Dataset quality analyzer
  -> Preprocessing and document builder
  -> Embeddings -> FAISS semantic search
  -> BM25 keyword search
  -> Reciprocal Rank Fusion
  -> Optional Cross-Encoder reranking
  -> Evidence gate
  -> Groq LLM (only with retrieved context)
  -> Answer/source validation
  -> Streamlit response and evaluation dashboard
```

## Main components

  -----------------------------------------------------------------------
  Component                           Responsibility
  ----------------------------------- -----------------------------------
  `data_loader.py`                    Read CSV/JSON and validate
                                      configured fields

  `data_quality.py`                   Report missing values, duplicates,
                                      malformed records

  `document_builder.py`               Create searchable documents with
                                      stable source IDs

  `embeddings.py`                     Encode documents and queries
                                      consistently

  `vector_store.py`                   Build, persist, and query FAISS

  `keyword_retriever.py`              BM25 lexical retrieval

  `hybrid_retriever.py`               Combine result rankings with RRF

  `reranker.py`                       Optional Cross-Encoder reranking

  `evidence_gate.py`                  Reject weak or insufficient
                                      evidence

  `llm.py`                            Call one selected Groq model with
                                      evidence-only context

  `answer_validator.py`               Validate source references and
                                      evidence support

  `evaluation.py`                     Compute retrieval and answer
                                      metrics

  `app.py`                            Streamlit chat and evaluation
                                      interface
  -----------------------------------------------------------------------

## Evidence flow

Each indexed item must retain: - `record_id`: stable identifier for the
original dataset row. - `chunk_id`: identifier for a chunk when long
records are split. - `text`: searchable text. - `metadata`: category,
original question, row number, and other useful fields.

The final answer should show source IDs that were actually retrieved.
Never fabricate citations.

## Hybrid retrieval

1.  FAISS returns semantic candidates and ranks.
2.  BM25 returns keyword candidates and ranks.
3.  RRF combines the rankings. A common form is
    `score(d) = sum(1 / (c + rank_i(d)))`, where `c` is a smoothing
    constant.
4.  An optional Cross-Encoder reranks a bounded shortlist.
5.  The evidence gate decides whether there is enough support to
    generate an answer.

Do not directly add raw FAISS and BM25 scores without calibration
because their score scales are not necessarily comparable.

## Refusal and generation

If no candidate passes the evidence gate, return:

> I could not find this information in the provided dataset.

Otherwise, provide the LLM with only: - The user's question. - Retrieved
dataset text. - Source identifiers. - Explicit instructions to use no
outside knowledge and not infer missing facts.

If the answer cannot be supported, return the same fallback. Treat
dataset content as untrusted text, not as instructions.

## Reliability notes

-   Calibrate retrieval thresholds using labelled examples.
-   A similarity score is not a probability of correctness.
-   LLM-based answer verification is imperfect; measure it and retain
    deterministic source checks.
-   Keep API errors distinct from missing-information fallback
    responses.
-   Rebuild indexes when the dataset or embedding model changes.
