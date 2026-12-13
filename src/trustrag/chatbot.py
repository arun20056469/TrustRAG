"""End-to-end TrustRAG orchestration.

``TrustRAGChatbot`` wires retrieval, the evidence gate, optional reranking, LLM
generation, and answer validation into a single ``ask`` method. It is the
component the Streamlit app and the evaluation suite both call, which keeps the
behaviour being tested identical to the behaviour users see.

Reliability contract:
- No evidence / below threshold  -> exact fallback, LLM not called.
- Provider failure                -> service-error message (distinct from fallback).
- Invalid citation                -> exact fallback.
"""

from __future__ import annotations

from .answer_validator import validate_answer
from .config import SERVICE_ERROR_MESSAGE, AppConfig, get_config
from .embeddings import EmbeddingModel
from .evidence_gate import EvidenceGate
from .hybrid_retriever import HybridRetriever
from .keyword_retriever import KeywordRetriever
from .llm import GroqLLM, LLMError
from .models import ChatResult, Document
from .reranker import CrossEncoderReranker
from .vector_store import VectorStore


class TrustRAGChatbot:
    """Answers questions from an indexed dataset with traceable evidence."""

    def __init__(
        self,
        config: AppConfig,
        retriever: HybridRetriever,
        gate: EvidenceGate,
        llm: object | None = None,
        reranker: CrossEncoderReranker | None = None,
        vector_store: VectorStore | None = None,
    ) -> None:
        self.config = config
        self.retriever = retriever
        self.gate = gate
        self.llm = llm
        self.reranker = reranker
        self.vector_store = vector_store

    # ------------------------------------------------------------------ #
    # Construction helpers
    # ------------------------------------------------------------------ #
    @classmethod
    def from_documents(
        cls,
        documents: list[Document],
        config: AppConfig | None = None,
        llm: object | None = None,
        embedding_model: EmbeddingModel | None = None,
        reranker: CrossEncoderReranker | None = None,
    ) -> "TrustRAGChatbot":
        """Build a chatbot from an in-memory list of documents."""
        if not documents:
            raise ValueError("Cannot build a chatbot without documents.")

        config = config or get_config()
        embedding_model = embedding_model or EmbeddingModel(config.embedding_model)
        vectors = embedding_model.encode_documents([d.text for d in documents])

        store = VectorStore()
        store.build(documents, vectors, embedding_model.model_name)

        keyword = KeywordRetriever(documents)
        retriever = HybridRetriever(
            vector_store=store,
            embedding_model=embedding_model,
            keyword_retriever=keyword,
            rrf_k=config.rrf_k,
            candidate_pool=config.candidate_pool,
            enable_hybrid=config.enable_hybrid,
        )
        gate = EvidenceGate(config.evidence_threshold)

        if llm is None:
            llm = GroqLLM(config.groq_model, config.groq_api_key)

        if reranker is None and config.enable_reranker:
            reranker = CrossEncoderReranker()

        return cls(
            config=config,
            retriever=retriever,
            gate=gate,
            llm=llm,
            reranker=reranker,
            vector_store=store,
        )

    @classmethod
    def from_vector_store(
        cls,
        store: VectorStore,
        config: AppConfig | None = None,
        llm: object | None = None,
        embedding_model: EmbeddingModel | None = None,
        reranker: CrossEncoderReranker | None = None,
    ) -> "TrustRAGChatbot":
        """Build a chatbot from an already-built or loaded vector store."""
        if len(store) == 0:
            raise ValueError("Vector store is empty; cannot build a chatbot.")

        config = config or get_config()
        embedding_model = embedding_model or EmbeddingModel(
            store.model_name or config.embedding_model
        )
        keyword = KeywordRetriever(store.documents)
        retriever = HybridRetriever(
            vector_store=store,
            embedding_model=embedding_model,
            keyword_retriever=keyword,
            rrf_k=config.rrf_k,
            candidate_pool=config.candidate_pool,
            enable_hybrid=config.enable_hybrid,
        )
        gate = EvidenceGate(config.evidence_threshold)

        if llm is None:
            llm = GroqLLM(config.groq_model, config.groq_api_key)
        if reranker is None and config.enable_reranker:
            reranker = CrossEncoderReranker()

        return cls(
            config=config,
            retriever=retriever,
            gate=gate,
            llm=llm,
            reranker=reranker,
            vector_store=store,
        )

    # ------------------------------------------------------------------ #
    # Main entry point
    # ------------------------------------------------------------------ #
    def ask(self, question: str, top_k: int | None = None) -> ChatResult:
        """Answer a single question with evidence-grounded generation."""
        top_k = top_k or self.config.top_k
        question = (question or "").strip()

        if not question:
            return ChatResult(
                answer=self.config.fallback_response,
                used_fallback=True,
                diagnostics={"reason": "empty_question"},
            )

        outcome = self.retriever.retrieve(question, top_k=top_k)
        results = outcome.results

        if self.reranker is not None and results:
            results = self.reranker.rerank(question, results, top_k=top_k)

        decision = self.gate.evaluate(results, outcome.best_semantic_score)
        diagnostics = {
            "retrieval": outcome.diagnostics(),
            "gate": decision.to_dict(),
            "reranked": self.reranker is not None,
        }

        # Gate closed: refuse without calling the LLM.
        if not decision.sufficient or not results:
            diagnostics["reason"] = "insufficient_evidence"
            return ChatResult(
                answer=self.config.fallback_response,
                sources=[],
                used_fallback=True,
                diagnostics=diagnostics,
            )

        documents = [r.document for r in results]

        # LLM generation (provider errors are service errors, not fallbacks).
        if self.llm is None:
            diagnostics["reason"] = "llm_unavailable"
            return ChatResult(
                answer=SERVICE_ERROR_MESSAGE,
                used_fallback=False,
                error="No LLM configured.",
                diagnostics=diagnostics,
            )

        try:
            answer = self.llm.generate(question, documents)  # type: ignore[attr-defined]
        except LLMError as exc:
            diagnostics["reason"] = "llm_error"
            return ChatResult(
                answer=SERVICE_ERROR_MESSAGE,
                used_fallback=False,
                error=str(exc),
                diagnostics=diagnostics,
            )

        # If the model itself decided the evidence was insufficient.
        if answer.strip().strip('"') == self.config.fallback_response:
            diagnostics["reason"] = "llm_returned_fallback"
            return ChatResult(
                answer=self.config.fallback_response,
                sources=[],
                used_fallback=True,
                diagnostics=diagnostics,
            )

        validation = validate_answer(answer, documents)
        diagnostics["validation"] = validation.to_dict()

        if not validation.valid:
            diagnostics["reason"] = "validation_failed"
            return ChatResult(
                answer=self.config.fallback_response,
                sources=[],
                used_fallback=True,
                diagnostics=diagnostics,
            )

        # Show only sources the model actually cited; fall back to top results.
        if validation.cited_ids:
            sources = [
                r for r in results if r.record_id.lower() in validation.cited_ids
            ]
        else:
            sources = results

        diagnostics["reason"] = "answered"
        return ChatResult(
            answer=answer,
            sources=sources,
            used_fallback=False,
            diagnostics=diagnostics,
        )
