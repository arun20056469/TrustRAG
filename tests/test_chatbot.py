"""Tests for the end-to-end chatbot orchestration and reliability guarantees."""

from __future__ import annotations

from dataclasses import replace

from trustrag.chatbot import TrustRAGChatbot
from trustrag.config import FALLBACK_RESPONSE, SERVICE_ERROR_MESSAGE

from conftest import BadCitationLLM, FakeLLM, RaisingLLM


def _make_chatbot(documents, config, embedding_model, llm):
    cfg = replace(config, evidence_threshold=0.2)
    return TrustRAGChatbot.from_documents(
        documents, config=cfg, llm=llm, embedding_model=embedding_model
    )


def test_supported_question_is_grounded_with_sources(documents, config, embedding_model):
    llm = FakeLLM()
    bot = _make_chatbot(documents, config, embedding_model, llm)
    result = bot.ask("How do I reset my password?", top_k=3)

    assert result.used_fallback is False
    assert result.error is None
    assert result.answer
    assert result.sources
    assert result.sources[0].record_id == "rec-0000"
    assert llm.calls == 1


def test_unsupported_question_returns_exact_fallback_without_calling_llm(
    documents, config, embedding_model
):
    llm = FakeLLM()
    bot = _make_chatbot(documents, config, embedding_model, llm)
    result = bot.ask("quantum chromodynamics", top_k=3)

    assert result.used_fallback is True
    assert result.answer == FALLBACK_RESPONSE
    assert result.sources == []
    assert llm.calls == 0


def test_provider_error_is_service_error_not_fallback(documents, config, embedding_model):
    llm = RaisingLLM()
    bot = _make_chatbot(documents, config, embedding_model, llm)
    result = bot.ask("How do I reset my password?", top_k=3)

    assert result.used_fallback is False
    assert result.error is not None
    assert result.answer == SERVICE_ERROR_MESSAGE
    assert llm.calls == 1


def test_invalid_citation_triggers_fallback(documents, config, embedding_model):
    bot = _make_chatbot(documents, config, embedding_model, BadCitationLLM())
    result = bot.ask("How do I reset my password?", top_k=3)

    assert result.used_fallback is True
    assert result.answer == FALLBACK_RESPONSE
    assert result.diagnostics["reason"] == "validation_failed"


def test_empty_question_returns_fallback(documents, config, embedding_model):
    bot = _make_chatbot(documents, config, embedding_model, FakeLLM())
    result = bot.ask("   ", top_k=3)

    assert result.used_fallback is True
    assert result.answer == FALLBACK_RESPONSE
    assert result.diagnostics["reason"] == "empty_question"


def test_llm_reported_fallback_is_respected(documents, config, embedding_model):
    class FallbackLLM:
        name = "fallback"

        def generate(self, question, docs):
            return FALLBACK_RESPONSE

    bot = _make_chatbot(documents, config, embedding_model, FallbackLLM())
    result = bot.ask("How do I reset my password?", top_k=3)
    assert result.used_fallback is True
    assert result.answer == FALLBACK_RESPONSE
