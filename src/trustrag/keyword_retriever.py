"""BM25 keyword retrieval over the same documents as the vector store.

BM25 is strong at exact identifiers, codes, and rare terms where embeddings can
smooth meaning away. Only documents with a strictly positive BM25 score are
returned, so an unrelated query yields an empty keyword list rather than noise.
"""

from __future__ import annotations

import re
from typing import Sequence

from rank_bm25 import BM25Okapi

from .models import Document, RetrievedDocument

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Common English + question words. Removing these from BM25 keeps lexical scores
# focused on meaningful terms while preserving identifiers, codes, and numbers.
STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "or", "but", "if", "then", "so", "to", "of", "in", "on",
        "at", "by", "for", "with", "about", "into", "over", "after", "before",
        "is", "are", "was", "were", "be", "been", "being", "am", "do", "does",
        "did", "have", "has", "had", "can", "could", "will", "would", "should",
        "shall", "may", "might", "must", "i", "you", "he", "she", "it", "we",
        "they", "me", "my", "our", "your", "their", "his", "her", "its", "us",
        "them", "this", "that", "these", "those", "what", "which", "who", "whom",
        "whose", "when", "where", "why", "how", "get", "got", "please", "the",
        "than", "as", "from", "up", "down", "out", "off", "any", "all", "some",
    }
)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer (keeps codes/identifiers intact)."""
    return _TOKEN_RE.findall(str(text).lower())


def search_tokens(text: str) -> list[str]:
    """Tokenize for BM25: drop stopwords, keep informative words and numbers."""
    return [tok for tok in tokenize(text) if tok not in STOPWORDS]


class KeywordRetriever:
    """In-memory BM25 index over a list of documents."""

    def __init__(self, documents: Sequence[Document]) -> None:
        self.documents: list[Document] = list(documents)
        self._tokenized: list[list[str]] = [search_tokens(doc.text) for doc in self.documents]
        # BM25Okapi raises on an empty corpus; guard for testability.
        self._bm25 = BM25Okapi(self._tokenized) if self._tokenized else None

    def search(self, query: str, top_k: int = 5) -> list[RetrievedDocument]:
        if self._bm25 is None or not self.documents:
            return []

        query_tokens = search_tokens(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        ranked = sorted(
            range(len(self.documents)), key=lambda i: scores[i], reverse=True
        )

        results: list[RetrievedDocument] = []
        rank = 0
        for idx in ranked:
            score = float(scores[idx])
            if score <= 0.0:
                continue
            results.append(
                RetrievedDocument(
                    document=self.documents[idx],
                    score=score,
                    retriever="bm25",
                    rank=rank,
                )
            )
            rank += 1
            if len(results) >= top_k:
                break
        return results
