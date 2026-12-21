"""Okapi BM25 over an arbitrary tokenizer.

The tokenizer is injected, so the same BM25 implementation serves the
polyrag script-aware tokenizer and the naive ASCII baseline in the
benchmark -- the only difference between those two variants is tokenization.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Iterable


@dataclass
class Document:
    id: str
    text: str
    lang: str = ""


class BM25Index:
    def __init__(
        self,
        tokenize_fn: Callable[[str], list[str]],
        k1: float = 1.5,
        b: float = 0.75,
        stopwords: frozenset[str] | None = None,
    ) -> None:
        self._tokenize = tokenize_fn
        self.k1 = k1
        self.b = b
        self._stopwords = stopwords or frozenset()
        self._docs: list[Document] = []
        self._doc_tokens: list[list[str]] = []
        self._doc_tf: list[Counter] = []
        self._idf: dict[str, float] = {}
        self._avg_len = 0.0

    def _tokens(self, text: str) -> list[str]:
        return [t for t in self._tokenize(text) if t not in self._stopwords]

    def add(self, doc: Document) -> None:
        tokens = self._tokens(doc.text)
        self._docs.append(doc)
        self._doc_tokens.append(tokens)
        self._doc_tf.append(Counter(tokens))

    def build(self, docs: Iterable[Document]) -> "BM25Index":
        for doc in docs:
            self.add(doc)
        n = len(self._docs)
        if n == 0:
            return self
        self._avg_len = sum(len(t) for t in self._doc_tokens) / n
        df: Counter = Counter()
        for tokens in self._doc_tokens:
            df.update(set(tokens))
        # Robertson/Spärck Jones IDF with the +1 smoothing used by Lucene,
        # so IDF is always positive.
        self._idf = {
            term: math.log(1.0 + (n - count + 0.5) / (count + 0.5))
            for term, count in df.items()
        }
        return self

    @property
    def documents(self) -> list[Document]:
        return list(self._docs)

    def doc_tokens(self, index: int) -> list[str]:
        return self._doc_tokens[index]

    def idf(self, term: str) -> float:
        return self._idf.get(term, 0.0)

    def score_all(self, query: str) -> list[tuple[int, float]]:
        """BM25 score of every document for the query (0.0 when no overlap)."""
        query_terms = self._tokens(query)
        scores: list[tuple[int, float]] = []
        for i, tf in enumerate(self._doc_tf):
            doc_len = len(self._doc_tokens[i])
            if doc_len == 0 or not query_terms:
                scores.append((i, 0.0))
                continue
            length_norm = 1.0 - self.b + self.b * (doc_len / self._avg_len if self._avg_len else 1.0)
            score = 0.0
            for term in query_terms:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                score += idf * (freq * (self.k1 + 1.0)) / (freq + self.k1 * length_norm)
            scores.append((i, score))
        return scores

    def search(
        self, query: str, top_k: int = 10, lang: str | None = None
    ) -> list[tuple[Document, float]]:
        scored = [
            (self._docs[i], s)
            for i, s in self.score_all(query)
            if s > 0.0 and (lang is None or self._docs[i].lang == lang)
        ]
        scored.sort(key=lambda pair: (-pair[1], pair[0].id))
        return scored[:top_k]
