"""Character n-gram fallback scorer and the BM25 + n-gram hybrid.

BM25 over exact tokens fails when a query word is a morphological variant
or a misspelling of the indexed word (Urdu ہسپتالوں vs ہسپتال, Hindi
अस्पतालों vs अस्पताल, English "hospitel" vs "hospital"). Character
n-grams still overlap heavily in those cases, so the hybrid combines:

    score = alpha * bm25 / max_bm25 + (1 - alpha) * ngram / max_ngram

over the union of both candidate sets. When BM25 finds nothing, the
hybrid ranking is exactly the n-gram ranking (the fallback).
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Callable

from .bm25 import BM25Index, Document


def char_ngrams(tokens: list[str], n_min: int = 3, n_max: int = 5) -> Counter:
    """Character n-grams of each token, with ^ and $ boundary markers."""
    grams: Counter = Counter()
    for token in tokens:
        padded = f"^{token}$"
        for n in range(n_min, n_max + 1):
            for i in range(len(padded) - n + 1):
                grams[padded[i : i + n]] += 1
    return grams


def _cosine(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    dot = sum(count * b.get(gram, 0) for gram, count in a.items())
    if dot == 0:
        return 0.0
    norm_a = math.sqrt(sum(c * c for c in a.values()))
    norm_b = math.sqrt(sum(c * c for c in b.values()))
    return dot / (norm_a * norm_b)


class NGramIndex:
    """Token-level fuzzy scorer.

    A document's score is the mean over query tokens of the best cosine
    similarity between that query token's character n-grams and any single
    document token's n-grams. Token-level matching (rather than one cosine
    over the whole document) keeps a short document from winning on a
    common word alone, and lets one strong variant match
    (ہسپتالوں ~ ہسپتال) count at full weight.
    """

    def __init__(
        self,
        tokenize_fn: Callable[[str], list[str]],
        stopwords: frozenset[str] | None = None,
    ) -> None:
        self._tokenize = tokenize_fn
        self._stopwords = stopwords or frozenset()
        self._docs: list[Document] = []
        self._doc_token_grams: list[list[Counter]] = []

    def _tokens(self, text: str) -> list[str]:
        return [t for t in self._tokenize(text) if t not in self._stopwords]

    def build(self, docs: list[Document]) -> "NGramIndex":
        self._docs = list(docs)
        self._doc_token_grams = [
            [char_ngrams([token]) for token in self._tokens(d.text)] for d in self._docs
        ]
        return self

    def score_all(self, query: str) -> list[tuple[int, float]]:
        query_token_grams = [char_ngrams([t]) for t in self._tokens(query)]
        if not query_token_grams:
            return [(i, 0.0) for i in range(len(self._docs))]
        scores: list[tuple[int, float]] = []
        for i, token_grams in enumerate(self._doc_token_grams):
            if not token_grams:
                scores.append((i, 0.0))
                continue
            total = 0.0
            for q_grams in query_token_grams:
                total += max(_cosine(q_grams, d_grams) for d_grams in token_grams)
            scores.append((i, total / len(query_token_grams)))
        return scores


class HybridRetriever:
    """BM25 (polyrag tokenizer) combined with the character n-gram scorer."""

    def __init__(
        self,
        tokenize_fn: Callable[[str], list[str]],
        alpha: float = 0.6,
        candidate_k: int = 20,
        stopwords: frozenset[str] | None = None,
    ) -> None:
        self._tokenize = tokenize_fn
        self.alpha = alpha
        self.candidate_k = candidate_k
        self.bm25 = BM25Index(tokenize_fn, stopwords=stopwords)
        self.ngrams = NGramIndex(tokenize_fn, stopwords=stopwords)
        self._docs: list[Document] = []

    def build(self, docs: list[Document]) -> "HybridRetriever":
        self._docs = list(docs)
        self.bm25.build(docs)
        self.ngrams.build(docs)
        return self

    def search(
        self, query: str, top_k: int = 10, lang: str | None = None
    ) -> list[tuple[Document, float]]:
        bm25_scores = dict(self.bm25.score_all(query))
        ngram_scores = dict(self.ngrams.score_all(query))

        def top(scores: dict[int, float]) -> set[int]:
            ranked = sorted(
                (i for i, s in scores.items() if s > 0.0),
                key=lambda i: -scores[i],
            )
            return set(ranked[: self.candidate_k])

        candidates = top(bm25_scores) | top(ngram_scores)
        if lang is not None:
            candidates = {i for i in candidates if self._docs[i].lang == lang}
        if not candidates:
            return []

        max_bm25 = max((bm25_scores[i] for i in candidates), default=0.0)
        max_ngram = max((ngram_scores[i] for i in candidates), default=0.0)

        combined: list[tuple[Document, float]] = []
        for i in candidates:
            bm25_part = bm25_scores[i] / max_bm25 if max_bm25 > 0 else 0.0
            ngram_part = ngram_scores[i] / max_ngram if max_ngram > 0 else 0.0
            score = self.alpha * bm25_part + (1.0 - self.alpha) * ngram_part
            if score > 0.0:
                combined.append((self._docs[i], score))
        combined.sort(key=lambda pair: (-pair[1], pair[0].id))
        return combined[:top_k]
