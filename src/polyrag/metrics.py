"""Retrieval metrics: recall@k and mean reciprocal rank (MRR)."""

from __future__ import annotations

from dataclasses import dataclass


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of the relevant documents present in the top k."""
    if not relevant_ids:
        return 0.0
    hits = len(set(retrieved_ids[:k]) & relevant_ids)
    return hits / len(relevant_ids)


def reciprocal_rank(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    """1 / rank of the first relevant document, 0 if none is retrieved."""
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_ids:
            return 1.0 / rank
    return 0.0


@dataclass
class MetricSummary:
    recall_at_1: float
    recall_at_5: float
    mrr: float
    num_queries: int


def summarize(rankings: list[tuple[list[str], set[str]]]) -> MetricSummary:
    """Average recall@1, recall@5 and MRR over (retrieved, relevant) pairs."""
    if not rankings:
        return MetricSummary(0.0, 0.0, 0.0, 0)
    n = len(rankings)
    return MetricSummary(
        recall_at_1=sum(recall_at_k(r, rel, 1) for r, rel in rankings) / n,
        recall_at_5=sum(recall_at_k(r, rel, 5) for r, rel in rankings) / n,
        mrr=sum(reciprocal_rank(r, rel) for r, rel in rankings) / n,
        num_queries=n,
    )
