"""Benchmark: polyrag tokenizer + BM25 vs naive ASCII tokenizer + BM25
vs the BM25 + character n-gram hybrid.

Reports recall@1, recall@5, MRR per language and overall, plus mean
per-query latency. Run from the repo root:

    python benchmarks/run_benchmark.py
"""

from __future__ import annotations

import re
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from polyrag import (  # noqa: E402
    STOPWORDS,
    STOPWORDS_EN,
    BM25Index,
    HybridRetriever,
    load_corpus,
    load_queries,
    summarize,
    token_texts,
)


def naive_ascii_tokenize(text: str) -> list[str]:
    """Baseline: whitespace/ASCII tokenizer, as in a naive English pipeline.

    Keeps only [a-z0-9] runs, so Urdu and Hindi text produces no tokens
    at all -- which is exactly the failure this benchmark demonstrates.
    """
    return re.findall(r"[a-z0-9]+", text.lower())


def evaluate(search_fn, queries, top_k: int = 10):
    """Run queries through search_fn; return (rankings, mean latency ms)."""
    rankings = []
    latencies_ms = []
    for q in queries:
        start = time.perf_counter()
        results = search_fn(q.text, top_k=top_k)
        latencies_ms.append((time.perf_counter() - start) * 1000.0)
        rankings.append(([doc.id for doc, _ in results], set(q.relevant)))
    return rankings, statistics.mean(latencies_ms)


def main() -> None:
    docs = load_corpus()
    queries = load_queries()
    print(f"Corpus: {len(docs)} documents, {len(queries)} labelled queries")
    langs = ["ur", "hi", "en"]

    variants = {}

    # Same stopword policy for every variant, so the tokenizer is the
    # only difference between polyrag BM25 and the naive baseline.
    polyrag_bm25 = BM25Index(token_texts, stopwords=STOPWORDS).build(docs)
    variants["polyrag BM25"] = polyrag_bm25.search

    baseline = BM25Index(naive_ascii_tokenize, stopwords=STOPWORDS_EN).build(docs)
    variants["naive ASCII BM25"] = baseline.search

    hybrid = HybridRetriever(token_texts, stopwords=STOPWORDS).build(docs)
    variants["hybrid (BM25+ngram)"] = hybrid.search

    header = f"{'variant':<22} {'lang':<5} {'R@1':>6} {'R@5':>6} {'MRR':>6} {'ms/q':>8}  n"
    print(header)
    print("-" * len(header))
    for name, search_fn in variants.items():
        for lang in langs + ["all"]:
            subset = queries if lang == "all" else [q for q in queries if q.lang == lang]
            rankings, latency = evaluate(search_fn, subset)
            m = summarize(rankings)
            print(
                f"{name:<22} {lang:<5} {m.recall_at_1:>6.3f} {m.recall_at_5:>6.3f} "
                f"{m.mrr:>6.3f} {latency:>8.3f}  {m.num_queries}"
            )
        print()

    # Hard queries only (morphological variants / misspellings): where the
    # n-gram fallback is expected to matter.
    print("Hard queries only (variant or misspelled wording):")
    for name, search_fn in variants.items():
        hard = [q for q in queries if q.kind == "hard"]
        rankings, _ = evaluate(search_fn, hard)
        m = summarize(rankings)
        print(
            f"  {name:<22} R@1 {m.recall_at_1:.3f}  R@5 {m.recall_at_5:.3f}  "
            f"MRR {m.mrr:.3f}  n={m.num_queries}"
        )

    # Cross-script check: an Urdu query against the English documents and
    # vice versa. polyrag does no translation, so this is expected to fail;
    # the numbers are printed so the limitation is measured, not hidden.
    print("\nCross-script check (query language != document language, no translation):")
    for q in queries[:3]:
        results = polyrag_bm25.search(q.text, top_k=3, lang="en")
        print(f"  {q.id} ({q.lang} query, English docs only): {len(results)} results")


if __name__ == "__main__":
    main()
