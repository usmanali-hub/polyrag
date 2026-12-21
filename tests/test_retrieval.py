"""BM25, hybrid, language filter and metrics behavior."""

import re

from polyrag import (
    BM25Index,
    Document,
    HybridRetriever,
    load_corpus,
    load_queries,
    recall_at_k,
    reciprocal_rank,
    summarize,
    token_texts,
)


def _toy_index():
    docs = [
        Document("d1", "the cat sat on the mat", "en"),
        Document("d2", "dogs bark at night", "en"),
        Document("d3", "the cat and the dog", "en"),
    ]
    return BM25Index(token_texts).build(docs)


def test_bm25_relevant_doc_ranks_first():
    results = _toy_index().search("cat mat")
    assert results[0][0].id == "d1"


def test_bm25_no_overlap_returns_nothing():
    assert _toy_index().search("zebra") == []


def test_bm25_rare_term_scores_higher_than_common():
    index = _toy_index()
    # "mat" appears in 1 doc, "the" in 2: rare term must have higher IDF.
    assert index.idf("mat") > index.idf("the")


def test_bm25_scores_positive_and_sorted():
    results = _toy_index().search("cat")
    scores = [s for _, s in results]
    assert all(s > 0 for s in scores)
    assert scores == sorted(scores, reverse=True)


def test_bm25_urdu_query_finds_urdu_doc():
    docs = [
        Document("u1", "مون سون کی بارش سے پانی کھڑا ہو گیا", "ur"),
        Document("u2", "کرکٹ میچ میں جیت حاصل کی", "ur"),
    ]
    index = BM25Index(token_texts).build(docs)
    assert index.search("بارش پانی")[0][0].id == "u1"


def test_naive_ascii_tokenizer_fails_on_urdu():
    # The baseline failure the benchmark measures: no tokens survive.
    naive = lambda text: re.findall(r"[a-z0-9]+", text.lower())  # noqa: E731
    docs = [Document("u1", "مون سون کی بارش", "ur")]
    index = BM25Index(naive).build(docs)
    assert index.search("بارش") == []


def test_stopwords_do_not_outrank_content_words():
    # Without stopword removal, کے (in doc u2 twice) would outrank the
    # hospital document for this variant query; with it, the hybrid's
    # n-gram match on ہسپتالوں/ڈاکٹروں decides.
    from polyrag import STOPWORDS

    docs = [
        Document("u1", "ہسپتال میں مریضوں کی تعداد بڑھ گئی ہے۔ ڈاکٹر نے علاج بتایا", "ur"),
        Document("u2", "زلزلے کے دوران عمارت سے باہر نکل جائیں۔ زلزلے کے بعد ٹیمیں پہنچیں", "ur"),
    ]
    hybrid = HybridRetriever(token_texts, stopwords=STOPWORDS).build(docs)
    assert hybrid.search("ہسپتالوں کے ڈاکٹروں")[0][0].id == "u1"


def test_language_filter_restricts_results():
    docs = [
        Document("u1", "بارش پانی", "ur"),
        Document("h1", "बारिश पानी", "hi"),
        Document("e1", "rain water", "en"),
    ]
    index = BM25Index(token_texts).build(docs)
    assert [d.id for d, _ in index.search("بارش", lang="ur")] == ["u1"]
    assert index.search("بارش", lang="en") == []


def test_hybrid_rescues_misspelling_bm25_misses():
    docs = [
        Document("e1", "the hospital doctor treats patients", "en"),
        Document("e2", "farmers harvest the wheat crop", "en"),
    ]
    bm25 = BM25Index(token_texts).build(docs)
    hybrid = HybridRetriever(token_texts).build(docs)
    assert bm25.search("hospitel docters") == []
    results = hybrid.search("hospitel docters")
    assert results and results[0][0].id == "e1"


def test_hybrid_rescues_urdu_morphological_variant():
    docs = [
        Document("u1", "ہسپتال میں ڈاکٹر علاج کرتا ہے", "ur"),
        Document("u2", "گندم کی فصل اچھی ہے", "ur"),
    ]
    bm25 = BM25Index(token_texts).build(docs)
    hybrid = HybridRetriever(token_texts).build(docs)
    assert bm25.search("ہسپتالوں کے ڈاکٹروں") == []
    results = hybrid.search("ہسپتالوں کے ڈاکٹروں")
    assert results and results[0][0].id == "u1"


def test_hybrid_agrees_with_bm25_on_exact_query():
    hybrid = HybridRetriever(token_texts).build(
        [
            Document("d1", "the cat sat on the mat", "en"),
            Document("d2", "dogs bark at night", "en"),
        ]
    )
    assert hybrid.search("cat mat")[0][0].id == "d1"


def test_hybrid_language_filter():
    docs = [
        Document("u1", "ہسپتال میں ڈاکٹر", "ur"),
        Document("e1", "hospital doctor", "en"),
    ]
    hybrid = HybridRetriever(token_texts).build(docs)
    assert hybrid.search("ہسپتالوں", lang="en") == []
    assert hybrid.search("ہسپتالوں", lang="ur")[0][0].id == "u1"


def test_recall_at_k():
    assert recall_at_k(["a", "b", "c"], {"b"}, 1) == 0.0
    assert recall_at_k(["a", "b", "c"], {"b"}, 5) == 1.0
    assert recall_at_k(["a", "b"], {"a", "c"}, 5) == 0.5
    assert recall_at_k([], {"a"}, 5) == 0.0


def test_reciprocal_rank():
    assert reciprocal_rank(["a", "b"], {"a"}) == 1.0
    assert reciprocal_rank(["a", "b"], {"b"}) == 0.5
    assert reciprocal_rank(["a", "b"], {"z"}) == 0.0


def test_summarize_averages():
    summary = summarize([(["a"], {"a"}), (["x", "b"], {"b"})])
    assert summary.recall_at_1 == 0.5
    assert summary.recall_at_5 == 1.0
    assert summary.mrr == 0.75
    assert summary.num_queries == 2


def test_corpus_and_queries_load_with_expected_sizes():
    docs = load_corpus()
    queries = load_queries()
    assert len(docs) == 60
    assert {lang: sum(1 for d in docs if d.lang == lang) for lang in ("ur", "hi", "en")} == {
        "ur": 20,
        "hi": 20,
        "en": 20,
    }
    assert len(queries) == 30
    doc_ids = {d.id for d in docs}
    for q in queries:
        assert q.relevant and set(q.relevant) <= doc_ids


def test_bundled_corpus_standard_queries_hit_top1():
    docs = load_corpus()
    queries = [q for q in load_queries() if q.kind == "standard"]
    index = BM25Index(token_texts).build(docs)
    for q in queries:
        results = index.search(q.text, top_k=1)
        assert results and results[0][0].id == q.relevant[0], q.id


def test_bundled_corpus_hard_queries_need_hybrid():
    docs = load_corpus()
    hard = [q for q in load_queries() if q.kind == "hard"]
    bm25 = BM25Index(token_texts).build(docs)
    hybrid = HybridRetriever(token_texts).build(docs)
    bm25_hits = sum(
        1 for q in hard if bm25.search(q.text, top_k=5) and bm25.search(q.text, top_k=5)[0][0].id == q.relevant[0]
    )
    hybrid_hits = sum(
        1
        for q in hard
        if hybrid.search(q.text, top_k=5) and hybrid.search(q.text, top_k=5)[0][0].id == q.relevant[0]
    )
    assert hybrid_hits > bm25_hits
