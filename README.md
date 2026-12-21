# polyrag

Urdu, Hindi and English retrieval in one system: a script-aware tokenizer, BM25, and a character n-gram hybrid fallback, in pure Python (stdlib only, Python 3.12).

## What it does

- **Script-aware tokenizer** for Urdu (Arabic script), Hindi (Devanagari) and English (Latin) in one pipeline: Unicode NFC normalization, per-token script detection, punctuation handling for all three scripts (Urdu ، ؟ ۔, Hindi ।, English . , ? !), combining marks kept attached to their base letters, Urdu ZWNJ kept inside words, Arabic letter variants folded to Urdu forms (ي→ی, ك→ک), tatweel removed, Urdu/Hindi digits folded to ASCII, Latin lowercased with accents folded. Urdu and Hindi characters are never split or stripped.
- **BM25** (Okapi, k1=1.5, b=0.75) over that tokenizer, with small per-language stopword lists applied at index level.
- **Character n-gram fallback**: token-level fuzzy matching (3–5 grams) that rescues morphological variants and misspellings BM25 misses (ہسپتالوں ~ ہسپتال, अस्पतालों ~ अस्पताल, "hospitel" ~ "hospital").
- **Hybrid**: `0.6 · BM25/max + 0.4 · ngram/max` over the union of both candidate sets. When BM25 finds nothing, the hybrid ranking is the n-gram ranking.
- **Language filter**: restrict search to documents of one language (`lang="ur" | "hi" | "en"`).

## Benchmark

Corpus: **60 short synthetic documents** (20 Urdu, 20 Hindi, 20 English; the same 20 topics in each language) and **30 labelled queries** (10 per language; 7 standard, 3 "hard" queries using morphological variants or misspellings). The corpus is synthetic, small, and written by the same author as the queries — read the numbers as a correctness demonstration, not as real-world retrieval quality.

Results from `python benchmarks/run_benchmark.py` (same stopword policy for every variant, so the tokenizer is the only difference between the first two rows):

| variant | lang | R@1 | R@5 | MRR | ms/query |
|---|---|---|---|---|---|
| polyrag tokenizer + BM25 | ur | 0.700 | 0.700 | 0.700 | 0.071 |
| polyrag tokenizer + BM25 | hi | 0.700 | 0.700 | 0.700 | 0.062 |
| polyrag tokenizer + BM25 | en | 0.700 | 0.700 | 0.700 | 0.056 |
| polyrag tokenizer + BM25 | all | 0.700 | 0.700 | 0.700 | 0.058 |
| naive ASCII tokenizer + BM25 | ur | 0.000 | 0.000 | 0.000 | 0.013 |
| naive ASCII tokenizer + BM25 | hi | 0.000 | 0.000 | 0.000 | 0.012 |
| naive ASCII tokenizer + BM25 | en | 0.700 | 0.700 | 0.700 | 0.023 |
| naive ASCII tokenizer + BM25 | all | 0.233 | 0.233 | 0.233 | 0.014 |
| hybrid (BM25 + n-gram) | ur | 1.000 | 1.000 | 1.000 | 6.569 |
| hybrid (BM25 + n-gram) | hi | 1.000 | 1.000 | 1.000 | 7.045 |
| hybrid (BM25 + n-gram) | en | 1.000 | 1.000 | 1.000 | 7.845 |
| hybrid (BM25 + n-gram) | all | 1.000 | 1.000 | 1.000 | 7.212 |

How to read this:

- The naive ASCII tokenizer (`[a-z0-9]+`) scores **exactly 0.000 on Urdu and Hindi**: it extracts no tokens from those scripts at all, so every Urdu/Hindi document is invisible to it. On English it matches polyrag (0.700), which isolates the failure to tokenization, not to BM25.
- polyrag BM25 gets 0.700 in every language: it answers all 7 standard queries per language and misses all 3 hard ones, because a variant word (ہسپتالوں) shares no exact token with the indexed word (ہسپتال). On hard queries only, polyrag BM25 is 0.000 across the board.
- The hybrid answers all 30 queries at rank 1 on this corpus, including all 9 hard ones. That perfect score is a property of this small, clean, single-author corpus — with 60 short documents on 20 well-separated topics, fuzzy token matching has little to confuse it. Do not expect 1.000 on a real collection.
- The hybrid costs ~7.2 ms/query against BM25's 0.058 ms/query (about 120× slower): the n-gram scorer compares every query token against every document token. That is fine at this scale and would need an inverted n-gram index at production scale.

## Failure modes (measured, not hypothetical)

- **Cross-script / cross-lingual retrieval does not work.** An Urdu query restricted to English documents returns 0 results, and an English query restricted to Urdu documents returns 0 results, under both BM25 and the hybrid. polyrag has no translation and no cross-lingual embeddings; a query only finds documents written in its own script.
- **Transliteration is not handled.** Roman Urdu ("barish pani") does not match Urdu-script documents (بارش، پانی). In a test query "barish pani monsoon", only the Latin word "monsoon" matched anything (an English document); the Roman Urdu words matched nothing.
- **No stemming or lemmatization.** Morphological variants are handled only by fuzzy n-gram overlap. A variant with little character overlap with the indexed form will still be missed, and fuzzy matching can promote wrong documents that happen to share letter sequences.
- **No relevance threshold.** The hybrid returns ranked results whenever any n-gram overlaps, even for unrelated queries: "quantum chromodynamics lattice" returns English documents with scores up to 0.4. There is no calibrated cutoff for "no good match".
- **Arabic-script folding is partial.** Only unambiguous folds are applied (ي→ی, ك→ک, ى→ی, hamza-alefs→ا, tatweel removal). Other Arabic/Urdu spelling differences (e.g. ة vs ہ usage, optional diacritics beyond NFC) are left as-is and rely on the n-gram fallback.
- **Script coverage is exactly three scripts.** Other Arabic-script languages (Pashto, Sindhi, Persian) tokenize through the Arabic-script path but have no stopword list or letter folds of their own; Devanagari languages other than Hindi share the Hindi path. Hinglish/code-mixed text tokenizes correctly per token but retrieves only on exact token overlap.
- **Latency scales linearly.** BM25 here scores every document per query and the n-gram scorer compares all token pairs; both need inverted indexes beyond toy scale.

## Design decisions

- **Tokenizer stays faithful; stopwords live in the index.** `tokenize()` preserves every word token, so tokenizer tests assert exact preservation. Stopword removal is a retriever option. This separation was forced by a measured failure: the query ہسپتالوں کے ڈاکٹروں ranked documents containing the common word کے above the hospital document until stopword removal plus token-level n-gram matching fixed it.
- **Token-level, not document-level, n-grams.** Each query token is matched against the single best document token. A whole-document cosine let short documents win on one common word; token-level matching gives one strong variant match full weight.
- **Same BM25 code for the baseline.** The benchmark injects different tokenizers into one BM25 implementation, so the baseline comparison isolates tokenization.
- **Stdlib only.** No dependencies; the whole system is `unicodedata`, `re`, `math` and `collections`.

## How to run

```bash
python -m pytest            # 36 tests
python benchmarks/run_benchmark.py
```

Library use:

```python
import sys; sys.path.insert(0, "src")
from polyrag import HybridRetriever, STOPWORDS, load_corpus, token_texts

docs = load_corpus()
retriever = HybridRetriever(token_texts, stopwords=STOPWORDS).build(docs)
for doc, score in retriever.search("ہسپتالوں کے ڈاکٹروں", top_k=3):
    print(doc.id, round(score, 3))
```

## Layout

- `src/polyrag/tokenizer.py` — script-aware tokenizer, script detection, stopword lists
- `src/polyrag/bm25.py` — Okapi BM25 with injectable tokenizer and language filter
- `src/polyrag/hybrid.py` — character n-gram scorer and the BM25 + n-gram hybrid
- `src/polyrag/metrics.py` — recall@k, MRR
- `src/polyrag/corpus.py` — JSONL corpus/query loading
- `data/corpus.jsonl`, `data/queries.jsonl` — synthetic corpus and labelled queries
- `benchmarks/run_benchmark.py` — the three-variant benchmark above
- `tests/` — 36 pytest tests (tokenizer per script, BM25 sanity, hybrid rescue cases, language filter, metrics, corpus integrity)

## License

MIT. See [LICENSE](LICENSE).
