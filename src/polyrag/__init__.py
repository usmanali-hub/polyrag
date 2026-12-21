"""polyrag: Urdu, Hindi and English retrieval in one system.

A script-aware tokenizer plus BM25 and a character n-gram hybrid,
stdlib only.
"""

from .bm25 import BM25Index, Document
from .corpus import Query, load_corpus, load_queries
from .hybrid import HybridRetriever, NGramIndex, char_ngrams
from .metrics import MetricSummary, recall_at_k, reciprocal_rank, summarize
from .tokenizer import STOPWORDS, STOPWORDS_EN, Token, detect_script, token_texts, tokenize

__version__ = "0.1.0"

__all__ = [
    "STOPWORDS",
    "STOPWORDS_EN",
    "BM25Index",
    "Document",
    "HybridRetriever",
    "MetricSummary",
    "NGramIndex",
    "Query",
    "Token",
    "__version__",
    "char_ngrams",
    "detect_script",
    "load_corpus",
    "load_queries",
    "recall_at_k",
    "reciprocal_rank",
    "summarize",
    "token_texts",
    "tokenize",
]
