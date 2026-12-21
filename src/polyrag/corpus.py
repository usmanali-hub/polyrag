"""Loading the bundled synthetic corpus and labelled queries (JSONL)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .bm25 import Document

_DATA_DIR = Path(__file__).resolve().parents[2] / "data"


@dataclass
class Query:
    id: str
    text: str
    lang: str
    relevant: list[str]
    kind: str = "standard"  # "standard" or "hard" (variant/misspelled wording)


def load_corpus(path: Path | None = None) -> list[Document]:
    path = path or (_DATA_DIR / "corpus.jsonl")
    docs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            docs.append(Document(id=row["id"], text=row["text"], lang=row["lang"]))
    return docs


def load_queries(path: Path | None = None) -> list[Query]:
    path = path or (_DATA_DIR / "queries.jsonl")
    queries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            queries.append(
                Query(
                    id=row["id"],
                    text=row["text"],
                    lang=row["lang"],
                    relevant=list(row["relevant"]),
                    kind=row.get("kind", "standard"),
                )
            )
    return queries
