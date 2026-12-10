"""Schema retrieval: BM25 and a character n-gram TF-IDF leg, fused by reciprocal rank.

The source project fused BM25 with a dense-vector leg (fastembed embeddings in pgvector). That needs a
model download and a Postgres extension, so the second leg here is a TF-IDF vector over character
n-grams with cosine similarity (scikit-learn). It is still a similarity-in-vector-space leg that
tolerates typos and word forms ("recommend" finds "recommendations"), so fusion still joins two
rankers that fail in different ways.
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from citygate.agent.catalogue import ColumnDoc

RRF_K = 60  # standard constant for reciprocal rank fusion
CANDIDATE_POOL = 100  # candidates each ranker contributes before fusing

STOPWORDS = frozenset([
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does", "for", "from", "has", "have",
    "how", "i", "in", "is", "it", "its", "many", "me", "much", "of", "on", "or", "per", "that", "the",
    "their", "there", "these", "this", "those", "to", "was", "were", "what", "when", "where", "which",
    "who", "whom", "why", "with",
])


def tokenise(text: str) -> list[str]:
    """Lowercase words without stopwords or digits; underscores split column names into words."""
    return [word for word in re.findall(r"[a-z]+", text.lower()) if word not in STOPWORDS]


class BM25:
    """Okapi BM25 over tokenised documents (the rank_bm25 library is not a dependency)."""

    def __init__(self, documents: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self._k1, self._b = k1, b
        self._term_counts = [Counter(doc) for doc in documents]
        self._lengths = np.array([len(doc) for doc in documents], dtype=float)
        self._average_length = float(self._lengths.mean()) if len(documents) else 0.0
        document_frequency = Counter(term for doc in documents for term in set(doc))
        n = len(documents)
        # The +1 inside the log keeps every weight positive, so a term in most documents never scores below zero.
        self._idf = {t: math.log(1 + (n - df + 0.5) / (df + 0.5)) for t, df in document_frequency.items()}

    def score(self, query: list[str], doc_index: int) -> float:
        counts = self._term_counts[doc_index]
        norm = 1 - self._b + self._b * self._lengths[doc_index] / self._average_length
        total = 0.0
        for term in set(query):
            tf = counts.get(term, 0)
            if tf:
                total += self._idf[term] * tf * (self._k1 + 1) / (tf + self._k1 * norm)
        return total

    def scores(self, query: list[str]) -> np.ndarray:
        return np.array([self.score(query, i) for i in range(len(self._term_counts))])


class SchemaRetriever:
    """Find the columns most relevant to a question with two fused rankers."""

    def __init__(self, docs: list[ColumnDoc]):
        self.docs = docs
        self._bm25 = BM25([tokenise(doc.text) for doc in docs])
        self._vectoriser = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self._matrix = self._vectoriser.fit_transform([doc.text.lower() for doc in docs])

    def bm25_search(self, question: str, k: int) -> list[ColumnDoc]:
        return self._top(self._bm25.scores(tokenise(question)), k)

    def ngram_search(self, question: str, k: int) -> list[ColumnDoc]:
        query = self._vectoriser.transform([question.lower()])
        # TfidfVectorizer rows are L2-normalised, so a dot product is the cosine similarity.
        return self._top((self._matrix @ query.T).toarray().ravel(), k)

    def retrieve(self, question: str, k: int = 25) -> list[ColumnDoc]:
        pool = CANDIDATE_POOL
        return reciprocal_rank_fusion([self.ngram_search(question, pool), self.bm25_search(question, pool)], k)

    def _top(self, scores: np.ndarray, k: int) -> list[ColumnDoc]:
        ranked = np.argsort(-scores, kind="stable")[:k]
        return [self.docs[i] for i in ranked if scores[i] > 0]


def reciprocal_rank_fusion(rankings: list[list[ColumnDoc]], k: int) -> list[ColumnDoc]:
    """Merge ranked lists: a column scores higher the nearer the top it appears in each list."""
    scores: dict[str, float] = {}
    docs: dict[str, ColumnDoc] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking):
            scores[doc.key] = scores.get(doc.key, 0.0) + 1.0 / (RRF_K + rank + 1)
            docs[doc.key] = doc
    best = sorted(scores, key=scores.__getitem__, reverse=True)[:k]
    return [docs[key] for key in best]


def infer_joins(docs: list[ColumnDoc], tables: set[str]) -> list[tuple[str, str, str, str]]:
    """(table, column, owner table, owner column) for keys that several of ``tables`` share.

    The warehouse declares no foreign keys, so a key is inferred: a column ending in ``_id`` (or the
    run id) that is the first column of a dimension table (``dim_asset.asset_id``) or of ``runs`` owns the
    key, and every other table with that column joins to it. Fact and artifact tables never own a key.
    """
    columns_of: dict[str, list[str]] = {}
    for doc in docs:
        columns_of.setdefault(doc.table, []).append(doc.column)
    owners = {
        cols[0]: table
        for table, cols in sorted(columns_of.items(), reverse=True)
        if cols[0].endswith("_id") and (table.startswith("dim_") or table == "runs")
    }
    joins = []
    for table in sorted(tables):
        for column in columns_of.get(table, []):
            owner = owners.get(column)
            if column.endswith("_id") and owner and owner != table and owner in tables:
                joins.append((table, column, owner, column))
    return joins


def render_schema(retrieved: list[ColumnDoc], catalogue: list[ColumnDoc], descriptions: dict[str, str]) -> str:
    """Prompt text for the retrieved columns, plus join keys so the model can connect tables.

    An artifact table is only meaningful for the latest run, so ``runs`` is always included alongside
    one, and join keys are added to each table so a join can be written.
    """
    wanted: dict[str, dict[str, str]] = {}
    for doc in retrieved:
        wanted.setdefault(doc.table, {})[doc.column] = doc.data_type
    types = {doc.key: doc.data_type for doc in catalogue}
    if any(table.startswith("art_") for table in wanted) and any(d.table == "runs" for d in catalogue):
        wanted.setdefault("runs", {}).update(run_id="VARCHAR", started_at=types.get("runs.started_at", "TIMESTAMP"))

    joins = infer_joins(catalogue, set(wanted))
    for table, column, owner, owner_column in joins:
        wanted[table].setdefault(column, types[f"{table}.{column}"])
        wanted[owner].setdefault(owner_column, types[f"{owner}.{owner_column}"])

    lines = []
    for table, columns in wanted.items():
        note = descriptions.get(table)
        lines.append(f"TABLE {table}" + (f"  -- {note}" if note else ""))
        lines.extend(f"  {name} {dtype}" for name, dtype in columns.items())
    if joins:
        lines.append("JOINS: " + "; ".join(f"{t}.{c} = {o}.{oc}" for t, c, o, oc in joins))
    return "\n".join(lines)
