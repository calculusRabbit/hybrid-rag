"""Keyword search with SQLite FTS5 and reciprocal-rank fusion."""

import re
import sqlite3
from pathlib import Path

STOPWORDS = set(
    "a an the and or of to in on for from with by at as is are was were be been "
    "what which who whom whose where when why how do does did should can could would "
    "will has have had it its this that these those their they you your i we our "
    "according stored page wsu wichita state university s".split()
)


def lexical_query(question):
    terms = []
    seen = set()
    for word in re.findall(r"\w+", question.lower()):
        if len(word) <= 1 or word in STOPWORDS or word in seen:
            continue
        terms.append(word)
        seen.add(word)
        if len(terms) == 32:
            break

    quoted_terms = []
    for term in terms:
        quoted_terms.append('"' + term.replace('"', '""') + '"')
    return " OR ".join(quoted_terms)


def build_lexical(chunks, path):
    path = Path(path)
    if path.exists():
        raise FileExistsError("Use a new lexical-index path")

    database = sqlite3.connect(path)
    database.execute(
        "CREATE VIRTUAL TABLE passages "
        "USING fts5(title, text, tokenize='unicode61')"
    )

    rows = []
    for index, chunk in enumerate(chunks):
        rows.append((index + 1, chunk["title"], chunk["text"]))
    with database:
        database.executemany(
            "INSERT INTO passages(rowid, title, text) VALUES (?, ?, ?)", rows
        )
    return database


def lexical_search(database, question, limit=40):
    query = lexical_query(question)
    if not query:
        return []

    cursor = database.execute(
        "SELECT rowid FROM passages WHERE passages MATCH ? "
        "ORDER BY bm25(passages, 2.0, 1.0), rowid LIMIT ?",
        (query, limit),
    )

    chunk_ids = []
    for row in cursor:
        chunk_ids.append(row[0] - 1)
    return chunk_ids


def fuse(dense_ids, lexical_ids, chunks, limit=5, rrf_k=60):
    scores = {}

    for ranking in [dense_ids, lexical_ids]:
        seen = set()
        rank = 0
        for chunk_index in ranking:
            if chunk_index in seen:
                continue
            seen.add(chunk_index)
            rank += 1
            if chunk_index not in scores:
                scores[chunk_index] = 0.0
            scores[chunk_index] += 1.0 / (rrf_k + rank)

    def ranking_key(chunk_index):
        return (-scores[chunk_index], chunk_index)

    ranked_ids = sorted(scores, key=ranking_key)
    selected = []
    document_counts = {}

    for chunk_index in ranked_ids:
        document_id = chunks[chunk_index]["doc_id"]
        count = document_counts.get(document_id, 0)
        if count >= 2:
            continue
        selected.append((chunk_index, scores[chunk_index]))
        document_counts[document_id] = count + 1
        if len(selected) == limit:
            break

    return selected
