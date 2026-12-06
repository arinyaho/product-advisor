"""A generation's SQLite FTS5 keyword index, its people table, and reciprocal rank fusion with the graph result."""

from contextlib import closing
from datetime import datetime
import os
from pathlib import Path
import re
import sqlite3
import tempfile

FILE = "keywords.sqlite"
LIST_LIMIT = 50
AND_MINIMUM = 20
RRF_OFFSET = 60
# ponytail: keyword lists read the first 32 distinct words of a query; raise it if long questions lose their key terms.
MAX_WORDS = 32
# bm25 weights for the text, title and people columns.
WEIGHTS = "1.0, 3.0, 3.0"
PARTICLES = sorted(("은", "는", "이", "가", "을", "를", "의", "에", "에서", "에게", "께", "께서", "와", "과", "로", "으로", "도", "만",
                    "랑", "이랑", "한테", "부터", "까지", "보다", "처럼", "에서는", "에는", "으로는", "로는", "이나", "나", "이랑은"),
                   key=len, reverse=True)
EDGE_PUNCTUATION = re.compile(r"^\W+|\W+$")


def split(query):
    """Return (word, stem) pairs: a word without edge punctuation, and the same word without one trailing Korean particle."""
    pairs = []
    for raw in query.split():
        word = EDGE_PUNCTUATION.sub("", raw)
        if not word or word in PARTICLES:
            continue
        particle = next((p for p in PARTICLES if word.endswith(p) and len(word) - len(p) >= 2), "")
        stem = EDGE_PUNCTUATION.sub("", word[:len(word) - len(particle)]) or word
        if stem not in (pair[1] for pair in pairs):
            pairs.append((word, stem))
    return pairs[:MAX_WORDS]


def words(query):
    return [stem for _, stem in split(query)]


def seconds(value):
    try:
        return datetime.fromisoformat(value).timestamp()
    except (TypeError, ValueError):
        return None


def chunk_time(chunk):
    """The newest message time of a Slack chunk, else the record's event, edit or collection time (validated by Corpus)."""
    times = [t for t in (seconds(m.get("occurred_at")) for m in chunk.get("messages", [])) if t is not None]
    return max(times) if times else seconds(chunk.get("occurred_at") or chunk.get("updated_at") or chunk["collected_at"])


def write(corpus, path):
    """Write the index next to a generation before it is marked ready; a partial file never takes the final name."""
    path = Path(path)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".partial")
    os.close(descriptor)
    try:
        with closing(sqlite3.connect(temporary)) as db, db:
            db.executescript(f"""
                CREATE VIRTUAL TABLE chunks USING fts5(text, title, people, tokenize='unicode61', prefix='2 3');
                CREATE TABLE chunk_meta(rowid INTEGER PRIMARY KEY, chunk_id TEXT NOT NULL UNIQUE, at REAL NOT NULL);
                CREATE TABLE chunk_people(chunk_id TEXT NOT NULL, person_id TEXT, name TEXT NOT NULL,
                                          role TEXT NOT NULL CHECK (role IN ('author', 'mentioned')));
                CREATE INDEX chunk_people_person ON chunk_people(person_id);
            """)
            for rowid, (chunk_id, chunk) in enumerate(corpus.chunks.items(), 1):
                people = corpus.chunk_people[chunk_id]
                names = []
                for row in people:
                    entry = corpus.people.get(row["person_id"]) or {"name": row["name"], "aliases": []}
                    names += [name for name in (entry["name"], *entry["aliases"]) if name not in names]
                db.execute("INSERT INTO chunks(rowid, text, title, people) VALUES (?, ?, ?, ?)", (rowid, chunk["text"], chunk["title"], " ".join(names)))
                db.execute("INSERT INTO chunk_meta VALUES (?, ?, ?)", (rowid, chunk_id, chunk_time(chunk)))
                db.executemany("INSERT INTO chunk_people VALUES (?, ?, ?, ?)", [(chunk_id, row["person_id"], row["name"], row["role"]) for row in people])
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def connect(path):
    return closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True))


def check(path, corpus):
    with connect(path) as db:
        stored = {row[0] for row in db.execute("SELECT chunk_id FROM chunk_meta")}
        indexed = db.execute("SELECT count(*) FROM chunks").fetchone()[0]
    if stored != corpus.chunks.keys() or indexed != len(stored):
        raise ValueError("The keyword index differs from the authorized snapshot")


def match(terms, operator):
    return f" {operator} ".join('"' + term.replace('"', '""') + '"*' for term in terms)


def named_people(pairs, people):
    """Return the person_ids whose name or alias equals a query word or run of words, with the matched positions and forms."""
    found, used = [], {}
    for person, entry in people.items():
        for name in (entry["name"], *entry["aliases"]):
            tokens = name.casefold().split()
            start = next((start for start in range(len(pairs) - len(tokens) + 1)
                          if all(token in (word.casefold(), stem.casefold()) for token, (word, stem) in zip(tokens, pairs[start:]))), None)
            if start is not None:
                found.append(person)
                used.update((start + offset, word) for offset, word in enumerate(name.split()))
                break
    return found, used


def search(path, query, people):
    """Return the keyword ranked lists for a query: chunks holding its words, then a named person's chunks."""
    pairs = split(query)
    if not pairs:
        return []
    persons, used = named_people(pairs, people)
    # A matched name is searched as written, so 박지은 does not lose its last syllable as a particle.
    terms = [used.get(position, stem) for position, (_, stem) in enumerate(pairs)]
    remaining = [stem for position, (_, stem) in enumerate(pairs) if position not in used]
    ranked = f"SELECT m.chunk_id FROM chunks JOIN chunk_meta m ON m.rowid = chunks.rowid WHERE chunks MATCH ? ORDER BY bm25(chunks, {WEIGHTS}) LIMIT {LIST_LIMIT}"
    with connect(path) as db:
        found = [row[0] for row in db.execute(ranked, (match(terms, "AND"),))]
        if len(found) < AND_MINIMUM and len(terms) > 1:
            found += [key for (key,) in db.execute(ranked, (match(terms, "OR"),)) if key not in found]
        lists = [found[:LIST_LIMIT]]
        if persons:
            marks = ",".join("?" * len(persons))
            scored = f"LEFT JOIN (SELECT rowid, bm25(chunks, {WEIGHTS}) AS score FROM chunks WHERE chunks MATCH ?) s ON s.rowid = m.rowid" if remaining else ""
            order = "s.score IS NULL, s.score, m.at DESC" if remaining else "m.at DESC"
            lists.append([row[0] for row in db.execute(
                f"SELECT m.chunk_id FROM chunk_meta m {scored} WHERE m.chunk_id IN (SELECT chunk_id FROM chunk_people WHERE person_id IN ({marks})) "
                f"ORDER BY {order}, m.rowid LIMIT {LIST_LIMIT}",
                ([match(remaining, "OR")] if remaining else []) + persons)])
    return lists


def fuse(lists):
    """Reciprocal rank fusion with offset 60 over lists cut at 50; the first list's order settles ties."""
    scores = {}
    for ranked in lists:
        for rank, key in enumerate(ranked[:LIST_LIMIT], 1):
            scores[key] = scores.get(key, 0) + 1 / (RRF_OFFSET + rank)
    return sorted(scores, key=lambda key: -scores[key])
