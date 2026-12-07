from contextlib import closing
from datetime import datetime
import fcntl
import glob
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile
import unicodedata

FILE = "keywords.sqlite"
LIST_LIMIT = 100
AND_MINIMUM = 20
RRF_OFFSET = 60
MAX_WORDS = 32
MAX_NAME_WORDS = 4
BM25_TEXT_TITLE_PEOPLE = "1.0, 3.0, 3.0"
PARTICLES = sorted(("은", "는", "이", "가", "을", "를", "의", "에", "에서", "에게", "께", "께서", "와", "과", "로", "으로", "도", "만",
                    "랑", "이랑", "한테", "부터", "까지", "보다", "처럼", "에서는", "에는", "으로는", "로는", "이나", "나", "이랑은"),
                   key=len, reverse=True)
EDGE_PUNCTUATION = re.compile(r"^\W+|\W+$")
NAME_SUFFIX = re.compile("(?:님|씨)?(?:" + "|".join(PARTICLES) + ")?")
SLACK_MENTION = re.compile(r"<@([UW][A-Z0-9]+)(?:\|[^>]*)?>")


def nfc(text):
    return unicodedata.normalize("NFC", text)


def mentioned(text, people):
    return [person for person in SLACK_MENTION.findall(text) if person in people]


def render_mentions(text, people):
    return SLACK_MENTION.sub(lambda mention: "@" + people[mention[1]]["name"] if mention[1] in people else mention[0], text)


def name_key(name):
    return "".join(EDGE_PUNCTUATION.sub("", part) for part in nfc(name).casefold().split())


def split(query):
    pairs = []
    for raw in nfc(query).split():
        word = EDGE_PUNCTUATION.sub("", raw)
        if not word or word in PARTICLES:
            continue
        particle = next((p for p in PARTICLES if word.endswith(p) and len(word) - len(p) >= 2), "")
        stem = EDGE_PUNCTUATION.sub("", word[:len(word) - len(particle)]) or word
        if stem not in (pair[1] for pair in pairs):
            pairs.append((word, stem))
    return pairs[:MAX_WORDS]


def seconds(value):
    try:
        return datetime.fromisoformat(value).timestamp()
    except (TypeError, ValueError):
        return None


def chunk_time(chunk):
    times = [t for t in (seconds(m.get("occurred_at")) for m in chunk.get("messages", [])) if t is not None]
    return max(times) if times else seconds(chunk.get("occurred_at") or chunk.get("updated_at") or chunk["collected_at"])


def write(corpus, path, *, keep_existing=False):
    path = Path(path)
    with open(path.with_name(path.name + ".lock"), "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for orphan in path.parent.glob(glob.escape(path.name) + ".*.partial*"):
            orphan.unlink()
        if not (keep_existing and path.is_file()):
            write_unlocked(corpus, path)


def write_unlocked(corpus, path):
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".partial")
    os.close(descriptor)
    try:
        with closing(sqlite3.connect(temporary)) as db, db:
            db.executescript("""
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
                db.execute("INSERT INTO chunks(rowid, text, title, people) VALUES (?, ?, ?, ?)",
                           (rowid, nfc(render_mentions(chunk["text"], corpus.people)), nfc(chunk["title"]), nfc(" ".join(names))))
                db.execute("INSERT INTO chunk_meta VALUES (?, ?, ?)", (rowid, chunk_id, chunk_time(chunk)))
                db.executemany("INSERT INTO chunk_people VALUES (?, ?, ?, ?)",
                               [(chunk_id, row["person_id"], row["name"], row["role"]) for row in people])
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


def phrase(text):
    return '"' + text.replace('"', '""') + '"'


def name_at(folded, start, names):
    best = None
    for count in range(1, min(MAX_NAME_WORDS, len(folded) - start) + 1):
        run, before = "".join(folded[start:start + count]), len("".join(folded[start:start + count - 1]))
        end = next((end for end in range(len(run), before, -1) if run[:end] in names and NAME_SUFFIX.fullmatch(run[end:])), None)
        if end and (best is None or end > best[0]):
            best = (end, count, names[run[:end]])
    return best


def terms(pairs, people):
    names = {}
    for person, entry in people.items():
        for name in (entry["name"], *entry["aliases"]):
            names.setdefault(name_key(name), []).append((person, nfc(name)))
    folded = [word.casefold() for word, _ in pairs]
    persons, groups, rest, start = [], [], [], 0
    while start < len(pairs):
        if match := name_at(folded, start, names):
            _, count, found = match
            persons += [person for person, _ in found if person not in persons]
            groups.append("(" + " OR ".join(dict.fromkeys(phrase(name) + "*" for _, name in found)) + ")")
            start += count
            continue
        word, stem = pairs[start]
        group = "(" + phrase(word) + "*" + (" OR " + phrase(stem) + "*" if stem != word else "") + ")"
        groups.append(group)
        rest.append(group)
        start += 1
    return persons, groups, rest


def search(path, query, people, excluded=()):
    pairs = split(query)
    if not pairs:
        return []
    persons, groups, rest = terms(pairs, people)
    # Excluded chunks leave before the limit, so a list still holds LIST_LIMIT others.
    skip, skipped = (" AND chunk_id NOT IN (SELECT value FROM json_each(?))", [json.dumps(sorted(excluded))]) if excluded else ("", [])
    ranked = ("SELECT m.chunk_id FROM chunks JOIN chunk_meta m ON m.rowid = chunks.rowid WHERE chunks MATCH ?" + skip + " {} "
              f"ORDER BY bm25(chunks, {BM25_TEXT_TITLE_PEOPLE}), m.rowid LIMIT {LIST_LIMIT}")
    with connect(path) as db:
        found = [key for (key,) in db.execute(ranked.format(""), (" AND ".join(groups), *skipped))]
        if len(found) < AND_MINIMUM and len(groups) > 1:
            found += [key for (key,) in db.execute(ranked.format(""), ("{text title} : (" + " OR ".join(groups) + ")", *skipped))
                      if key not in found]
        lists = [found]
        if persons:
            marks = ",".join("?" * len(persons))
            theirs = (f"SELECT m.rowid FROM chunk_people p JOIN chunk_meta m ON m.chunk_id = p.chunk_id "
                      f"WHERE p.person_id IN ({marks})")
            if rest:
                # The unary + keeps FTS5 from rerunning the match once per listed rowid.
                rows = db.execute(ranked.format(f"AND +chunks.rowid IN ({theirs})"),
                                  ["{text title} : (" + " OR ".join(rest) + ")", *skipped, *persons])
            else:
                rows = db.execute(f"SELECT chunk_id FROM chunk_meta WHERE rowid IN ({theirs}){skip} ORDER BY at DESC, rowid LIMIT {LIST_LIMIT}",
                                  [*persons, *skipped])
            lists.append([key for (key,) in rows])
    return lists


def fuse(lists):
    scores = {}
    for ranked in lists:
        for rank, key in enumerate(ranked[:LIST_LIMIT], 1):
            scores[key] = scores.get(key, 0) + 1 / (RRF_OFFSET + rank)
    return sorted(scores, key=lambda key: -scores[key])
