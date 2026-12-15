"""Build and search a local SQLite FTS5 index of Wikipedia passages."""

import argparse
import json
import re
import sqlite3
import time
from contextlib import closing
from pathlib import Path

_STOPWORDS = set("a an and are as at be by for from has how in is it of on or that the this to was were what when where which who with".split())


def build_index(corpus, output):
    """Index JSONL records with a title and a paragraph or article in text."""
    output = Path(output)
    with output.open("xb"):
        pass
    try:
        with closing(sqlite3.connect(output)) as db, db, Path(corpus).open(encoding="utf-8") as rows:
            db.execute("CREATE VIRTUAL TABLE passages USING fts5(title, text)")
            count = 0
            for line in rows:
                if not line.strip():
                    continue
                row = json.loads(line)
                title, text = row["title"].strip(), row["text"]
                for paragraph in text.splitlines():
                    words = paragraph.split()
                    passages = [(" ".join(words[i:i + 140])) for i in range(0, len(words), 120)]
                    db.executemany("INSERT INTO passages VALUES (?, ?)",
                                   ((title, passage) for passage in passages))
                    count += len(passages)
            if not count:
                raise ValueError("Corpus contained no passages")
    except BaseException:
        output.unlink()
        raise
    return count


def search_passages(index, entity, relation, *, timeout):
    """Require the entity phrase and rank passages with relation terms first."""
    deadline = time.monotonic() + timeout
    entity_words = re.findall(r"[^\W_]+", entity.lower())
    if not entity_words:
        return []
    entity_phrase = '"' + " ".join(entity_words) + '"'
    excluded = _STOPWORDS.union(entity_words)
    relation_words = re.findall(r"[^\W_]+", relation.lower())
    terms = list(dict.fromkeys(word for word in relation_words if word not in excluded))[:12]
    relation_clause = " OR ".join(f'"{term}"' for term in terms)
    uri = Path(index).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=max(0, timeout))) as db:
        db.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
        select = "SELECT rowid, title, text FROM passages WHERE passages MATCH ? "
        rank = "ORDER BY bm25(passages, 2.0, 1.0), rowid LIMIT ?"
        documents = []
        if relation_clause:
            documents = db.execute(
                select + rank, (f"{entity_phrase} AND ({relation_clause})", 4),
            ).fetchall()
        if len(documents) < 4 and time.monotonic() < deadline:
            # Four rows suffice because all duplicates are already in documents.
            seen = {row_id for row_id, _, _ in documents}
            fallback = db.execute(select + rank, (entity_phrase, 4)).fetchall()
            documents.extend(row for row in fallback if row[0] not in seen)
    return [{"title": title, "text": text} for _, title, text in documents[:4]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", help="Wikipedia JSONL with title and text fields")
    parser.add_argument("output", help="Path to a new SQLite index")
    args = parser.parse_args()
    print(f"Indexed {build_index(args.corpus, args.output)} passages")
