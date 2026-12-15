"""THE question store: data/questions/questions.jsonl, the single source of all questions ever served.

NOT IN GIT: the file is shared separately (git-ignored). Put the received file at
data/questions/questions.jsonl. Full field description: docs/question_store.md;
JSON Schema: data/questions/questions.schema.json.

One line per unique question (identified by `qkey`: text + option set; served ids and option order
change between servings). Each line holds the question and the list of every serving with what we
answered and what the server said:

    {"qkey", "category", "mode", "text", "options": [texts], "first_seen", "last_seen",
     "servings": [{"ts", "source", "run_id", "served_id", "round_id", "chosen_text", "outcome", "points"}]}

Everything else (label store, eval sets, analyses) is derived from this file. Run logs keep their own
copies of questions for per-run analysis, but they are not a source.
Writers: scripts/harvest_questions.py and scripts/play.py (via record()). The file is rewritten
atomically on each update (it is small: hundreds of lines).
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

from mtq.config import DATA_DIR
from mtq.tracing import question_key, utc_now

FILE = DATA_DIR / "questions" / "questions.jsonl"
_lock = threading.Lock()


def load(path: Path = FILE) -> dict[str, dict]:
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            q = json.loads(line)
            out[q["qkey"]] = q
    return out


def annotate_answer(q: dict) -> dict:
    """Derive the `answer` field from the servings (recomputed on every save, never edited by hand).

    status: "server_correct" (a serving with outcome correct chose it), "deduced" (all other options
    were graded wrong), "conflict" (servings disagree), or "unknown"; `wrong` lists options graded wrong.
    """
    from mtq.tracing import norm_text
    by_norm = {norm_text(o): o for o in q["options"]}
    correct = {norm_text(s["chosen_text"]) for s in q["servings"] if s.get("outcome") == "correct" and s.get("chosen_text")}
    wrong = {norm_text(s["chosen_text"]) for s in q["servings"] if s.get("outcome") == "wrong" and s.get("chosen_text")}
    points = next((s.get("points") for s in q["servings"] if s.get("outcome") == "correct" and s.get("points")), None)
    if len(correct) > 1 or correct & wrong:
        status, text = "conflict", None
    elif correct:
        status, text = "server_correct", by_norm.get(next(iter(correct)))
    elif len(wrong) == len(q["options"]) - 1:
        status, text = "deduced", next(o for n, o in by_norm.items() if n not in wrong)
    else:
        status, text = "unknown", None
    q["answer"] = {"status": status, "text": text, "points": points,
                   "wrong": sorted(by_norm[w] for w in wrong if w in by_norm)}
    return q


def save(store: dict[str, dict], path: Path = FILE) -> None:
    for q in store.values():
        annotate_answer(q)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    rows = sorted(store.values(), key=lambda q: (q["first_seen"], q["qkey"]))
    tmp.write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in rows), encoding="utf-8")
    os.replace(tmp, path)


def add(store: dict[str, dict], *, text: str | None, options: list[str], category: str, mode: str = "text",
        ts: str | None = None, source: str, run_id: str | None = None, served_id: int | None = None,
        round_id: int | None = None, chosen_text: str | None = None, outcome: str | None = None,
        points: int | None = None, audio: dict | None = None) -> dict:
    """Add one serving (in memory). Voice questions without text are keyed by served id until transcribed."""
    ts = ts or utc_now()
    key = question_key(text, options) if text else f"voice:{served_id}"
    q = store.get(key)
    if q is None:
        q = store[key] = {"qkey": key, "category": category, "mode": mode, "text": text, "options": options,
                          "first_seen": ts, "last_seen": ts, "servings": []}
    serving = {"ts": ts, "source": source, "run_id": run_id, "served_id": served_id, "round_id": round_id,
               "chosen_text": chosen_text, "outcome": outcome, "points": points}
    if audio:
        serving["audio"] = audio
    if serving not in q["servings"]:  # idempotent (re-migration, retries)
        q["servings"].append(serving)
        q["servings"].sort(key=lambda s: s["ts"] or "")
        q["first_seen"] = min(q["first_seen"], ts)
        q["last_seen"] = max(q["last_seen"], ts)
    return q


def record(**serving) -> dict:
    """Load, add one serving, save. Use from play/harvest loops (one call per served question)."""
    with _lock:
        store = load()
        q = add(store, **serving)
        save(store)
        return q


def as_rows(store: dict[str, dict] | None = None, categories: list[str] | None = None) -> list[dict]:
    """Questions as solver input rows: {question_id, qkey, category, mode, text, options: [{id, text}]}."""
    store = load() if store is None else store
    rows = []
    for i, q in enumerate(store.values()):
        if q.get("text") and (not categories or q["category"] in categories):
            rows.append({"question_id": i, "qkey": q["qkey"], "category": q["category"], "mode": q["mode"],
                         "text": q["text"], "options": [{"id": k, "text": t} for k, t in enumerate(q["options"])]})
    return rows


def summary(store: dict[str, dict] | None = None) -> dict:
    store = load() if store is None else store
    servings = [s for q in store.values() for s in q["servings"]]
    return {"questions": len(store), "servings": len(servings),
            "by_category": dict(sorted({c: sum(q["category"] == c for q in store.values())
                                        for c in {q["category"] for q in store.values()}}.items())),
            "served_more_than_once": sum(len(q["servings"]) > 1 for q in store.values()),
            "answered_servings": sum(s["outcome"] in ("correct", "wrong") for s in servings)}
