"""Merge a teammate's live Rehearsal log (one served question per line) into THE question store.

Input format (e.g. rehearsal_live_20261125.jsonl): {round_id, mode, category, question_id, text,
options: [{id, text}], served_at, answer: {option_text, outcome, points, source?}, live_answer?,
reference_review?, correction_note?}.

The server's verdict is the only thing that becomes a serving:
- `live_answer` (when present) holds what the server graded; `answer` is then a manual correction.
- otherwise `answer` is the server verdict, but only if it carries points (the server always returns
  points for a correct answer). "correct" with null points was edited by hand and is imported as a
  serving without outcome. (In rehearsal_live_20261123 all 6 such lines were server-WRONG answers; the
  real verdicts are in Mike's live_results/live_20261123T154012_472081Z.json, which we attached as
  `live_answer` before importing.)
Manual corrections (`answer.source == "curated"`, `reference_review`, `correction_note`, points-less
"correct") go to the question's `reviews` list. They never change the derived `answer` field.
Idempotent: running it twice adds nothing new.

    python scripts/agent/import_rehearsal_log.py PATH/rehearsal_live_*.jsonl --team shared [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from mtq import questions  # noqa: E402
from mtq.tracing import norm_text, question_key  # noqa: E402


def server_verdict(r: dict) -> tuple[str | None, str | None, int | None]:
    """(chosen_text, outcome, points) as graded by the server, or outcome None if not verifiable."""
    live = r.get("live_answer")
    if live:
        return live.get("option_text"), live.get("outcome"), live.get("points")
    a = r["answer"]
    if a.get("source") == "curated" or (a.get("outcome") == "correct" and a.get("points") is None):
        return a.get("option_text"), None, None
    return a.get("option_text"), a.get("outcome"), a.get("points")


def review_of(r: dict, source: str) -> dict | None:
    """Manual correction carried by the line, if any (kept apart from the server's verdict)."""
    a, rev = r["answer"], r.get("reference_review") or {}
    edited = a.get("source") == "curated" or (a.get("outcome") == "correct" and a.get("points") is None)
    if not (edited or rev or r.get("correction_note")):
        return None
    return {"source": source, "status": rev.get("status") or "claimed", "text": a.get("option_text"),
            "note": rev.get("note") or r.get("correction_note"), "url": rev.get("source_url")}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("logs", nargs="+")
    p.add_argument("--team", required=True, help="teammate name for provenance")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    store = questions.load()
    before = questions.summary(store)
    c = Counter()
    disagree = []
    for path in a.logs:
        source = f"team:{a.team}:{Path(path).stem}"
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            opts = [o["text"] for o in r["options"]]
            c["already_known" if question_key(r["text"], opts) in store else "new_question"] += 1
            chosen, outcome, points = server_verdict(r)
            q = questions.add(store, text=r["text"], options=opts, category=r["category"], mode=r.get("mode", "text"),
                              ts=r.get("served_at"), source=source, served_id=r.get("question_id"),
                              round_id=r.get("round_id"), chosen_text=chosen, outcome=outcome, points=points)
            c[f"serving:{outcome}"] += 1
            rev = review_of(r, source)
            if rev:
                reviews = q.setdefault("reviews", [])
                if rev not in reviews:
                    reviews.append(rev)
                c[f"review:{rev['status']}"] += 1
                if outcome and rev["text"] and rev["status"] != "unresolved" and (
                    (outcome == "correct") != (norm_text(rev["text"]) == norm_text(chosen or ""))):
                    disagree.append((r["question_id"], r["text"][:70], f"server {outcome}: {chosen!r}",
                                     f"review: {rev['text']!r}"))
    for q in store.values():
        questions.annotate_answer(q)
    print("lines:", dict(c))
    print("store before:", before)
    print("store after: ", questions.summary(store))
    print("answers:", dict(Counter(q["answer"]["status"] for q in store.values())))
    if disagree:
        print(f"\n{len(disagree)} manual reviews contradict the server's grading (server kept):")
        for d in disagree:
            print("  ", *d, sep=" | ")
    if not a.dry_run:
        questions.save(store)
        print("saved", questions.FILE.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
