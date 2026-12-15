"""Merge a teammate's question export (questions_for_team/seen_questions.jsonl) into THE question store.

Export format: one object per question with `attempts: [{source, selected_text, server_outcome}]`.
- Attempts whose source is our own first harvest (`local_test/round2_text.jsonl`, copied from us) are NOT
  imported again (they would double-count our servings); they are only checked for consistency.
- Every other attempt is added as a serving with source "team:<name>:<source file stem>" and a
  timestamp parsed from the source file name when it has one.
- Questions without attempts are still added (with a "seen" serving, no outcome) so the question exists.
Idempotent: running it twice adds nothing new.

    python scripts/agent/import_team_questions.py PATH/seen_questions.jsonl --team mike [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from mtq import questions  # noqa: E402
from mtq.tracing import norm_text, question_key  # noqa: E402

OUR_HARVEST = "local_test/round2_text.jsonl"


def ts_from_source(source: str) -> str | None:
    m = re.search(r"(\d{8})T(\d{6})", source)
    if not m:
        return None
    d, t = m.groups()
    return f"{d[:4]}-{d[4:6]}-{d[6:]}T{t[:2]}:{t[2:4]}:{t[4:]}.000Z"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("export")
    p.add_argument("--team", required=True, help="teammate name for provenance, e.g. mike")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    rows = [json.loads(l) for l in Path(a.export).read_text(encoding="utf-8").splitlines() if l.strip()]
    store = questions.load()
    before = questions.summary(store)
    c = Counter()
    for r in rows:
        opts = [o["text"] for o in r["options"]]
        key = question_key(r["text"], opts)
        c["already_known" if key in store else "new_question"] += 1
        ours = store.get(key)
        for att in r.get("attempts") or []:
            src, outcome = att.get("source", ""), att.get("server_outcome")
            if src == OUR_HARVEST:  # our own data, copied by the teammate: check, don't re-import
                mine = {(norm_text(s["chosen_text"] or ""), s["outcome"]) for s in (ours or {}).get("servings", [])}
                c["harvest_consistent" if (norm_text(att.get("selected_text") or ""), outcome) in mine else "harvest_MISMATCH"] += 1
                continue
            questions.add(store, text=r["text"], options=opts, category=r["category"], mode=r.get("mode", "text"),
                          ts=ts_from_source(src), source=f"team:{a.team}:{Path(src).stem}", served_id=r.get("question_id"),
                          round_id=r.get("round_id"), chosen_text=att.get("selected_text"), outcome=outcome)
            c["imported_attempts"] += 1
        if not r.get("attempts") and key not in store:
            questions.add(store, text=r["text"], options=opts, category=r["category"], mode=r.get("mode", "text"),
                          ts=None, source=f"team:{a.team}:seen", served_id=r.get("question_id"), round_id=r.get("round_id"))
            c["seen_only_added"] += 1
    for q in store.values():
        questions.annotate_answer(q)
    after = questions.summary(store)
    print("export rows:", len(rows), "|", dict(c))
    print("store before:", before)
    print("store after: ", after)
    print("answers:", dict(Counter(q["answer"]["status"] for q in store.values())))
    if not a.dry_run:
        questions.save(store)
        print("saved", questions.FILE.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
