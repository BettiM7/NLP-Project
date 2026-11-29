"""Break down the errors of one run by category, route, ensemble agreement and question features.

Judges every decision with the CURRENT label store (server verdict > known answer > eliminated option),
tags each question with simple text features, and prints error rates per group. Writes one row per
judged question to artifacts/failures/<run_id>_taxonomy.jsonl for manual root-cause labelling.

Features (regex heuristics, for grouping only):
  context_ref  the question points at a source the model never sees ("the article", "the film", "the couple")
  negation     NOT / EXCEPT / LEAST questions
  vague        "primary", "best describes", "fundamental principle", "key distinction", ...
  numeric      at least three options are numbers / formulas
  reviewed     an imported team log carries a manual review of this question's key (debatable key)

    python scripts/agent/error_taxonomy.py RUN_ID
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from mtq import questions  # noqa: E402
from mtq.labels import build_labels  # noqa: E402
from mtq.metrics import judge, load_events  # noqa: E402

CONTEXT = re.compile(r"\b(the article|the text|the passage|the film|the movie|the series|the show|the couple|the novel|"
                     r"the album|the song|the book|the episode|the character|as described|as highlighted|as mentioned)\b", re.I)
NEGATION = re.compile(r"\b(NOT|EXCEPT|except|LEAST|least likely|false)\b")
VAGUE = re.compile(r"\b(primary|primarily|best describes?|fundamental principle|key distinction|main|most closely|"
                   r"significance|how does .* relate|how did .* (affect|impact|influence))\b", re.I)
WORD = re.compile(r"[A-Za-z]{4,}")


def is_numeric(option: str) -> bool:
    """A number or formula: has a digit and at most two long words ('sqrt', 'inf' are short)."""
    return any(c.isdigit() for c in option) and len(WORD.findall(option)) <= 2


def features(ev: dict, q: dict | None) -> dict:
    text, opts = ev["text"], [o["text"] for o in ev["options"]]
    return {"context_ref": bool(CONTEXT.search(text)), "negation": bool(NEGATION.search(text)),
            "vague": bool(VAGUE.search(text)), "numeric": sum(map(is_numeric, opts)) >= 3,
            "reviewed": bool(q and q.get("reviews"))}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    run = sys.argv[1]
    labels, store = build_labels(), questions.load()
    rows = []
    for ev in load_events([run]):
        ok, basis = judge(ev, labels)
        if ok is None:
            continue
        info, dec = ev.get("solver_info") or {}, ev.get("decision") or {}
        members = info.get("members") or []
        picks = [m.get("option_id") for m in members if "option_id" in m]
        lab = labels.get(ev["qkey"])
        rows.append({
            "qkey": ev["qkey"], "category": ev["category"], "route": (ev.get("route") or {}).get("expert"),
            "ok": ok, "basis": basis, "confidence": dec.get("confidence"),
            "agreement": None if not picks else ("unanimous" if len(set(picks)) == 1 else
                                                 "2-1" if len(set(picks)) == 2 else "split"),
            "fallback": info.get("fallback"), "chosen": dec.get("option_text"),
            "gold": lab.answer() if lab else None, "members": members,
            "text": ev["text"], "options": [o["text"] for o in ev["options"]], **features(ev, store.get(ev["qkey"])),
            "latency_s": ev.get("total_s"),
        })
    out = ROOT / "artifacts" / "failures" / f"{run}_taxonomy.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

    def table(title: str, key) -> None:
        g = defaultdict(lambda: [0, 0])
        for r in rows:
            g[key(r)][0] += 1
            g[key(r)][1] += not r["ok"]
        print(f"\n{title}")
        for k, (n, err) in sorted(g.items(), key=lambda kv: -kv[1][1]):
            print(f"  {str(k):40s} n={n:4d}  errors={err:3d}  err_rate={err / n:.2f}")

    errs = [r for r in rows if not r["ok"]]
    print(f"run {run}: judged {len(rows)}, errors {len(errs)} "
          f"(gold {sum(r['basis'] == 'gold' for r in errs)}, elimination {sum(r['basis'] == 'elimination' for r in errs)})")
    table("by category", lambda r: r["category"])
    table("by route", lambda r: r["route"])
    table("by ensemble agreement (letter route)", lambda r: r["agreement"] if r["route"] != "math" else "math")
    table("by confidence", lambda r: "<0.5" if (r["confidence"] or 0) < 0.5 else "0.5-0.8" if r["confidence"] < 0.8
          else "0.8-0.95" if r["confidence"] < 0.95 else ">=0.95")
    for f in ("context_ref", "negation", "vague", "numeric", "reviewed"):
        table(f"feature {f}", lambda r, f=f: r[f])
    print("\nwrote", out.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
