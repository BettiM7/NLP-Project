"""Descriptive statistics of the harvested questions (agent-written analysis script).

Reads data/questions/round<id>_<mode>.jsonl and writes artifacts/eda/<file stem>.json; prints a summary.

    python scripts/agent/eda_questions.py                          # default: round2_text
    python scripts/agent/eda_questions.py data/questions/round2_voice.jsonl

Purely offline: no server calls.
"""

from __future__ import annotations

import json
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "data" / "questions" / "legacy" / "round2_text.jsonl"  # first harvest (archived); new data: data/questions/questions.jsonl

# Surface patterns worth counting: they hint at how each category was generated.
PATTERNS = {
    "which_best_describes": r"which (of the following )?(statement )?best describes",
    "fundamental_principle": r"fundamental principle",
    "how_does_relate": r"^how (does|did) .* relate",
    "according_to_source": r"according to (the|his|her) (article|passage|text|statement)",
    "what_term_describes": r"^what term describes",
    "latex": r"\$|\\frac|\\log",
    "student_scenario": r"\ba student\b",
}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    # One row per served question id; a pending question picked up again appears twice: keep the answered copy.
    by_id: dict[int, dict] = {}
    for r in rows:
        if r["question_id"] not in by_id or r.get("answer"):
            by_id[r["question_id"]] = r
    qs = sorted(by_id.values(), key=lambda r: r["question_id"])
    ids = [r["question_id"] for r in qs]

    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in qs:
        by_cat[r["category"]].append(r)

    report = {
        "file": path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path),
        "rows": len(rows),
        "unique_ids": len(qs),
        "id_range": [min(ids), max(ids)],
        "id_gaps": sorted(set(range(min(ids), max(ids) + 1)) - set(ids)),
        "duplicate_texts": [t for t, n in Counter(norm(r["text"]) for r in qs if r["text"]).items() if n > 1],
        "categories": {cat: category_stats(items) for cat, items in sorted(by_cat.items())},
        "overall_probe": probe_stats(qs),
    }

    out = ROOT / "artifacts" / "eda" / f"{path.stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print_summary(report)
    print(f"\nwritten: {out.relative_to(ROOT).as_posix()}")


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def category_stats(items: list[dict]) -> dict:
    texts = [r["text"] or "" for r in items]
    opts = [o["text"] or "" for r in items for o in r["options"]]
    patterns = {k: sum(bool(re.search(p, t, re.I)) for t in texts) for k, p in PATTERNS.items()}
    numeric_q = sum(all(re.fullmatch(r"[-+\d.,/\\{}a-z ^$%]*\d[-+\d.,/\\{}a-z ^$%]*", o["text"] or "", re.I)
                        for o in r["options"]) for r in items)
    return {
        "n": len(items),
        "question_words": summary([len(t.split()) for t in texts]),
        "option_words": summary([len(o.split()) for o in opts]),
        "numeric_option_questions": numeric_q,
        "patterns": patterns,
        "probe": probe_stats(items),
    }


def probe_stats(items: list[dict]) -> dict:
    answered = [r["answer"] for r in items if r.get("answer")]
    outcomes = Counter(a["outcome"] for a in answered)
    points = Counter(a["points"] for a in answered if a["outcome"] == "correct")
    elapsed = [a["elapsed_ms"] for a in answered if a.get("elapsed_ms") is not None]
    n = outcomes["correct"] + outcomes["wrong"]
    return {
        "answered": len(answered),
        "outcomes": dict(outcomes),
        "accuracy": round(outcomes["correct"] / n, 3) if n else None,
        "correct_points": {str(k): v for k, v in sorted(points.items())},  # 1/3/5 = easy/medium/hard
        "score": sum(a["points"] for a in answered),
        "elapsed_ms": summary(elapsed),
    }


def summary(xs: list[float]) -> dict | None:
    if not xs:
        return None
    return {"mean": round(st.mean(xs), 1), "median": st.median(xs), "min": min(xs), "max": max(xs)}


def print_summary(rep: dict) -> None:
    print(f"{rep['file']}: {rep['rows']} rows, {rep['unique_ids']} unique ids "
          f"({rep['id_range'][0]}..{rep['id_range'][1]}, gaps: {rep['id_gaps'] or 'none'})")
    print(f"duplicate question texts: {len(rep['duplicate_texts'])}")
    head = f"{'category':<23}{'n':>4}{'q words':>9}{'opt words':>10}{'numeric':>8}{'probed':>7}{'acc':>6}{'score':>6}  correct pts"
    print("\n" + head + "\n" + "-" * len(head))
    for cat, s in rep["categories"].items():
        p = s["probe"]
        print(f"{cat:<23}{s['n']:>4}{s['question_words']['median']:>9}{s['option_words']['median']:>10}"
              f"{s['numeric_option_questions']:>8}{p['answered']:>7}{str(p['accuracy']):>6}{p['score']:>6}  {p['correct_points']}")
    o = rep["overall_probe"]
    print(f"{'ALL':<23}{rep['unique_ids']:>4}{'':>27}{o['answered']:>7}{str(o['accuracy']):>6}{o['score']:>6}  {o['correct_points']}")
    if o["elapsed_ms"]:
        print(f"\nanswer round-trip (server elapsedMs) for instant probes: {o['elapsed_ms']}")

    print("\nquestion patterns (count of questions per category):")
    keys = list(PATTERNS)
    print(f"{'category':<23}" + "".join(f"{k[:12]:>13}" for k in keys))
    for cat, s in rep["categories"].items():
        print(f"{cat:<23}" + "".join(f"{s['patterns'][k]:>13}" for k in keys))


if __name__ == "__main__":
    main()
