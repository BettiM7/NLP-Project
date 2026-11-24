"""Build offline eval sets for chosen categories, split by HOW the label was obtained (to control bias).

Sets (one question per qkey, first matching set wins):
- probe_known : right answer learned from a RANDOM probe (harvester, policy=probe). Unbiased w.r.t. our models.
- live_wrong  : our system answered wrong live (the label store may still know the answer by elimination).
- live_correct: our system answered right live. Biased in favour of the system that played (regression test).
- probe_wrong : random probe was wrong (only one option eliminated).

    python scripts/agent/build_eval_sets.py --categories ancient_history entertainment science_nature philosophy_psychology --name wiki

Writes data/eval/<name>.jsonl (harvester format + "eval_set") and prints counts.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from mtq.config import DATA_DIR  # noqa: E402
from mtq.labels import OFFICIAL_BASE  # noqa: E402
from mtq.tracing import question_key  # noqa: E402

PRIORITY = ["probe_known", "live_wrong", "live_correct", "probe_wrong"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--categories", nargs="+", required=True)
    p.add_argument("--name", required=True)
    a = p.parse_args()

    found: dict[str, dict] = {}  # qkey -> item with set membership
    def note(key: str, r: dict, options: list[str], s: str) -> None:
        item = found.setdefault(key, {"category": r["category"], "mode": "text", "text": r["text"],
                                      "options": [{"id": i, "text": t} for i, t in enumerate(options)], "sets": set()})
        item["sets"].add(s)

    for path in (DATA_DIR / "questions").glob("*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line) if line.strip() else None
            if not r or not r.get("text") or r["category"] not in a.categories:
                continue
            opts = [o["text"] for o in r["options"]]
            outcome = (r.get("answer") or {}).get("outcome")
            if outcome in ("correct", "wrong"):
                note(question_key(r["text"], opts), r, opts, "probe_known" if outcome == "correct" else "probe_wrong")
    for cfg_path in (DATA_DIR / "runs").glob("*/config.json"):
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if (cfg.get("config") or {}).get("base_url", "").rstrip("/") != OFFICIAL_BASE:
            continue
        for line in (cfg_path.parent / "events.jsonl").read_text(encoding="utf-8").splitlines():
            ev = json.loads(line) if line.strip() else None
            if not ev or ev["category"] not in a.categories or not ev.get("text"):
                continue
            outcome = (ev.get("result") or {}).get("outcome")
            if outcome in ("correct", "wrong"):
                opts = [o["text"] for o in ev["options"]]
                note(ev["qkey"], ev, opts, "live_correct" if outcome == "correct" else "live_wrong")

    out = DATA_DIR / "eval" / f"{a.name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with out.open("w", encoding="utf-8") as f:
        for i, (key, item) in enumerate(found.items()):
            s = next(x for x in PRIORITY if x in item["sets"])
            counts[(item["category"], s)] += 1
            f.write(json.dumps({"question_id": i, "qkey": key, "eval_set": s, **{k: v for k, v in item.items() if k != "sets"}},
                               ensure_ascii=False) + "\n")
    print(f"{sum(counts.values())} questions -> {out.relative_to(ROOT).as_posix()}")
    for s in PRIORITY:
        print(f"  {s:<13}", {c: n for (c, x), n in sorted(counts.items()) if x == s})


if __name__ == "__main__":
    main()
