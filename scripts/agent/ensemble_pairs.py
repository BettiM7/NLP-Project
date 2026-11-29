"""Which ensemble members are needed? Re-scores logged ensemble runs for every member subset (no GPU).

Every ensemble trace logs each member's one-token call with its top logprobs. Here the A-D probabilities of
each member are rebuilt from those logprobs (mtq.llm.letter_probs), averaged over every subset of members
(single models, pairs, the full trio), and the argmax is judged against the known answer of the current label
store (gold answers only, so every subset is judged on the same questions). Also reports how often each
subset is "disputed" (not unanimous), which drives --escalate.

    python scripts/agent/ensemble_pairs.py 20261129-102138_offline_5a0471 [more run ids]
Writes artifacts/ensemble/<date>_pairs.json.
"""

from __future__ import annotations

import itertools
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from mtq.labels import build_labels  # noqa: E402
from mtq.llm import LETTERS, letter_probs  # noqa: E402
from mtq.metrics import load_events  # noqa: E402
from mtq.tracing import norm_text  # noqa: E402

MEMBERS = ["qwen3.5:9b", "ministral-3:14b", "gemma4:12b"]


def member_probs(ev: dict) -> dict[str, list[float]] | None:
    """{model: [pA, pB, pC, pD]} from the one-token letter calls of an ensemble trace (first call per model)."""
    out = {}
    for c in ev.get("llm_calls") or []:
        m = c.get("model")
        if m in MEMBERS and m not in out and c.get("top_logprobs") and (c.get("options") or {}).get("num_predict") == 1:
            probs, _ = letter_probs(c["top_logprobs"])
            if probs:
                out[m] = [probs.get(L, 0.0) for L in LETTERS]
    return out if len(out) == len(MEMBERS) else None


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    runs = sys.argv[1:]
    labels = build_labels()
    subsets = [s for k in (1, 2, 3) for s in itertools.combinations(MEMBERS, k)]
    stats = {s: defaultdict(int) for s in subsets}
    per_cat = {s: defaultdict(lambda: [0, 0]) for s in subsets}
    seen = set()
    n = 0
    for ev in load_events([ROOT / "data" / "runs" / r for r in runs]):
        if ev["qkey"] in seen or (ev.get("route") or {}).get("expert") == "math":
            continue
        lab = labels.get(ev["qkey"])
        gold = lab.answer() if lab else None
        probs = member_probs(ev)
        if gold is None or probs is None:
            continue
        seen.add(ev["qkey"])
        n += 1
        texts = [o["text"] for o in ev["options"]]
        for s in subsets:
            avg = [sum(probs[m][k] for m in s) / len(s) for k in range(4)]
            pick = max(range(4), key=avg.__getitem__)
            ok = norm_text(texts[pick]) == gold
            picks = {max(range(4), key=probs[m].__getitem__) for m in s}
            st = stats[s]
            st["correct"] += ok
            disputed = len(picks) > 1 if len(s) > 1 else max(avg) < 0.8
            st["disputed"] += disputed
            st["disputed_wrong"] += disputed and not ok
            st["agreed_wrong"] += (not disputed) and not ok
            per_cat[s][ev["category"]][0] += ok
            per_cat[s][ev["category"]][1] += 1
    cats = sorted({c for s in subsets for c in per_cat[s]})
    print(f"{n} judged letter-route questions (gold answers), runs: {', '.join(runs)}\n")
    print(f"{'members':<44} {'acc':>7} {'disputed':>9} {'err|agreed':>10} " + " ".join(f"{c[:9]:>9}" for c in cats))
    result = {}
    for s in subsets:
        st = stats[s]
        name = "+".join(s)
        agreed = n - st["disputed"]
        result[name] = {"correct": st["correct"], "n": n, "disputed": st["disputed"],
                        "errors_when_agreed": st["agreed_wrong"], "errors_when_disputed": st["disputed_wrong"],
                        "per_category": {c: per_cat[s][c] for c in cats}}
        print(f"{name:<44} {st['correct'] / n:7.3f} {st['disputed']:>9} {st['agreed_wrong']:>4}/{agreed:<5} "
              + " ".join(f"{per_cat[s][c][0] / max(1, per_cat[s][c][1]):9.3f}" for c in cats))
    dest = ROOT / "artifacts" / "ensemble" / f"{time.strftime('%Y-%m-%d')}_pairs.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps({"runs": runs, "n": n, "subsets": result}, indent=1), encoding="utf-8")
    print(f"\nwritten {dest.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
