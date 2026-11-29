"""Analyse a blind-answer run: decision paths, offline policy comparison, agreement as confidence.

    python scripts/agent/analyze_blind.py BLIND_RUN_ID --eval data/eval/all.jsonl

Every question's log holds the MC answer, the blind answer, its matched option, steering results and
the final choice, so alternative decision policies can be scored on the SAME questions without new
model calls. Judging uses the label store (known answers; eliminated options count as known-wrong),
split by eval set (probe_* = unbiased, live_* = biased toward the system that played them).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from mtq.labels import build_labels  # noqa: E402
from mtq.metrics import load_events  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts" / "agent"))
from calibration import auroc  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--eval", default=str(ROOT / "data" / "eval" / "all.jsonl"))
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    labels = build_labels()
    sets = {json.loads(l)["qkey"]: json.loads(l)["eval_set"] for l in Path(a.eval).read_text(encoding="utf-8").splitlines() if l.strip()}
    evs = load_events([a.run])

    def judge(ev, text):
        lab = labels.get(ev["qkey"])
        return lab.judge(text) if (lab and text) else None

    policies = {
        "mc_only": lambda g: g.get("mc_text"),
        "as_run (agree / reveal)": lambda g: g.get("final_text"),
        "blind_match_else_mc": lambda g: g.get("blind_text") or g.get("mc_text"),
        "blind_if_mc_unsure(<0.9)": lambda g: g.get("blind_text") if (g.get("blind_text") and g.get("mc_conf", 1) < 0.9) else g.get("mc_text"),
        "reveal_if_any_else_mc": lambda g: g.get("reveal_text") or g.get("mc_text"),
    }
    paths = Counter()
    per_path = defaultdict(Counter)
    pol = defaultdict(Counter)
    agree_pairs, conf_pairs = [], []
    switch = Counter()
    for ev in evs:
        g = dict((ev.get("solver_info") or {}).get("blind") or {})
        g["final_text"] = (ev.get("decision") or {}).get("option_text")
        s = sets.get(ev["qkey"], "?")
        path = g.get("final_by", "?")
        paths[(path, g.get("blindable"))] += 1
        jf = judge(ev, g["final_text"])
        per_path[path][str(jf)] += 1
        for name, f in policies.items():
            j = judge(ev, f(g))
            pol[name][f"{s}:{j}"] += 1
        jm = judge(ev, g.get("mc_text"))
        if jm is not None and jf is not None and g.get("mc_text") != g["final_text"]:
            switch[f"{'wrong' if not jm else 'right'}->{'right' if jf else 'wrong'}"] += 1
        if jm is not None and labels.get(ev["qkey"]) and labels[ev["qkey"]].answer() is not None:
            agree_pairs.append((1.0 if g.get("agree") else (0.5 if g.get("blindable") != "ok" else 0.0), jm))
            conf_pairs.append((g.get("mc_conf", 0.0), jm))

    print(f"run {a.run}: {len(evs)} questions")
    print("\ndecision paths (final_by, blindability):")
    for (path, bl), n in paths.most_common():
        print(f"  {path:<24} {bl:<26} {n:>4}")
    print("\nfinal answer correctness per path (True/False/None=unknown):")
    for path, c in per_path.items():
        print(f"  {path:<24} right={c['True']:>3} wrong={c['False']:>3} unknown={c['None']:>3}")
    print("\nchanges vs the MC answer (where both are judgeable):", dict(switch))
    print("\npolicies on the same questions (unbiased: probe_known right/25, probe_wrong elim hits/95; biased: live sets):")
    print(f"  {'policy':<28}{'probe_known':>12}{'probe_wrong':>12}{'err est':>9}{'live_correct':>13}{'live_wrong':>11}")
    for name in policies:
        c = pol[name]
        pk, pw = c["probe_known:True"], c["probe_wrong:False"]
        print(f"  {name:<28}{pk:>12}{pw:>12}{(25 - pk) + 3 * pw:>9}{c['live_correct:True']:>13}{c['live_wrong:False']:>11}")
    print(f"\nconfidence on known answers ({len(agree_pairs)} q): AUROC mc logprob = {auroc(conf_pairs)}, "
          f"AUROC agreement (1 agree / 0.5 not blindable / 0 disagree) = {auroc(agree_pairs)}")
    combo = [(0.5 * c + 0.5 * ag, ok) for (c, ok), (ag, _) in zip(conf_pairs, agree_pairs)]
    print(f"AUROC 0.5*logprob + 0.5*agreement = {auroc(combo)}")
    lat = sorted(ev["total_s"] for ev in evs)
    print(f"\nlatency p50 {lat[len(lat) // 2]:.2f}s  p95 {lat[int(0.95 * len(lat))]:.2f}s  max {lat[-1]:.2f}s")


if __name__ == "__main__":
    main()
