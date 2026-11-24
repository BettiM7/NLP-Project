"""Collect every system failure from run logs (live and offline) for manual review.

A failure is any of:
- wrong answer (server verdict live; known answer or eliminated option offline, re-judged with the CURRENT label store),
- abstention / solver fallback / error,
- tool errors inside the math expert,
- tight deadline margin (< 10 s) in live runs.

    python scripts/agent/analyze_failures.py            # all runs
    python scripts/agent/analyze_failures.py RUN_ID ...  # selected runs

Writes artifacts/failures/failures.jsonl (one row per failed question) and prints a compact listing.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from mtq.labels import build_labels  # noqa: E402
from mtq.metrics import judge, load_events  # noqa: E402
from mtq.tracing import RUNS_DIR, norm_text  # noqa: E402


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    runs = sys.argv[1:] or sorted(p.name for p in RUNS_DIR.iterdir() if (p / "events.jsonl").exists())
    labels = build_labels()
    rows = []
    for run in runs:
        cfg = json.loads((RUNS_DIR / run / "config.json").read_text(encoding="utf-8"))
        conf = cfg["config"]
        system = conf.get("system") or conf.get("solver")
        math_name = ((conf.get("experts") or {}).get("math") or {}).get("name")
        for ev in load_events([run]):
            ok, basis = judge(ev, labels)
            dec = ev.get("decision") or {}
            info = ev.get("solver_info") or {}
            tool_spans = [s for s in ev.get("spans", []) if s["name"].startswith("tool")]
            tool_errors = [s.get("error") for s in tool_spans if s.get("error")]
            reasons = []
            if ok is False:
                reasons.append("wrong")
            if dec.get("abstained"):
                reasons.append(f"abstain:{dec.get('abstain_reason')}")
            if info.get("fallback"):
                reasons.append(f"fallback:{info['fallback']}")
            if ev.get("error"):
                reasons.append(f"error:{ev['error']['type']}")
            if tool_errors:
                reasons.append(f"tool_errors:{len(tool_errors)}")
            if ev.get("deadline_margin_s") is not None and ev["deadline_margin_s"] < 10:
                reasons.append("tight_margin")
            if not reasons:
                continue
            lab = labels.get(ev.get("qkey"))
            gold = lab.answer() if lab else None
            gold_text = next((o["text"] for o in ev["options"] if gold and norm_text(o["text"]) == gold), None)
            calls = ev.get("llm_calls", [])
            last_reasoning = next((c.get("content") or c.get("thinking") for c in reversed(calls)
                                   if (c.get("content") or c.get("thinking")) and c.get("role") != "final_scoring"), None)
            rows.append({
                "run_id": run, "kind": cfg["kind"], "system": system, "math": math_name, "basis": basis,
                "reasons": reasons, "category": ev["category"], "route": (ev.get("route") or {}).get("expert", "letter"),
                "qkey": ev.get("qkey"), "text": ev["text"], "options": [o["text"] for o in ev["options"]],
                "chosen": dec.get("option_text"), "gold": gold_text, "confidence": dec.get("confidence"),
                "probs": dec.get("probs"), "points": (ev.get("result") or {}).get("points"),
                "steps": info.get("steps"), "tool_runs": info.get("tool_runs"),
                "tool_code": [s.get("input") for s in tool_spans], "tool_out": [s.get("output") or s.get("error") for s in tool_spans],
                "reasoning": (last_reasoning or "")[-1500:], "total_s": ev.get("total_s"), "margin_s": ev.get("deadline_margin_s"),
            })
    out = ROOT / "artifacts" / "failures" / "failures.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    print(f"{len(rows)} failure rows from {len(runs)} runs -> {out.relative_to(ROOT).as_posix()}")
    print("by run/reason:", Counter((r["run_id"][-6:], r["kind"], r["system"], r["math"], tuple(x.split(":")[0] for x in r["reasons"])) for r in rows).most_common())


if __name__ == "__main__":
    main()
