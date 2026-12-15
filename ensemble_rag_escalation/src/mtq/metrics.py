"""Metrics over run logs (data/runs/<run_id>/events.jsonl), for live and offline runs alike.

Correctness of a decision:
- live run: the server outcome ("correct" / "wrong" / "late"),
- offline run: judged against the label store (observed or deduced answer, or known-wrong options);
  unknown when we have no information about the chosen option.

    events = load_events(["20261122-120000_offline_ab12cd"])
    print(format_table(summarize(events, labels)))
"""

from __future__ import annotations

import json
import statistics as st
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from mtq.labels import Label
from mtq.tracing import RUNS_DIR

MEAN_POINTS = 2.6  # observed mean reward of a correct answer (random probes, round 2); refine as data grows


def load_events(runs: Iterable[str | Path]) -> list[dict]:
    events = []
    for run in runs:
        path = Path(run)
        if not path.exists():
            path = RUNS_DIR / str(run)
        if path.is_dir():
            path = path / "events.jsonl"
        events += [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return events


def judge(ev: dict, labels: dict[str, Label] | None = None) -> tuple[bool | None, str | None]:
    """(correct?, basis) for the decision in one trace.

    basis: "server" (live outcome), "gold" (answer known from labels) or "elimination" (only known
    that the chosen option is wrong). Accuracy/score use server+gold only: counting elimination hits
    would bias accuracy downwards, because picks of not-yet-eliminated options stay unjudged.
    """
    res, dec = ev.get("result") or {}, ev.get("decision") or {}
    if res.get("outcome") in ("correct", "wrong"):
        return res["outcome"] == "correct", "server"
    lab = labels.get(ev.get("qkey")) if labels else None
    if lab is None or not dec.get("option_text"):
        return None, None
    if lab.answer() is not None:
        return lab.judge(dec["option_text"]), "gold"
    ok = lab.judge(dec["option_text"])
    return (ok, "elimination") if ok is not None else (None, None)


def points_for(ev: dict, ok: bool | None, labels: dict[str, Label] | None) -> float | None:
    """Score of one decision: server points when live; otherwise estimated (+difficulty or mean, -1, 0)."""
    res, dec = ev.get("result") or {}, ev.get("decision") or {}
    if res.get("points") is not None:
        return res["points"]
    if dec.get("abstained") or ok is None:
        return 0.0 if dec.get("abstained") else None
    if not ok:
        return -1.0
    lab = labels.get(ev.get("qkey")) if labels else None
    return float(lab.points) if lab and lab.points else MEAN_POINTS


def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(q * len(xs)))], 3)


def ece(pairs: list[tuple[float, bool]], bins: int = 10) -> float | None:
    """Expected calibration error over (confidence, correct) pairs."""
    if not pairs:
        return None
    buckets: dict[int, list[tuple[float, bool]]] = defaultdict(list)
    for c, ok in pairs:
        buckets[min(bins - 1, int(c * bins))].append((c, ok))
    return round(sum(len(b) / len(pairs) * abs(st.mean(c for c, _ in b) - st.mean(ok for _, ok in b))
                     for b in buckets.values()), 4)


def group_metrics(evs: list[dict], labels: dict[str, Label] | None = None) -> dict:
    judged = [(ev, *judge(ev, labels)) for ev in evs]
    answered = [(ev, ok, b) for ev, ok, b in judged if not (ev.get("decision") or {}).get("abstained", True)]
    gold = [(ev, ok) for ev, ok, b in answered if b in ("server", "gold")]  # unbiased subset
    elim = sum(1 for _, ok, b in answered if b == "elimination")
    pts = [points_for(ev, ok, labels) for ev, ok in gold]
    late = sum((ev.get("result") or {}).get("outcome") == "late" for ev in evs)
    total = [ev["total_s"] for ev in evs if ev.get("total_s") is not None]
    margins = [ev["deadline_margin_s"] for ev in evs if ev.get("deadline_margin_s") is not None]
    conf_pairs = [((ev["decision"] or {}).get("confidence", 0.0), ok) for ev, ok in gold]
    return {
        "n": len(evs),
        "answered": len(answered),
        "abstain_rate": round(1 - len(answered) / len(evs), 3) if evs else None,
        "gold": len(gold),  # answered and judged by server or known answer
        "accuracy": round(sum(ok for _, ok in gold) / len(gold), 3) if gold else None,
        "elim_wrong": elim,  # extra wrong picks known only by elimination (not in accuracy)
        "late": late,
        "errors": sum(ev.get("error") is not None for ev in evs),
        "score": round(sum(pts), 1) if pts else None,  # server points, or estimated on the gold subset
        "score_per_q": round(st.mean(pts), 3) if pts else None,
        "mean_conf": round(st.mean(c for c, _ in conf_pairs), 3) if conf_pairs else None,
        "ece": ece(conf_pairs),
        "p50_s": _pct(total, 0.5),
        "p95_s": _pct(total, 0.95),
        "max_s": max(total) if total else None,
        "min_margin_s": min(margins) if margins else None,
    }


def summarize(events: list[dict], labels: dict[str, Label] | None = None, by: str = "category") -> list[dict]:
    """One row per value of `by` (category / mode / run_id) plus an ALL row."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for ev in events:
        groups[str(ev.get(by))].append(ev)
    rows = [{by: k, **group_metrics(v, labels)} for k, v in sorted(groups.items())]
    rows.append({by: "ALL", **group_metrics(events, labels)})
    return rows


def stage_timings(events: list[dict]) -> list[dict]:
    """p50/p95/max duration per pipeline step (span name) and per-call Ollama timings."""
    spans: dict[str, list[float]] = defaultdict(list)
    for ev in events:
        for sp in ev.get("spans", []):
            spans[sp["name"]].append(sp["dur_s"])
        for call in ev.get("llm_calls", []):
            for k in ("load_s", "prompt_eval_s", "eval_s", "wall_s"):
                if call.get(k) is not None:
                    spans[f"llm.{k}"].append(call[k])
    return [{"stage": k, "n": len(v), "p50_s": _pct(v, 0.5), "p95_s": _pct(v, 0.95), "max_s": round(max(v), 3)}
            for k, v in spans.items()]


def threshold_curve(events: list[dict], labels: dict[str, Label] | None = None,
                    thresholds: Iterable[float] = (0, 0.3, 0.5, 0.7, 0.9, 0.99, 0.999)) -> list[dict]:
    """Score if we only answered when confidence >= t (server/gold-judged decisions only)."""
    data = []
    for ev in events:
        ok, basis = judge(ev, labels)
        dec = ev.get("decision") or {}
        if basis in ("server", "gold") and not dec.get("abstained"):
            data.append((dec.get("confidence", 0.0), points_for(ev, ok, labels)))
    return [{"threshold": t, "answered": sum(c >= t for c, _ in data),
             "score": round(sum(p for c, p in data if c >= t), 1)} for t in thresholds]


def format_table(rows: list[dict]) -> str:
    if not rows:
        return "(no rows)"
    cols = list(rows[0])
    cells = [[("" if r.get(c) is None else str(r.get(c))) for c in cols] for r in rows]
    widths = [max(len(c), *(len(row[i]) for row in cells)) for i, c in enumerate(cols)]
    line = lambda vals: "  ".join(v.rjust(w) if i else v.ljust(w) for i, (v, w) in enumerate(zip(vals, widths)))
    return "\n".join([line(cols), line(["-" * w for w in widths])] + [line(r) for r in cells])
