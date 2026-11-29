"""Compare confidence signals: do they separate right from wrong answers, and are they calibrated?

For each run (judged on server/known answers only) and each available signal:
- AUROC: probability that a random right answer gets higher confidence than a random wrong one
  (0.5 = useless, 1.0 = perfect ranking). This is what an answer-or-skip threshold needs.
- ECE: |stated confidence - observed accuracy| averaged over 10 bins (0 = perfectly calibrated).
- skip curve: score if we skip answers below each threshold (+points for right, -1 for wrong).
Signals: logprob (one-token runs), token (answer-letter prob inside structured JSON), verbal
(self-reported), agree (two runs pick the same option -> 1 else 0, needs --pair).

    python scripts/agent/calibration.py RUN_ID [RUN_ID ...] [--pair RUN_A RUN_B]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from mtq.labels import build_labels  # noqa: E402
from mtq.metrics import ece, judge, load_events, points_for  # noqa: E402


def auroc(pairs: list[tuple[float, bool]]) -> float | None:
    pos = [c for c, ok in pairs if ok]
    neg = [c for c, ok in pairs if not ok]
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return round(wins / (len(pos) * len(neg)), 3)


def signals(ev: dict) -> dict[str, float]:
    d, info = ev.get("decision") or {}, ev.get("solver_info") or {}
    out = {}
    if info.get("verbal_confidence") is not None:
        out["verbal"] = float(info["verbal_confidence"])
        if info.get("token_confidence") is not None:
            out["token"] = float(info["token_confidence"])
    elif d.get("confidence") is not None:
        out["logprob"] = float(d["confidence"])
    return out


def report(name: str, rows: list[tuple[dict, bool, float]]) -> None:
    keys = sorted({k for s, _, _ in rows for k in s})
    n_right = sum(ok for _, ok, _ in rows)
    print(f"\n{name}: {len(rows)} judged, accuracy {n_right / len(rows):.3f}")
    for k in keys:
        pairs = [(s[k], ok) for s, ok, _ in rows if k in s]
        curve = []
        for t in (0.0, 0.5, 0.7, 0.9, 0.99):
            score = sum(p for s, ok, p in rows if s.get(k, 1.0) >= t)
            kept = sum(1 for s, _, _ in rows if s.get(k, 1.0) >= t)
            curve.append(f"t={t}: {kept} ans, {score:+.0f}")
        print(f"  {k:<8} AUROC {auroc(pairs)}  ECE {ece(pairs)}  mean {sum(c for c, _ in pairs) / len(pairs):.3f}  | " + " | ".join(curve))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="*")
    p.add_argument("--pair", nargs=2, metavar=("RUN_A", "RUN_B"), help="agreement signal between two runs")
    a = p.parse_args()
    labels = build_labels()
    for run in a.runs:
        rows = []
        for ev in load_events([run]):
            ok, basis = judge(ev, labels)
            if basis in ("server", "gold") and not (ev.get("decision") or {}).get("abstained"):
                rows.append((signals(ev), ok, points_for(ev, ok, labels)))
        report(run, rows)
    if a.pair:
        A = {e["qkey"]: e for e in load_events([a.pair[0]])}
        B = {e["qkey"]: e for e in load_events([a.pair[1]])}
        rows = []
        for k, ea in A.items():
            eb = B.get(k)
            ok, basis = judge(ea, labels)
            if eb is None or basis not in ("server", "gold"):
                continue
            agree = float(ea["decision"]["option_text"] == eb["decision"]["option_text"])
            sig = {**signals(ea), "agree": agree}
            rows.append((sig, ok, points_for(ea, ok, labels)))
        report(f"{a.pair[0]} judged, agreement with {a.pair[1]}", rows)


if __name__ == "__main__":
    main()
