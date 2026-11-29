"""WER table for ASR benchmark results (scripts/asr_bench.py) against the reference texts of a voice test set.

    python scripts/agent/asr_bench_report.py artifacts/asr/bench/*.json [--manifest data/audio/kokoro/manifest.jsonl]

Normalisation: lower case, words = runs of letters/digits, number words 0-20 -> digits (so "sixteen" = "16").
Reports WER for the question clip, all option clips, and SHORT options (reference <= 3 words: the weak spot),
plus the share of option clips transcribed exactly (after normalisation), and the timings from the bench.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NUM = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                       "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}


def words(text: str) -> list[str]:
    return [NUM.get(w, w) for w in re.findall(r"[a-z0-9]+", (text or "").lower())]


def edits(ref: list[str], hyp: list[str]) -> int:
    d = list(range(len(hyp) + 1))
    for i in range(1, len(ref) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(hyp) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (ref[i - 1] != hyp[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(hyp)]


def score(result: dict, manifest: dict[str, dict]) -> dict:
    acc = {"q": [0, 0], "o": [0, 0], "short": [0, 0], "exact": [0, 0]}
    for qkey, texts in result["texts"].items():
        m = manifest.get(qkey)
        if not m:
            continue
        refs = [m["text"]] + m["options"]
        for k, (ref, hyp) in enumerate(zip(refs, texts)):
            r, h = words(ref), words(hyp)
            e = edits(r, h)
            key = "q" if k == 0 else "o"
            acc[key][0] += e
            acc[key][1] += max(1, len(r))
            if k:
                if len(r) <= 3:
                    acc["short"][0] += e
                    acc["short"][1] += max(1, len(r))
                acc["exact"][0] += r == h
                acc["exact"][1] += 1
    return {"wer_q": acc["q"][0] / max(1, acc["q"][1]), "wer_o": acc["o"][0] / max(1, acc["o"][1]),
            "wer_short": acc["short"][0] / max(1, acc["short"][1]), "short_words": acc["short"][1],
            "exact_o": acc["exact"][0] / max(1, acc["exact"][1])}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("results", nargs="+")
    p.add_argument("--manifest", default=str(ROOT / "data" / "audio" / "kokoro" / "manifest.jsonl"))
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    manifest = {}
    for line in Path(a.manifest).read_text(encoding="utf-8").splitlines():
        m = json.loads(line)
        manifest[m["qkey"]] = m
    rows = []
    for f in a.results:
        r = json.loads(Path(f).read_text(encoding="utf-8"))
        rows.append({"file": Path(f).name, "backend": r["backend"], "pad_s": r.get("pad_s"), "n": r["n"],
                     "time_p50": r["time_p50"], "time_max": r["time_max"], "gpu_mem_mb": r.get("gpu_mem_mb"),
                     **score(r, manifest)})
    print(f"{'backend':<46} {'pad':>4} {'n':>4} {'WER q':>6} {'WER opt':>7} {'WER short':>9} {'exact opt':>9} "
          f"{'p50 s':>6} {'max s':>6} {'GPU MB':>7}")
    for r in sorted(rows, key=lambda r: r["wer_o"]):
        print(f"{r['backend']:<46} {r['pad_s'] or 0:>4} {r['n']:>4} {r['wer_q']:6.3f} {r['wer_o']:7.3f} "
              f"{r['wer_short']:9.3f} {r['exact_o']:9.3f} {r['time_p50']:6.2f} {r['time_max']:6.2f} "
              f"{r['gpu_mem_mb'] or '-':>7}")
    out = ROOT / "artifacts" / "asr" / "bench_summary.json"
    out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"written {out.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
