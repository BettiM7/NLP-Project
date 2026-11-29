"""Does post-processing the Whisper transcripts improve the final answers? (offline, no quiz server)

Stored questions with a known answer are spoken with Windows SAPI (voice_offline.synthesize), transcribed ONCE
by the Whisper server (beam 5, cached next to the audio), and the same System then answers each variant:
  original  the stored written text (upper bound: perfect ASR)
  raw       the transcript as used live today (mtq.asr.clean)
  tidy      raw + trailing ?/!/. stripped from options             (mtq.asr_fix.tidy)
  hint      raw + a note that the text was transcribed from speech (mtq.asr_fix.with_hint)
  fix       raw rewritten by one LLM call (mtq.asr_fix.llm_fix), then tidy
Answers are judged against the stored answer text (options keep their order). Every solve is traced with
RunLogger (source "offline_asr_postproc", trace field `variant`). SAPI is harder to recognise than the server's
voice, so differences here are larger than they would be live.

    python scripts/agent/asr_postproc_eval.py --n 60 --escalate
Writes artifacts/asr/<date>_postproc_eval.json.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mtq import questions  # noqa: E402
from mtq.asr import RemoteWhisper, clean  # noqa: E402
from mtq.asr_fix import llm_fix, tidy, with_hint  # noqa: E402
from mtq.system import System  # noqa: E402
from mtq.tracing import RunLogger, norm_text  # noqa: E402
from voice_offline import TTS_DIR, synthesize, wer  # noqa: E402

VARIANTS = ["original", "raw", "tidy", "hint", "fix"]


def pick(n: int, seed: int) -> list[dict]:
    """n known-answer text questions, round-robin over categories."""
    store = questions.load()
    by_cat: dict[str, list] = defaultdict(list)
    for q in sorted(store.values(), key=lambda q: q["qkey"]):
        if q["answer"]["text"] and q.get("text") and q["mode"] == "text":
            by_cat[q["category"]].append(q)
    rng, picked = random.Random(seed), []
    while len(picked) < n and any(by_cat.values()):
        for c in sorted(by_cat):
            if by_cat[c] and len(picked) < n:
                picked.append(by_cat[c].pop(rng.randrange(len(by_cat[c]))))
    return picked


def transcripts(q: dict, asr: RemoteWhisper) -> list[str]:
    folder = TTS_DIR / q["qkey"]
    cache = folder / f"transcript_beam{asr.beam_size}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    clips = [(folder / "question.wav").read_bytes()] + [(folder / f"option_{k}.wav").read_bytes() for k in range(4)]
    texts = asr.transcribe(clips, timeout=60)["texts"]
    cache.write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
    return texts


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=60)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--model", default="qwen3.5:9b")
    p.add_argument("--fix-model", default="qwen3.5:9b")
    p.add_argument("--escalate", action="store_true")
    p.add_argument("--budget", type=float, default=30.0, help="solver budget per question and variant (s)")
    p.add_argument("--asr-url", default="http://localhost:11500")
    p.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    picked = pick(a.n, a.seed)
    items = []
    for q in picked:
        folder = TTS_DIR / q["qkey"]
        items += [(folder / "question.wav", q["text"])] + [(folder / f"option_{k}.wav", o) for k, o in enumerate(q["options"])]
    synthesize(items)
    asr = RemoteWhisper(a.asr_url, beam_size=5, evict="gemma4:12b")
    t = time.monotonic()
    texts = {q["qkey"]: [clean(x) for x in transcripts(q, asr)] for q in picked}
    print(f"{len(picked)} questions spoken + transcribed ({time.monotonic() - t:.0f}s)")

    solver = System(a.model, letter_mode="ensemble", escalate=a.escalate)
    print(f"warm-up {solver.warm_up():.1f}s")
    logger = RunLogger("offline_asr_postproc", {**solver.config(), "mode": "voice", "asr": "large-v3-turbo beam 5",
                                                "tts": "Windows SAPI", "variants": a.variants, "budget_s": a.budget,
                                                "fix_model": a.fix_model})
    res: dict[str, list] = defaultdict(list)
    rows = []
    for i, q in enumerate(picked):
        tr = texts[q["qkey"]]
        base = {"id": i, "category": q["category"], "mode": "voice", "qkey": q["qkey"]}
        raw = {**base, "text": tr[0], "options": [{"id": k, "text": x} for k, x in enumerate(tr[1:])]}
        orig = {**base, "text": q["text"], "options": [{"id": k, "text": x} for k, x in enumerate(q["options"])]}
        row = {"qkey": q["qkey"], "category": q["category"], "gold": q["answer"]["text"], "wer_q": wer(q["text"], tr[0])}
        line = []
        for v in a.variants:
            extra: dict = {}
            if v == "original":
                vq = orig
            elif v == "raw":
                vq = raw
            elif v == "tidy":
                vq = tidy(raw)
            elif v == "hint":
                vq = with_hint(raw)
            else:
                vq, extra = llm_fix(raw, model=a.fix_model)
                vq = tidy(vq)
            trace = logger.new_trace(vq, source="offline_asr_postproc")
            trace.rec.update(variant=v, asr_fix=extra or None)
            expert, why = solver.choose(vq)
            trace.rec["route"] = {"expert": expert, "reason": why}
            start = time.monotonic()
            with trace.span("solve", solver=expert, budget_s=a.budget):
                ans = solver.experts[expert].solve(vq, budget_s=a.budget)
            trace.add_answer(ans)
            trace.decide(ans, solver=expert)
            chosen = q["options"][ans.option_id] if ans.option_id is not None else None
            ok = chosen is not None and norm_text(chosen) == norm_text(q["answer"]["text"])
            trace.rec["voice_eval"] = {"gold": q["answer"]["text"], "chosen_original": chosen, "correct": ok}
            logger.write(trace)
            total = time.monotonic() - start + extra.get("fix_s", 0)
            res[v].append({"category": q["category"], "ok": ok, "conf": ans.confidence, "s": total, "expert": expert})
            row[v] = {"ok": ok, "option": ans.option_id, "conf": ans.confidence, "expert": expert,
                      "s": round(total, 2), **({"fix": extra} if extra else {})}
            line.append(f"{v}={'OK' if ok else '--'}")
        rows.append(row)
        print(f"{i + 1:3d} [{q['category'][:12]:<12}] wer_q={row['wer_q'][0] / row['wer_q'][1]:.2f} " + " ".join(line))

    cats = sorted({r["category"] for r in rows})
    summary = {}
    print(f"\n{'variant':<9} {'acc':>9} " + " ".join(f"{c[:10]:>10}" for c in cats) + "   mean_s  max_s")
    for v in a.variants:
        rs = res[v]
        acc = sum(r["ok"] for r in rs)
        per = {c: f"{sum(r['ok'] for r in rs if r['category'] == c)}/{sum(r['category'] == c for r in rs)}" for c in cats}
        ts = [r["s"] for r in rs]
        summary[v] = {"correct": acc, "n": len(rs), "per_category": per, "mean_s": round(sum(ts) / len(ts), 2),
                      "max_s": round(max(ts), 2)}
        print(f"{v:<9} {acc:>4}/{len(rs):<4} " + " ".join(f"{per[c]:>10}" for c in cats) +
              f"   {summary[v]['mean_s']:6.2f} {summary[v]['max_s']:6.2f}")
    # paired view against raw: which questions each variant fixes / breaks
    for v in a.variants:
        if v != "raw" and "raw" in a.variants:
            gained = sum(r[v]["ok"] and not r["raw"]["ok"] for r in rows)
            lost = sum(r["raw"]["ok"] and not r[v]["ok"] for r in rows)
            summary[v]["vs_raw"] = {"gained": gained, "lost": lost}
            print(f"{v:<9} vs raw: +{gained} / -{lost}")
    werq = sum(r["wer_q"][0] for r in rows) / max(1, sum(r["wer_q"][1] for r in rows))
    print(f"question WER {werq:.3f}   logs: {logger.dir}")
    dest = ROOT / "artifacts" / "asr" / f"{time.strftime('%Y-%m-%d')}_postproc_eval.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps({"run": logger.dir.name, "args": vars(a), "question_wer": round(werq, 3),
                                "summary": summary, "rows": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"written {dest.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
