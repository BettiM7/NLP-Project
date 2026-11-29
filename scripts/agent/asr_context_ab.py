"""A/B of two Whisper decoding variants on the same saved recordings: beam size and option-clip context
(the question transcript as initial_prompt for the 4 option clips, asr_server.py `option_context`).

Two sets, no quiz server involved:
- live: recordings of a live voice run (data/audio/<served id>/, ids from the run's events.jsonl). No reference
  text exists, so the two transcripts are printed side by side.
- tts: the synthetic-speech questions of voice_offline.py (data/audio/tts/<qkey>/) with their stored text as
  reference -> option WER, and how often an option transcript copies words of the question prompt.

    python scripts/agent/asr_context_ab.py --run 20261129-155915_live_7e61a6                    # beam1 vs beam1+ctx
    python scripts/agent/asr_context_ab.py --run 20261129-155915_live_7e61a6 --a beam1 --b beam5
Needs the ASR server through the tunnel (scripts/vast.py asr + tunnel). Writes artifacts/asr/<date>_ab_<A>_vs_<B>.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mtq import questions  # noqa: E402
from mtq.asr import RemoteWhisper, clean  # noqa: E402
from mtq.config import DATA_DIR  # noqa: E402
from voice_offline import TTS_DIR, wer  # noqa: E402


def live_items(run_id: str) -> list[dict]:
    items = []
    for line in (DATA_DIR / "runs" / run_id / "events.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if not r.get("asr"):
            continue
        folder = DATA_DIR / "audio" / str(r["question_id"])
        ids = [o["id"] for o in r["options"]]
        if not (folder / "question.wav").exists():
            continue
        clips = [(folder / "question.wav").read_bytes()] + [(folder / f"option_{k}.wav").read_bytes() for k in ids]
        items.append({"set": "live", "id": r["question_id"], "category": r["category"],
                      "outcome": (r.get("result") or {}).get("outcome"), "clips": clips})
    return items


def tts_items() -> list[dict]:
    store = questions.load()
    items = []
    for folder in sorted(p for p in TTS_DIR.iterdir() if p.is_dir()) if TTS_DIR.exists() else []:
        q = store.get(folder.name)
        if not q or not (folder / "option_3.wav").exists():
            continue
        clips = [(folder / "question.wav").read_bytes()] + [(folder / f"option_{k}.wav").read_bytes() for k in range(4)]
        items.append({"set": "tts", "id": folder.name, "category": q["category"], "ref_q": q["text"],
                      "ref_o": q["options"], "clips": clips})
    return items


def variant(spec: str, url: str) -> RemoteWhisper:
    """'beam5' / 'beam1+ctx' -> a client with that beam size and option context."""
    beam = int(spec.split("+")[0].removeprefix("beam"))
    return RemoteWhisper(url, beam_size=beam, evict="gemma4:12b", option_context="+ctx" in spec)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="live voice run id (its recordings in data/audio/)")
    p.add_argument("--asr-url", default="http://localhost:11500")
    p.add_argument("--a", default="beam1", help="variant A: beam<N>[+ctx]")
    p.add_argument("--b", default="beam1+ctx", help="variant B: beam<N>[+ctx]")
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    modes = {a.a: variant(a.a, a.asr_url), a.b: variant(a.b, a.asr_url)}
    items = live_items(a.run) + tts_items()
    rows = []
    tot = {m: {"err": 0, "words": 0, "q_err": 0, "q_words": 0, "leak": 0, "opts": 0, "asr_s": []} for m in modes}
    for it in items:
        out = {}
        for mode, asr in modes.items():
            r = asr.transcribe(it["clips"], timeout=60)
            out[mode] = [clean(t) for t in r["texts"]]
            tot[mode]["asr_s"].append(r["total_s"])
            qwords = set(out[mode][0].lower().split())
            for o in out[mode][1:]:  # prompt leak: an option transcript that repeats >= 5 question words
                tot[mode]["opts"] += 1
                tot[mode]["leak"] += len([w for w in o.lower().split() if w in qwords]) >= 5 and len(o.split()) > 8
            if it["set"] == "tts":
                e, n = wer(it["ref_q"], out[mode][0])
                tot[mode]["q_err"] += e
                tot[mode]["q_words"] += n
                for ref, hyp in zip(it["ref_o"], out[mode][1:]):
                    e, n = wer(ref, hyp)
                    tot[mode]["err"] += e
                    tot[mode]["words"] += n
        A, B = out[a.a], out[a.b]
        print(f"\n[{it['set']} {it['category'][:12]} {it['id']}] {A[0][:100]}")
        if A[0] != B[0]:
            print(f"  * question B: {B[0][:100]}")
        for k in range(4):
            mark = " " if A[k + 1] == B[k + 1] else "*"
            ref = f"   ref: {it['ref_o'][k][:45]}" if it["set"] == "tts" else ""
            print(f"  {mark} {A[k + 1][:45]:<45} | {B[k + 1][:45]:<45}{ref}")
        rows.append({k: v for k, v in it.items() if k != "clips"} | {m: out[m] for m in modes})

    summary = {}
    for mode, t in tot.items():
        summary[mode] = {"tts_question_wer": round(t["q_err"] / max(1, t["q_words"]), 3),
                         "tts_option_wer": round(t["err"] / max(1, t["words"]), 3), "tts_option_words": t["words"],
                         "prompt_leaks": t["leak"], "option_clips": t["opts"],
                         "asr_s_mean": round(sum(t["asr_s"]) / max(1, len(t["asr_s"])), 3),
                         "asr_s_max": max(t["asr_s"], default=None)}
        s = summary[mode]
        print(f"{mode:<10} TTS WER question {s['tts_question_wer']:.3f}, options {s['tts_option_wer']:.3f} "
              f"({t['words']} words)  mean asr {s['asr_s_mean']:.2f}s, max {s['asr_s_max']}s")
    dest = ROOT / "artifacts" / "asr" / f"{time.strftime('%Y-%m-%d')}_ab_{a.a}_vs_{a.b}.json".replace("+", "-")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps({"run": a.run, "model": "large-v3-turbo int8_float16", "variants": [a.a, a.b],
                                "summary": summary, "items": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"written {dest.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
