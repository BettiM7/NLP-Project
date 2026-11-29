"""Offline voice-mode check: synthetic speech -> Whisper server (GPU swap) -> the text system -> known answer.

No quiz server involved. Stored questions with a known answer are spoken with the Windows built-in voice
(System.Speech / SAPI, Windows only; WAV mono 24 kHz 16-bit like the server's recordings), then go through
the same path as live voice play: one /transcribe request (evicting one Ollama model while Whisper is on
the GPU), the transcripts replace the texts, the System answers within a 60 s budget.

Reports word error rate (question, options), ASR/swap timings, total latency and accuracy, and logs every
question with RunLogger (source "offline_voice", trace field `asr`). The synthetic voice is cleaner than
the server's, so WER here is a lower bound; real recordings come from a live --mode voice run.

    python scripts/agent/voice_offline.py --n 12 --escalate                      # SAPI voice
    python scripts/agent/voice_offline.py --audio-dir data/audio/kokoro --escalate --ensemble qwen3.5:9b:v2,gemma4:12b:v3
    python scripts/agent/voice_offline.py --audio-dir data/audio/kokoro --no-asr --escalate   # original text
"""

from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from mtq import questions  # noqa: E402
from mtq.asr import RemoteWhisper, clean, snap_true_false  # noqa: E402
from mtq.asr_fix import llm_fix, tidy  # noqa: E402
from mtq.labels import build_labels  # noqa: E402
from mtq.config import DATA_DIR  # noqa: E402
from mtq.system import System  # noqa: E402
from mtq.tracing import RunLogger, norm_text  # noqa: E402

TTS_DIR = DATA_DIR / "audio" / "tts"  # git-ignored with data/audio

PS_TTS = r"""
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(24000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
foreach ($line in [IO.File]::ReadAllLines($args[0], [Text.Encoding]::UTF8)) {
  $path, $text = $line -split "`t", 2
  $s.SetOutputToWaveFile($path, $fmt); $s.Speak($text); $s.SetOutputToNull()
}
"""


def synthesize(items: list[tuple[Path, str]]) -> None:
    """Speak each text into its WAV with SAPI (one PowerShell process for all)."""
    todo = [(p, t) for p, t in items if not p.exists()]
    if not todo:
        return
    jobs = TTS_DIR / "jobs.tsv"
    script = TTS_DIR / "tts.ps1"
    TTS_DIR.mkdir(parents=True, exist_ok=True)
    for p, _ in todo:
        p.parent.mkdir(parents=True, exist_ok=True)
    jobs.write_text("\n".join(f"{p}\t{' '.join(t.split())}" for p, t in todo), encoding="utf-8")
    script.write_text(PS_TTS, encoding="utf-8")
    subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script), str(jobs)], check=True)


def wer(ref: str, hyp: str) -> tuple[int, int]:
    """(word edits, reference words) on normalised words."""
    r, h = re.findall(r"[a-z0-9]+", ref.lower()), re.findall(r"[a-z0-9]+", hyp.lower())
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)], max(1, len(r))


def pick_sapi(n: int, seed: int) -> list[dict]:
    store = questions.load()
    known = [q for q in store.values() if q["answer"]["text"] and q.get("text") and q["mode"] == "text"]
    rng = random.Random(seed)
    by_cat: dict[str, list] = {}
    for q in sorted(known, key=lambda q: q["qkey"]):
        by_cat.setdefault(q["category"], []).append(q)
    picked = []
    while len(picked) < n and any(by_cat.values()):
        for c in sorted(by_cat):
            if by_cat[c] and len(picked) < n:
                picked.append(by_cat[c].pop(rng.randrange(len(by_cat[c]))))
    items = []
    for q in picked:
        folder = TTS_DIR / q["qkey"]
        items += [(folder / "question.wav", q["text"])] + [(folder / f"option_{k}.wav", o) for k, o in enumerate(q["options"])]
    synthesize(items)
    return [{**q, "folder": TTS_DIR / q["qkey"], "gold": q["answer"]["text"]} for q in picked]


def pick_dir(audio_dir: Path, n: int | None) -> list[dict]:
    """A prepared set (e.g. data/audio/kokoro from kokoro_set.py): manifest.jsonl + <qkey>/*.wav."""
    rows = [json.loads(line) for line in (audio_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if line]
    return [{**m, "folder": audio_dir / m["qkey"], "gold": m["answer"]}
            for m in rows if (audio_dir / m["qkey"] / "option_3.wav").exists()][:n]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=None, help="questions (SAPI: spread over categories; default 12)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--audio-dir", help="prepared voice set with manifest.jsonl (e.g. data/audio/kokoro); default: SAPI")
    p.add_argument("--model", default="qwen3.5:9b")
    p.add_argument("--letter-mode", default="ensemble")
    p.add_argument("--ensemble", help='members, e.g. "qwen3.5:9b:v2,gemma4:12b:v3" (default: the 3-model ensemble)')
    p.add_argument("--escalate", action="store_true")
    p.add_argument("--no-rag", action="store_true")
    p.add_argument("--no-asr", action="store_true", help="answer the ORIGINAL text (upper bound: perfect ASR)")
    p.add_argument("--asr-fix", nargs="?", const="qwen3.5:9b", default=None, help="LLM rewrite of transcripts")
    p.add_argument("--asr-url", default="http://localhost:11500")
    p.add_argument("--asr-beam", type=int, default=5)
    p.add_argument("--asr-evict", default="gemma4:12b")
    p.add_argument("--asr-option-context", action="store_true", help="question transcript as context for option clips")
    p.add_argument("--deadline", type=float, default=60.0)
    p.add_argument("--margin", type=float, default=3.0)
    p.add_argument("--tag", default="", help="suffix of the results file")
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    picked = pick_dir(Path(a.audio_dir), a.n) if a.audio_dir else pick_sapi(a.n or 12, a.seed)
    labels = build_labels()
    asr = None if a.no_asr else RemoteWhisper(a.asr_url, beam_size=a.asr_beam,
                                              evict=None if a.asr_evict == "none" else a.asr_evict,
                                              option_context=a.asr_option_context)
    solver = System(a.model, letter_mode=a.letter_mode, ensemble=a.ensemble, use_rag=not a.no_rag, escalate=a.escalate)
    print(f"{len(picked)} questions; ASR: {asr.config() if asr else 'none (original text)'}")
    print(f"warm-up LLMs {solver.warm_up():.1f}s")
    logger = RunLogger("offline_voice", {**solver.config(), "mode": "voice", "asr": asr.config() if asr else None,
                                         "asr_fix": a.asr_fix, "tts": a.audio_dir or "Windows SAPI",
                                         "deadline_s": a.deadline, "margin_s": a.margin})
    totals = {"q_err": 0, "q_words": 0, "o_err": 0, "o_words": 0, "correct": 0, "judged": 0, "score": 0.0, "late": 0}
    per_cat: dict[str, list] = {}
    times = []
    for i, q in enumerate(picked):
        folder = q["folder"]
        served = {"id": i, "category": q["category"], "mode": "voice", "text": None,
                  "options": [{"id": k, "text": None} for k in range(4)]}
        trace = logger.new_trace({**served, "qkey": q["qkey"]}, source="offline_voice")
        start = time.monotonic()
        out: dict = {}
        if asr:
            clips = [(folder / "question.wav").read_bytes()] + [(folder / f"option_{k}.wav").read_bytes() for k in range(4)]
            with trace.span("asr") as sp:
                out = asr.transcribe(clips, timeout=a.deadline - a.margin)
                sp.update(asr_s=out["total_s"])
            texts = [clean(x) for x in out["texts"]]
            texts = texts[:1] + snap_true_false(texts[1:])
        else:
            texts = [q["text"]] + list(q["options"])
        text_q = {**served, "text": texts[0], "options": [{"id": k, "text": t} for k, t in enumerate(texts[1:])]}
        if asr and a.asr_fix:
            with trace.span("asr_fix") as sp:
                fixed, info = llm_fix(text_q, model=a.asr_fix, timeout=15)
                text_q = tidy(fixed) if "error" not in info else text_q
                sp.update(fix_s=info.get("fix_s"))
            trace.rec["asr_fix"] = info
        trace.rec.update(text=text_q["text"], options=text_q["options"],
                         asr={"raw_texts": out.get("texts"), "swap": out.get("steps"), "per_clip_asr_s": out.get("asr_s"),
                              "audio_s": out.get("audio_s"), "asr_server_s": out.get("total_s")} if asr else None)
        expert, why = solver.choose(text_q)
        trace.rec["route"] = {"expert": expert, "reason": why}
        budget = a.deadline - a.margin - (time.monotonic() - start)
        with trace.span("solve", solver=expert, budget_s=round(budget, 2)):
            answer = solver.experts[expert].solve(text_q, budget_s=budget)
        trace.add_answer(answer)
        trace.decide(answer, solver=expert)
        total = time.monotonic() - start
        times.append(total)
        # judge against the ORIGINAL option text (same order as the spoken options)
        chosen = q["options"][answer.option_id] if answer.option_id is not None else None
        ok = chosen is not None and norm_text(chosen) == norm_text(q["gold"])
        late = total > a.deadline
        lab = labels.get(q["qkey"])
        if late or chosen is None:
            pts = 0.0
        elif ok:
            pts = float(lab.points) if lab and lab.points else 3.0  # unknown difficulty: the mean reward
        else:
            pts = -1.0
        trace.rec["voice_eval"] = {"original_text": q["text"], "original_options": q["options"], "chosen_original": chosen,
                                   "gold": q["gold"], "correct": ok, "points_est": pts, "total_s": round(total, 3)}
        logger.write(trace)
        e, n = wer(q["text"], texts[0])
        totals["q_err"] += e
        totals["q_words"] += n
        for o, h in zip(q["options"], texts[1:]):
            e2, n2 = wer(o, h)
            totals["o_err"] += e2
            totals["o_words"] += n2
        totals["correct"] += ok
        totals["judged"] += 1
        totals["score"] += pts
        totals["late"] += late
        per_cat.setdefault(q["category"], []).append((ok, pts))
        print(f"{i + 1:3d} [{q['category'][:12]:<12}] {'OK ' if ok else 'BAD'} wer_q={e / n:.2f} "
              f"asr={out.get('total_s', 0):.2f}s solve={answer.latency_s:.2f}s total={total:.2f}s {expert}")
    times.sort()
    summary = {"n": totals["judged"], "correct": totals["correct"],
               "accuracy": round(totals["correct"] / max(1, totals["judged"]), 3),
               "score_est": totals["score"], "late": totals["late"],
               "wer_q": round(totals["q_err"] / max(1, totals["q_words"]), 3),
               "wer_o": round(totals["o_err"] / max(1, totals["o_words"]), 3),
               "time_p50": round(times[len(times) // 2], 2), "time_p95": round(times[int(len(times) * 0.95) - 1], 2),
               "time_max": round(times[-1], 2),
               "per_category": {c: {"correct": sum(o for o, _ in v), "n": len(v), "score_est": sum(x for _, x in v)}
                                for c, v in sorted(per_cat.items())},
               "config": dict(vars(a)), "run": logger.dir.name}
    print(json.dumps({k: v for k, v in summary.items() if k != "config"}, indent=1))
    dest = ROOT / "artifacts" / "voice" / f"{logger.dir.name}{('_' + a.tag) if a.tag else ''}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"written {dest.relative_to(ROOT).as_posix()}")
    print(f"logs: {logger.dir}")


if __name__ == "__main__":
    main()
