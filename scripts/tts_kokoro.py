"""Synthesise speech with Kokoro-82M (open neural TTS, 24 kHz mono) on the GPU host. Self-contained.

Used to build an ASR / voice-mode test set that sounds closer to the quiz server's recordings (also 24 kHz mono,
neural TTS) than Windows SAPI. Runs on CPU by default (the GPU is busy with the LLMs).

    python tts_kokoro.py jobs.jsonl out_dir      # jobs: {"path": "<qkey>/question.wav", "text": "...", "voice": "af_heart"}
"""

from __future__ import annotations

import json
import sys
import time
import wave
from pathlib import Path

import numpy as np
from kokoro import KPipeline


def main() -> None:
    jobs = [json.loads(line) for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines() if line.strip()]
    out = Path(sys.argv[2])
    device = sys.argv[3] if len(sys.argv) > 3 else "cpu"
    pipes: dict[str, KPipeline] = {}
    t = time.monotonic()
    for i, job in enumerate(jobs):
        dest = out / job["path"]
        if dest.exists():
            continue
        voice = job.get("voice", "af_heart")
        lang = voice[0]  # a = American, b = British English
        if lang not in pipes:
            pipes[lang] = KPipeline(lang_code=lang, device=device)
        chunks = [np.asarray(audio) for _, _, audio in pipes[lang](job["text"], voice=voice)]
        pcm = np.clip(np.concatenate(chunks) if chunks else np.zeros(2400), -1, 1)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(dest), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(24000)
            w.writeframes((pcm * 32767).astype("<i2").tobytes())
        if i % 50 == 0:
            print(f"{i}/{len(jobs)} {time.monotonic() - t:.0f}s", flush=True)
    print(f"done {len(jobs)} clips in {time.monotonic() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
