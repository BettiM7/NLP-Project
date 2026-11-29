"""ASR benchmark on the GPU host: transcribe the same voice questions with one backend, time every question.

Self-contained (copy to the host, run in the venv of the backend). Input: a folder with <qkey>/question.wav and
option_0..3.wav (e.g. data/audio/kokoro); output JSON {qkey: [5 texts]} plus timings, read back by
scripts/agent/asr_bench_report.py for WER.

    python asr_bench.py fw:large-v3-turbo:5   /root/bench/kokoro out.json      # faster-whisper, beam 5
    python asr_bench.py onnx:nemo-parakeet-tdt-0.6b-v2=istupakov/parakeet-tdt-0.6b-v2-onnx /root/bench/kokoro out.json
    python asr_bench.py qwen:Qwen/Qwen3-ASR-1.7B /root/bench/kokoro out.json --pad 0.5

--pad adds that many seconds of silence before and after each clip (short option clips are a weak spot).
Time per question = the 5 clips of one question, as in live play (model already loaded and warmed up).
"""

from __future__ import annotations

import argparse
import io
import json
import time
import wave
from pathlib import Path

import numpy as np


def read_wav(path: Path, pad_s: float) -> tuple[np.ndarray, int]:
    with wave.open(str(path)) as w:
        rate = w.getframerate()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768
    if pad_s:
        z = np.zeros(int(pad_s * rate), dtype=np.float32)
        pcm = np.concatenate([z, pcm, z])
    return pcm, rate


def to_16k(pcm: np.ndarray, rate: int) -> np.ndarray:
    if rate == 16000:
        return pcm
    n = int(len(pcm) * 16000 / rate)
    return np.interp(np.linspace(0, len(pcm) - 1, n), np.arange(len(pcm)), pcm).astype(np.float32)


def gpu_mem_mb() -> int | None:
    try:
        import subprocess
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout
        import os
        for line in out.splitlines():
            pid, mem = [x.strip() for x in line.split(",")]
            if int(pid) == os.getpid():
                return int(mem)
    except Exception:  # noqa: BLE001
        return None
    return None


def make_backend(spec: str):
    kind, rest = spec.split(":", 1)
    if kind == "fw":
        from faster_whisper import WhisperModel
        rest, _, device = rest.partition("@")  # fw:<model>:<beam>[@cpu]
        name, beam = (rest.rsplit(":", 1) + ["5"])[:2] if ":" in rest else (rest, "5")
        device = device or "cuda"
        model = WhisperModel(name, device=device, compute_type="int8_float16" if device == "cuda" else "int8",
                             download_root="/root/whisper", cpu_threads=0)

        def run(clips: list[np.ndarray]) -> list[str]:
            out = []
            for pcm in clips:
                segs, _ = model.transcribe(pcm, language="en", beam_size=int(beam), condition_on_previous_text=False,
                                           without_timestamps=True, vad_filter=False)
                out.append(" ".join(s.text.strip() for s in segs).strip())
            return out
        return run
    if kind == "onnx":
        import onnxruntime
        onnxruntime.preload_dlls()  # CUDA/cuDNN from the pip nvidia-* wheels; else ORT silently falls back to CPU
        import onnx_asr
        rest, _, quant = rest.partition("@")
        name, _, repo = rest.partition("=")  # onnx:<onnx-asr name>=<HF repo>[@int8]
        path = None
        if repo:  # onnxruntime >= 1.24 rejects external weights behind HF-cache symlinks: use a real folder
            from huggingface_hub import snapshot_download
            path = snapshot_download(repo, local_dir=f"/root/models/{repo.replace('/', '--')}")
        model = onnx_asr.load_model(name, path, quantization=quant or None,
                                    providers=["CUDAExecutionProvider", "CPUExecutionProvider"])

        def run(clips: list[np.ndarray]) -> list[str]:
            return list(model.recognize(clips, sample_rate=16000))
        return run
    if kind == "qwen":
        import torch
        from qwen_asr import Qwen3ASRModel
        model = Qwen3ASRModel.from_pretrained(rest, dtype=torch.bfloat16, device_map="cuda:0")

        def run(clips: list[np.ndarray]) -> list[str]:
            res = model.transcribe(audio=[(c, 16000) for c in clips], language="English")
            return [r.text for r in res]
        return run
    raise SystemExit(f"unknown backend {spec}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("backend")
    p.add_argument("folder")
    p.add_argument("out")
    p.add_argument("--pad", type=float, default=0.0)
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args()
    folders = sorted(d for d in Path(a.folder).iterdir() if (d / "option_3.wav").exists())[: a.limit]
    t = time.monotonic()
    run = make_backend(a.backend)
    load_s = time.monotonic() - t
    names = ["question.wav"] + [f"option_{k}.wav" for k in range(4)]
    warm = [to_16k(*read_wav(folders[0] / n, a.pad)) for n in names]
    run(warm)  # warm-up (kernels, allocator)
    texts, times = {}, []
    for d in folders:
        clips = [to_16k(*read_wav(d / n, a.pad)) for n in names]
        t = time.monotonic()
        texts[d.name] = run(clips)
        times.append(time.monotonic() - t)
    times.sort()
    res = {"backend": a.backend, "pad_s": a.pad, "load_s": round(load_s, 1), "gpu_mem_mb": gpu_mem_mb(),
           "n": len(folders), "time_p50": round(times[len(times) // 2], 3),
           "time_p95": round(times[int(len(times) * 0.95) - 1], 3), "time_max": round(times[-1], 3), "texts": texts}
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "texts"}))


if __name__ == "__main__":
    main()
