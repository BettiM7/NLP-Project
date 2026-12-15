"""Whisper ASR as a tiny HTTP service on the GPU host (faster-whisper / CTranslate2).

Runs next to Ollama on the rented GPU; the quiz client (scripts/play.py, mtq.asr.RemoteWhisper) sends the
5 WAVs of a voice question in one request over an SSH tunnel. Self-contained: copy this one file to the host.

    python asr_server.py --model large-v3-turbo --port 11500          # on the GPU host
    python scripts/vast.py tunnel --local-port 11500 --remote-port 11500  # on the dev machine

POST /transcribe  {"clips": ["<base64 wav>", ...], "beam_size": 1, "language": "en", "option_context": false}
              ->  {"texts": [...], "audio_s": [...], "asr_s": [...], "total_s": float, "model": ..., "device": ...}
GET  /health  ->  {"model", "device", "compute_type", "load_s"}

VRAM is shared with Ollama (the 3-model ensemble fills ~23 GB of 24), so Whisper SWAPS (voice mode has 60 s):
- start: Ollama models are unloaded, Whisper is loaded on the GPU, warmed up, then PARKED in host RAM
  (CTranslate2 unload_model(to_cpu=True)); the play loop's warm-up reloads the LLMs afterwards.
- per request: Whisper moves to the GPU (~0.3 s from RAM), transcribes, and is parked again. It usually fits
  in the VRAM the LLMs leave free (~1.4 GB). Only on CUDA out-of-memory is the request's "evict" model
  unloaded from Ollama, and then reloaded in the background (5-9 s) with the solvers' num_ctx (else Ollama
  would load it twice). Every step is timed in the response.
If CUDA does not work at all, it falls back to CPU int8 (no swapping).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from faster_whisper import WhisperModel

LOCK = threading.Lock()  # one transcription at a time on the model
STATE: dict = {}


def _ollama(url: str, path: str, body: dict | None = None, timeout: float = 120) -> dict:
    req = urllib.request.Request(url + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")


def ollama_loaded(url: str) -> list[str]:
    return [m["name"] for m in _ollama(url, "/api/ps").get("models", [])]


def ollama_unload(url: str, model: str, wait_s: float = 15) -> None:
    """Unload one model and wait until Ollama no longer lists it (its runner has freed the VRAM)."""
    _ollama(url, "/api/generate", {"model": model, "keep_alive": 0})
    end = time.monotonic() + wait_s
    while model in ollama_loaded(url) and time.monotonic() < end:
        time.sleep(0.1)


def ollama_load(url: str, model: str, num_ctx: int) -> None:
    """Load a model (no prompt = load only) with the solvers' num_ctx and keep_alive."""
    try:
        _ollama(url, "/api/generate", {"model": model, "keep_alive": "2h", "options": {"num_ctx": num_ctx}}, timeout=300)
    except Exception as e:
        print(f"reload of {model} failed: {e}", flush=True)


def load(model: str, device: str, compute_type: str, root: str, ollama: str | None = None,
         resident: bool = False, cpu_threads: int = 0) -> None:
    """resident: keep Whisper on the GPU (no swapping); enough VRAM must be left next to the LLMs."""
    t = time.monotonic()
    if ollama and device in ("auto", "cuda") and not resident:  # free the GPU for the first (real) load
        for m in ollama_loaded(ollama):
            ollama_unload(ollama, m)
    tries = [(device, compute_type)] if device != "auto" else [("cuda", compute_type), ("cpu", "int8")]
    last = None
    for dev, ct in tries:
        try:
            STATE["model"] = WhisperModel(model, device=dev, compute_type=ct, download_root=root, cpu_threads=cpu_threads)
            # one real decode: CUDA kernels / memory are allocated now, not on the first question
            silence = io.BytesIO(_wav_silence(1.0))
            list(STATE["model"].transcribe(silence, language="en", beam_size=1)[0])
            STATE.update(name=model, device=dev, compute_type=ct, load_s=round(time.monotonic() - t, 2), parked=False)
            if dev == "cuda" and ollama and not resident:  # park in host RAM; the GPU goes back to Ollama
                STATE["model"].model.unload_model(to_cpu=True)
                STATE["parked"] = True
            return
        except Exception as e:  # e.g. CUDA out of memory -> try the next option
            last = e
            print(f"could not load on {dev}/{ct}: {type(e).__name__}: {e}", flush=True)
    raise SystemExit(f"no device worked: {last}")


def _wav_silence(seconds: float, rate: int = 16000) -> bytes:
    import struct
    n = int(seconds * rate)
    header = b"RIFF" + struct.pack("<I", 36 + 2 * n) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, rate, 2 * rate, 2, 16)
    return header + b"data" + struct.pack("<I", 2 * n) + b"\x00\x00" * n


def transcribe(clips: list[bytes], beam_size: int, language: str, evict: str | None = None,
               ollama: str = "http://127.0.0.1:11434", num_ctx: int = 8192, option_context: bool = False) -> dict:
    texts, audio_s, asr_s, steps = [], [], [], {}
    start = time.monotonic()
    with LOCK:
        swap = STATE.get("parked", False)
        evicted = None
        if swap:
            # Whisper (~1 GB) often fits next to the LLMs: try without evicting (no 5-9 s reload);
            # on CUDA out-of-memory evict the given Ollama model and retry.
            t = time.monotonic()
            try:
                STATE["model"].model.load_model()
            except RuntimeError as e:
                if not (evict and "out of memory" in str(e) and evict in ollama_loaded(ollama)):
                    raise
                te = time.monotonic()
                ollama_unload(ollama, evict)
                evicted = evict
                steps["evict_s"] = round(time.monotonic() - te, 3)
                STATE["model"].model.load_model()
            steps["gpu_load_s"] = round(time.monotonic() - t, 3)
        try:
            try:
                _decode(clips, beam_size, language, texts, audio_s, asr_s, option_context)
            except RuntimeError as e:  # OOM while decoding: free one LLM and decode again
                if evicted or not (evict and "out of memory" in str(e) and evict in ollama_loaded(ollama)):
                    raise
                te = time.monotonic()
                ollama_unload(ollama, evict)
                evicted = evict
                steps["evict_s"] = round(time.monotonic() - te, 3)
                texts.clear(); audio_s.clear(); asr_s.clear()
                _decode(clips, beam_size, language, texts, audio_s, asr_s, option_context)
        finally:
            if swap:
                t = time.monotonic()
                STATE["model"].model.unload_model(to_cpu=True)
                steps["gpu_unload_s"] = round(time.monotonic() - t, 3)
                if evicted:  # back in the background: the solver call waits in Ollama's queue if needed
                    threading.Thread(target=ollama_load, args=(ollama, evicted, num_ctx), daemon=True).start()
                    steps["reloading"] = evicted
    return {"texts": texts, "audio_s": audio_s, "asr_s": asr_s, "total_s": round(time.monotonic() - start, 3),
            "steps": steps, "model": STATE["name"], "device": STATE["device"], "compute_type": STATE["compute_type"]}


def _decode(clips: list[bytes], beam_size: int, language: str, texts: list, audio_s: list, asr_s: list,
            option_context: bool = False) -> None:
    """Whisper on each clip (question, then options), in order.

    option_context: the question transcript is given as Whisper's initial_prompt for the option clips. Short
    option clips ("Mycology.", "0, 1, 2 or 3") have no context of their own and are often misheard; the
    question's words make the right spelling and number format more likely."""
    for i, wav in enumerate(clips):
        t = time.monotonic()
        prompt = texts[0] if option_context and i > 0 and texts and texts[0] else None
        segments, info = STATE["model"].transcribe(io.BytesIO(wav), language=language, beam_size=beam_size,
                                                   condition_on_previous_text=False, without_timestamps=True,
                                                   vad_filter=False, initial_prompt=prompt)
        texts.append(" ".join(s.text.strip() for s in segments).strip())
        audio_s.append(round(info.duration, 2))
        asr_s.append(round(time.monotonic() - t, 3))


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send(200, {k: STATE[k] for k in ("name", "device", "compute_type", "load_s", "parked")})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self) -> None:
        if self.path != "/transcribe":
            return self._send(404, {"error": "not found"})
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            clips = [base64.b64decode(c) for c in req["clips"]]
            self._send(200, transcribe(clips, int(req.get("beam_size", 1)), req.get("language", "en"),
                                       evict=req.get("evict"), ollama=req.get("ollama", "http://127.0.0.1:11434"),
                                       num_ctx=int(req.get("num_ctx", 8192)),
                                       option_context=bool(req.get("option_context", False))))
        except Exception as e:
            import traceback
            print(time.strftime('%H:%M:%S'), "/transcribe failed:", traceback.format_exc(), flush=True)
            try:
                self._send(500, {"error": f"{type(e).__name__}: {e}"})
            except OSError:  # client gone (e.g. SSH tunnel dropped)
                pass

    def log_message(self, fmt: str, *args) -> None:  # quiet
        pass


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="large-v3-turbo")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--compute-type", default="int8_float16")
    p.add_argument("--download-root", default="/root/whisper")
    p.add_argument("--port", type=int, default=11500)
    p.add_argument("--ollama", default="http://127.0.0.1:11434", help="Ollama on this host ('' = no swapping)")
    p.add_argument("--resident", action="store_true",
                   help="keep Whisper on the GPU (no swap; needs ~1.5 GB free next to the LLMs, e.g. a 2-model ensemble)")
    p.add_argument("--cpu-threads", type=int, default=0, help="threads for --device cpu (0 = faster-whisper default 4)")
    a = p.parse_args()
    load(a.model, a.device, a.compute_type if a.device != "cpu" else "int8", a.download_root, a.ollama or None,
         resident=a.resident, cpu_threads=a.cpu_threads)
    print(f"ready: {STATE['name']} on {STATE['device']}/{STATE['compute_type']} parked={STATE['parked']} "
          f"(load {STATE['load_s']}s), "
          f"port {a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
