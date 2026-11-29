"""Voice mode, simplest pipeline: download the 5 WAVs, Whisper-transcribe them, answer the text as usual.

A voice question arrives with recordings instead of text: one for the question and one per option
(WAV mono 24 kHz 16-bit), and a 60 s deadline. Here:
  1. the 5 recordings are downloaded in parallel through QuizClient (and kept in data/audio/<id>/),
  2. sent in ONE request to the Whisper server on the GPU host (scripts/asr_server.py, via the SSH tunnel).
     VRAM is full with the LLMs, so the server evicts one Ollama model (`evict`), moves Whisper from host
     RAM to the GPU, transcribes, parks it again and reloads the evicted model (voice mode has 60 s),
  3. the transcripts replace the missing texts, and the unchanged text system answers.

Every step is timed; the transcripts and per-clip ASR timings are logged in the trace (`asr`).
"""

from __future__ import annotations

import base64
import re
import time
from difflib import SequenceMatcher
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from mtq.config import DATA_DIR


class RemoteWhisper:
    """Client of scripts/asr_server.py (faster-whisper on the GPU host)."""

    def __init__(self, url: str = "http://localhost:11500", beam_size: int = 5, evict: str | None = "gemma4:12b",
                 num_ctx: int = 8192, option_context: bool = False):
        """evict: Ollama model unloaded while Whisper uses the GPU (reloaded right after); None = no swap.
        num_ctx must equal the solvers' num_ctx, or Ollama loads the model a second time.
        option_context: give the question transcript to Whisper as context (initial_prompt) for the option clips."""
        self.url, self.beam_size, self.evict, self.num_ctx = url.rstrip("/"), beam_size, evict, num_ctx
        self.option_context = option_context
        self.session = requests.Session()

    def health(self, tries: int = 3) -> dict:
        for attempt in range(tries):  # tolerate an SSH tunnel reconnect (~2 s)
            try:
                r = self.session.get(f"{self.url}/health", timeout=5)
                r.raise_for_status()
                return r.json()
            except (requests.ConnectionError, requests.Timeout):
                if attempt == tries - 1:
                    raise
                time.sleep(2.5)
        raise AssertionError("unreachable")

    def transcribe(self, clips: list[bytes], timeout: float = 30.0) -> dict:
        body = {"clips": [base64.b64encode(c).decode() for c in clips], "beam_size": self.beam_size, "language": "en",
                "evict": self.evict, "num_ctx": self.num_ctx, "option_context": self.option_context}
        end = time.monotonic() + timeout
        for attempt in range(3):  # the SSH tunnel may drop and reconnect within ~2 s: retry while time is left
            try:
                r = self.session.post(f"{self.url}/transcribe", json=body, timeout=max(1.0, end - time.monotonic()))
                r.raise_for_status()
                out = r.json()
                out["attempts"] = attempt + 1
                return out
            except requests.ConnectionError:
                if attempt == 2 or end - time.monotonic() < 8.0:
                    raise
                time.sleep(2.5)

    def warm_up(self) -> float:
        """Server is warm after start; one tiny request also opens the tunnel connection."""
        t = time.monotonic()
        self.health()
        return time.monotonic() - t

    def config(self) -> dict:
        h = self.health()
        return {"backend": "faster-whisper (remote)", "url": self.url, "beam_size": self.beam_size,
                "evict": self.evict, "option_context": self.option_context, **h}


def clean(text: str) -> str:
    """Light normalisation of a transcript (Whisper adds quotes/spaces; keep the words as heard)."""
    return " ".join((text or "").split()).strip().strip('"').strip()


_TF = ("true", "false")


def _tf_words(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def snap_true_false(options: list[str]) -> list[str]:
    """True/False option sets ("True, False" ...): snap misheard words to the closer of True/False.

    Whisper hears a short "False, False" as "Vals vals" or "Fruz, Fruz". Applied only to True/False option sets:
    at least two options made of the words true/false only, or one such option when every option has at most
    two words. An option is rewritten only if it has one or two words and each is close to true or false
    (similarity >= 0.5: "Vals", "Fills", "Fruz"), so e.g. "Not given" stays as heard."""
    words = [_tf_words(o) for o in options]
    clean_tf = sum(1 for w in words if w and all(x in _TF for x in w))
    short = all(0 < len(w) <= 2 for w in words)
    if not (clean_tf >= 2 or (clean_tf >= 1 and short)):
        return options
    out, snapped = [], {}  # snapped: option index -> weakest word similarity
    for k, (o, w) in enumerate(zip(options, words)):
        if w and len(w) <= 2 and not all(x in _TF for x in w):
            best = [max(((SequenceMatcher(None, x, t).ratio(), t) for t in _TF)) for x in w]
            if all(r >= 0.5 for r, _ in best):
                o = ", ".join(t.capitalize() for _, t in best)
                snapped[k] = min(r for r, _ in best)
        out.append(o)
    # "Statement 1 | ... Statement 2 | ...": the 4 options are the 4 True/False pairs. If snapping produced a
    # duplicate, the least certain snapped duplicate must be the one missing pair.
    pairs = [tuple(_tf_words(o)) for o in out]
    combos = {(a, b) for a in _TF for b in _TF}
    if len(out) == 4 and all(p in combos for p in pairs) and len(set(pairs)) == 3:
        missing = (combos - set(pairs)).pop()
        dups = [k for k in snapped if pairs.count(pairs[k]) > 1]
        if dups:
            k = min(dups, key=snapped.__getitem__)
            out[k] = ", ".join(t.capitalize() for t in missing)
    return out


def fetch_audio(client, question: dict, save_dir: Path | None = None) -> tuple[list[bytes], float]:
    """Question + option recordings, downloaded in parallel. Order: question, options in served order."""
    urls = [question["audio"]] + [o["audio"] for o in question["options"]]
    t = time.monotonic()
    with ThreadPoolExecutor(max_workers=len(urls)) as pool:
        clips = list(pool.map(client.download, urls))
    dt = time.monotonic() - t
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        names = ["question.wav"] + [f"option_{o['id']}.wav" for o in question["options"]]
        for name, clip in zip(names, clips):
            (save_dir / name).write_bytes(clip)
    return clips, dt


def voice_to_text(client, question: dict, asr: RemoteWhisper, budget_s: float,
                  save_audio: bool = True) -> tuple[dict, dict]:
    """(text question for the solver, asr info for the trace). Raises on download/ASR failure."""
    folder = DATA_DIR / "audio" / str(question["id"]) if save_audio else None
    clips, download_s = fetch_audio(client, question, folder)
    start = time.monotonic()
    out = asr.transcribe(clips, timeout=budget_s - download_s)
    texts = [clean(t) for t in out["texts"]]
    texts = texts[:1] + snap_true_false(texts[1:])
    text_q = {**question, "text": texts[0],
              "options": [{**o, "text": t} for o, t in zip(question["options"], texts[1:])]}
    info = {"download_s": round(download_s, 3), "asr_wall_s": round(time.monotonic() - start, 3),
            "asr_server_s": out.get("total_s"), "per_clip_asr_s": out.get("asr_s"), "audio_s": out.get("audio_s"),
            "swap": out.get("steps"),
            "raw_texts": out["texts"], "model": out.get("model"), "device": out.get("device"),
            "audio_dir": folder.relative_to(DATA_DIR.parent).as_posix() if folder and folder.is_relative_to(DATA_DIR.parent) else None}
    return text_q, info
