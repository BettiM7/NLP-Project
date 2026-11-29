"""Post-processing of Whisper transcripts before the text system answers a voice question.

Three candidates, compared offline by scripts/agent/asr_postproc_eval.py:
- tidy:    strip what speech adds to short options ("Transmitter?", "Botany!", quotes); no model call.
- hint:    tell the solvers the text was transcribed from speech (a note before the question).
- llm_fix: one LLM call rewrites the question and options as the most likely written original
           ("Roll Tots" -> "rolled oats", "x equals 16" -> "x = 16"), without answering. Guarded: an option
           whose rewrite looks like a different text is kept as transcribed.
"""

from __future__ import annotations

import json
import re
import time
from difflib import SequenceMatcher

import requests

HINT = "(This question and its options were transcribed from speech; some words may be misheard.)"

FIX_SYSTEM = """You restore quiz questions that were read aloud and transcribed by a speech recogniser.
The transcript has recognition errors: misheard words (e.g. "Roll Tots" for "rolled oats", "green horse gas" for
"greenhouse gas"), garbled names and terms, and maths read out in words.
Rewrite the question and each of the 4 options as the most likely original written text:
- fix only recognition errors; keep the wording, do not rephrase, add or remove information;
- do NOT answer the question and do not change which option says what; keep the options in the same order;
- write maths in plain notation (e.g. "x = 16", "R^5", "U ∩ V") and numbers as digits;
- if a passage is already correct, copy it unchanged.
Reply with JSON: {"question": "...", "options": ["...", "...", "...", "..."]}"""

FIX_SCHEMA = {"type": "object", "properties": {"question": {"type": "string"},
                                               "options": {"type": "array", "items": {"type": "string"},
                                                           "minItems": 4, "maxItems": 4}},
              "required": ["question", "options"]}


def tidy_text(text: str) -> str:
    """Drop surrounding quotes and the trailing ?/!/. speech gives short phrases; keep inner punctuation."""
    t = " ".join((text or "").split()).strip().strip('"\'“”')
    return re.sub(r"[?!.]+$", "", t).strip() or t


def tidy(question: dict) -> dict:
    """Options only: the question keeps its question mark."""
    return {**question, "options": [{**o, "text": tidy_text(o["text"])} for o in question["options"]]}


def with_hint(question: dict) -> dict:
    return {**question, "text": f"{HINT}\n{question['text']}"}


def _similar(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def llm_fix(question: dict, model: str = "qwen3.5:9b", base_url: str = "http://localhost:11434",
            timeout: float = 15.0, num_ctx: int = 8192, min_similarity: float = 0.3) -> tuple[dict, dict]:
    """(corrected question, info). On any failure or timeout the question comes back unchanged.

    num_ctx must equal the solvers' num_ctx (else Ollama reloads the model). An option whose rewrite shares
    too little with the transcript (similarity < min_similarity) is kept as transcribed: the model must not
    swap in a different answer."""
    user = json.dumps({"question": question["text"], "options": [o["text"] for o in question["options"]]},
                      ensure_ascii=False)
    body = {"model": model, "stream": False, "think": False, "keep_alive": "2h", "format": FIX_SCHEMA,
            "messages": [{"role": "system", "content": FIX_SYSTEM}, {"role": "user", "content": user}],
            "options": {"temperature": 0, "seed": 0, "num_predict": 700, "num_ctx": num_ctx}}
    t = time.monotonic()
    info: dict = {"model": model}
    try:
        r = requests.post(f"{base_url}/api/chat", json=body, timeout=timeout)
        r.raise_for_status()
        out = json.loads(r.json()["message"]["content"])
        new_q, new_o = str(out["question"]).strip(), [str(x).strip() for x in out["options"]]
        if len(new_o) != 4 or not new_q:
            raise ValueError("bad shape")
    except Exception as e:  # noqa: BLE001 - any failure: answer the raw transcript
        info.update(error=f"{type(e).__name__}: {e}"[:200], fix_s=round(time.monotonic() - t, 3))
        return question, info
    kept = []
    options = []
    for k, (o, n) in enumerate(zip(question["options"], new_o)):
        if not n or _similar(o["text"], n) < min_similarity:
            kept.append(k)
            n = o["text"]
        options.append({**o, "text": n})
    if _similar(question["text"], new_q) < min_similarity:
        new_q = question["text"]
        kept.append("question")
    info.update(fix_s=round(time.monotonic() - t, 3), kept_as_transcribed=kept,
                before={"text": question["text"], "options": [o["text"] for o in question["options"]]},
                after={"text": new_q, "options": [o["text"] for o in options]})
    return {**question, "text": new_q, "options": options}, info
