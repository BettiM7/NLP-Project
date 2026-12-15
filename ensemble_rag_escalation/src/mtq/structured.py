"""Structured-output solver: one call returns {justification, answer, confidence} as JSON.

- Field order is deliberate: the justification comes FIRST, so it acts as a short chain of thought
  before the answer (not a post-hoc rationalisation).
- `answer` is constrained to the letters A-D by the JSON schema (constrained decoding).
- `confidence` is the model's own (verbal) estimate, 0-1.
- logprobs stay on: the probability distribution of the answer-letter token INSIDE the JSON gives a
  second, independent confidence from the same call.
Answer.probs holds the token distribution when it can be located, otherwise {chosen: verbal}.
Answer.raw["verbal_confidence"], ["token_confidence"], ["justification"] keep both signals for analysis.
"""

from __future__ import annotations

import json
import re
import time

import requests

from mtq.llm import LETTERS, Answer, call_record, capabilities, format_question, letter_probs

SYSTEM = ("You are an expert quiz player. For the multiple-choice question, first write a short justification "
          "(at most two sentences), then the letter of the best option, then your probability (0 to 1) that "
          "this answer is correct. Be honest about uncertainty: use low values when you are guessing.")
SCHEMA = {
    "type": "object",
    "properties": {
        "justification": {"type": "string"},
        "answer": {"type": "string", "enum": list(LETTERS)},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    },
    "required": ["justification", "answer", "confidence"],
}


ANSWER_KEY = re.compile(r'"answer"\s*:\s*"?\s*$')


def answer_token_top(logprobs: list[dict]) -> list[dict]:
    """top_logprobs of the token that holds the answer letter: the first token after `"answer": "`."""
    text = ""
    for tok in logprobs:
        piece = tok.get("token", "")
        if ANSWER_KEY.search(text) and piece.strip().strip('"').strip() in LETTERS:
            return tok.get("top_logprobs") or [{"token": piece, "logprob": tok.get("logprob", 0.0)}]
        text += piece
    return []


class StructuredSolver:
    name = "structured"

    def __init__(self, model: str, base_url: str = "http://localhost:11434", num_ctx: int = 8192,
                 max_tokens: int = 350, timeout: float = 60.0, system: str = SYSTEM):
        self.model, self.base_url, self.num_ctx = model, base_url.rstrip("/"), num_ctx
        self.max_tokens, self.timeout, self.system = max_tokens, timeout, system
        self.session = requests.Session()
        from mtq.llm import OllamaLetterSolver
        self.fallback = OllamaLetterSolver(model, base_url=base_url, num_ctx=num_ctx)

    def request_body(self, question: dict, context: str | None = None) -> dict:
        user = format_question(question, context).rsplit("Answer:", 1)[0].rstrip()
        body = {"model": self.model, "stream": False, "format": SCHEMA, "logprobs": True, "top_logprobs": 10,
                "keep_alive": "2h",
                "messages": [{"role": "system", "content": self.system}, {"role": "user", "content": user}],
                "options": {"temperature": 0, "seed": 0, "num_predict": self.max_tokens, "num_ctx": self.num_ctx}}
        if "thinking" in capabilities(self.base_url, self.model):
            body["think"] = False
        return body

    def solve(self, question: dict, budget_s: float | None = None, context: str | None = None) -> Answer:
        start = time.monotonic()
        body = self.request_body(question, context)
        timeout = self.timeout if budget_s is None else max(0.3, min(self.timeout, budget_s))
        r = self.session.post(f"{self.base_url}/api/chat", json=body, timeout=timeout)
        r.raise_for_status()
        out = r.json()
        answer = self.parse(question, out, time.monotonic() - start)
        calls = [call_record(body, out, answer.latency_s)]
        if answer.option_id is None:  # truncated/invalid JSON: fall back to the one-token letter answer
            left = None if budget_s is None else budget_s - (time.monotonic() - start)
            if left is None or left > 0.5:
                fb = self.fallback.solve(question, budget_s=left)
                fb.raw.update({"fallback": "structured_parse_error", "parse_error": answer.raw.get("parse_error")})
                calls += fb.raw.get("calls", [])
                answer = fb
        answer.raw["calls"] = calls
        answer.latency_s = time.monotonic() - start
        return answer

    @staticmethod
    def parse(question: dict, out: dict, latency_s: float = 0.0) -> Answer:
        content = (out.get("message") or {}).get("content") or ""
        ids = [o["id"] for o in question["options"]]
        try:
            obj = json.loads(content)
            letter = str(obj.get("answer", "")).strip().upper()[:1]
            verbal = float(obj.get("confidence"))
            justification = str(obj.get("justification", ""))
        except (ValueError, TypeError, AttributeError):
            return Answer(option_id=None, latency_s=latency_s, raw={"parse_error": content[:300]})
        if letter not in LETTERS or LETTERS.index(letter) >= len(ids):
            return Answer(option_id=None, latency_s=latency_s, raw={"parse_error": content[:300]})
        chosen = ids[LETTERS.index(letter)]
        by_letter, mass = letter_probs(answer_token_top(out.get("logprobs") or []))
        token_probs = {ids[LETTERS.index(k)]: p for k, p in by_letter.items() if LETTERS.index(k) < len(ids)}
        probs = token_probs or {chosen: max(0.0, min(1.0, verbal))}
        return Answer(option_id=chosen, probs=probs, letter_mass=mass, latency_s=latency_s,
                      raw={"verbal_confidence": verbal, "token_confidence": token_probs.get(chosen),
                           "justification": justification, "letter": letter})
