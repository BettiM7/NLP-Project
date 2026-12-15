"""Baseline solver: ask a local Ollama model for the answer letter and read its probabilities.

One request per question: the model generates a single token (A/B/C/D) and Ollama returns the
top-k log-probabilities of that token. We turn them into a distribution over the four options.
The distribution is the confidence used later for abstention and calibration.

Plain REST against Ollama (http://localhost:11434), not the quiz server: QuizClient is not involved.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import requests

LETTERS = "ABCD"

SYSTEM_PROMPT = (
    "You are an expert quiz player. Answer the multiple-choice question. "
    "Reply with exactly one letter: A, B, C or D."
)

# Prompt variants for the one-letter answer, derived from failure analysis of qwen3.5:9b traces
# (docs/reports, artifacts/benchmarks). Select with OllamaLetterSolver(system=SYSTEM_PROMPTS[...]).
SYSTEM_PROMPTS = {
    "v1": SYSTEM_PROMPT,
    "v2": (
        "You are an expert quiz player. The questions were written from Wikipedia articles and textbooks.\n"
        "- Prefer the option stating the specific fact the source would state over vague or generic statements.\n"
        "- When a question asks how something influenced, related to or connects with something else, options "
        "claiming there was no influence or no connection are usually wrong.\n"
        "- For 'what term describes' questions, choose the most precise technical term, not a broader one.\n"
        "- If the question lacks the data needed to compute an exact answer, an option saying so may be correct.\n"
        "- Check simple facts (colours, arithmetic, units) before answering.\n"
        "Reply with exactly one letter: A, B, C or D."
    ),
    "v3": (
        "You are an expert quiz player. Many questions were generated from a specific Wikipedia article: the correct "
        "option is the one that article would state, which is often more specific or less obvious than the "
        "popular belief. Distractors are plausible-sounding generalisations. Reply with exactly one letter: A, B, C or D."
    ),
}


@dataclass
class Answer:
    """Output of a solver for one question."""

    option_id: int | None  # server option id to submit, None = abstain / failed
    probs: dict[int, float] = field(default_factory=dict)  # option id -> probability (sums to 1)
    letter_mass: float = 0.0  # probability mass the model put on A-D at all (format compliance)
    latency_s: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)  # debugging: generated token, top logprobs

    @property
    def confidence(self) -> float:
        return max(self.probs.values()) if self.probs else 0.0


def format_question(question: dict, context: str | None = None) -> str:
    """Question text plus options labelled A-D in the order the server sent them (optionally after context)."""
    lines = (["Context (Wikipedia excerpts, may be incomplete):", context.strip(), "", "Question:"] if context else [])
    lines += [question["text"].strip(), ""]
    for letter, option in zip(LETTERS, question["options"]):
        lines.append(f"{letter}. {option['text'].strip()}")
    lines += ["", "Answer:"]
    return "\n".join(lines)


def letter_of(token: str) -> str | None:
    """'A', ' B', 'C.', '(D' -> the letter; anything else -> None."""
    t = token.strip().strip("().:*").upper()
    return t if len(t) == 1 and t in LETTERS else None


def letter_probs(top_logprobs: list[dict]) -> tuple[dict[str, float], float]:
    """Sum the probability of every token variant of each letter; return normalised probs and raw mass."""
    mass = dict.fromkeys(LETTERS, 0.0)
    for entry in top_logprobs:
        letter = letter_of(entry.get("token", ""))
        if letter:
            mass[letter] += math.exp(entry["logprob"])
    total = sum(mass.values())
    if total == 0:
        return {}, 0.0
    return {k: v / total for k, v in mass.items()}, total


def call_record(request: dict, response: dict, wall_s: float, top_k: int = 10) -> dict:
    """What we log about one Ollama call: prompt, output, reasoning trace, tokens, server-side timings."""
    ns = lambda k: round(response[k] / 1e9, 4) if response.get(k) is not None else None  # noqa: E731
    message = response.get("message", {})
    logprobs = response.get("logprobs") or []
    return {
        "backend": "ollama",
        "model": request.get("model"),
        "options": request.get("options"),
        "think": request.get("think"),
        "messages": request.get("messages"),
        "content": message.get("content"),
        "thinking": message.get("thinking"),  # reasoning trace when think=True
        "top_logprobs": [{"token": t.get("token"), "logprob": round(t.get("logprob", 0.0), 4)}
                         for t in (logprobs[0].get("top_logprobs", [])[:top_k] if logprobs else [])],
        "prompt_tokens": response.get("prompt_eval_count"),
        "output_tokens": response.get("eval_count"),
        "load_s": ns("load_duration"),
        "prompt_eval_s": ns("prompt_eval_duration"),
        "eval_s": ns("eval_duration"),
        "server_total_s": ns("total_duration"),
        "wall_s": round(wall_s, 4),  # includes network/tunnel; wall_s - server_total_s = transport overhead
        "done_reason": response.get("done_reason"),
    }


_CAPS: dict[tuple[str, str], set[str]] = {}


def capabilities(base_url: str, model: str) -> set[str]:
    """Ollama model capabilities (e.g. {"completion", "tools", "thinking"}), cached per model."""
    key = (base_url, model)
    if key not in _CAPS:
        try:
            r = requests.post(f"{base_url}/api/show", json={"model": model}, timeout=10)
            _CAPS[key] = set(r.json().get("capabilities") or []) if r.ok else set()
        except requests.RequestException:
            return set()
    return _CAPS[key]


class OllamaLetterSolver:
    """Zero-shot answer-letter solver on top of a local Ollama server."""

    name = "letter"

    def __init__(self, model: str, base_url: str = "http://localhost:11434", system: str = SYSTEM_PROMPT,
                 top_logprobs: int = 20, timeout: float = 60.0, num_ctx: int = 8192):
        self.model, self.base_url, self.system = model, base_url.rstrip("/"), system
        self.top_logprobs, self.timeout, self.num_ctx = top_logprobs, timeout, num_ctx
        self.session = requests.Session()

    def request_body(self, question: dict, context: str | None = None, system: str | None = None) -> dict:
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system or self.system},
                {"role": "user", "content": format_question(question, context)},
            ],
            "stream": False,
            "logprobs": True,
            "top_logprobs": self.top_logprobs,
            "keep_alive": "2h",
            "options": {"temperature": 0, "num_predict": 1, "seed": 0, "num_ctx": self.num_ctx},
        }
        if "thinking" in capabilities(self.base_url, self.model):
            body["think"] = False  # thinking models (qwen3): answer directly. Others reject the field.
        return body

    def solve(self, question: dict, budget_s: float | None = None) -> Answer:
        """Answer one question. `budget_s` caps the request time (raises requests.Timeout when exceeded)."""
        start = time.monotonic()
        body = self.request_body(question)
        timeout = self.timeout if budget_s is None else max(0.1, min(self.timeout, budget_s))
        response = self.session.post(f"{self.base_url}/api/chat", json=body, timeout=timeout)
        response.raise_for_status()
        out = response.json()
        answer = self.parse(question, out, time.monotonic() - start)
        answer.raw["calls"] = [call_record(body, out, answer.latency_s)]
        return answer

    @staticmethod
    def parse(question: dict, body: dict, latency_s: float = 0.0) -> Answer:
        """Turn an Ollama /api/chat response into an Answer (separate from solve() so it can be tested)."""
        logprobs = body.get("logprobs") or []
        generated = body.get("message", {}).get("content", "")
        raw = {"generated": generated, "top": logprobs[0].get("top_logprobs", []) if logprobs else []}
        by_letter, mass = letter_probs(raw["top"])
        if not by_letter:  # no logprobs returned: fall back to the generated letter, no confidence
            letter = letter_of(generated)
            by_letter, mass = ({letter: 1.0}, 0.0) if letter else ({}, 0.0)
        ids = [o["id"] for o in question["options"]]
        probs = {ids[LETTERS.index(k)]: p for k, p in by_letter.items() if LETTERS.index(k) < len(ids)}
        best = max(probs, key=probs.get) if probs else None
        return Answer(option_id=best, probs=probs, letter_mass=mass, latency_s=latency_s, raw=raw)

    def warm_up(self) -> float:
        """Load the model into GPU memory; returns seconds taken."""
        start = time.monotonic()
        self.solve({"text": "2 + 2 = ?", "options": [{"id": i, "text": str(i + 3)} for i in range(4)]})
        return time.monotonic() - start
