"""Math specialist: a small maths-tuned reasoning model (e.g. OpenMath-Nemotron-1.5B) solves the problem,
then its \\boxed{} answer is matched to an option.

1. stream the specialist's chain of thought with its recommended prompt ("put the answer inside \\boxed{}"),
   stopping at the time budget (partial reasoning is kept);
2. take the last \\boxed{...}: a letter A-D, or a value matched to an option (exact text, or numerically);
3. one-token letter scoring by the general model (qwen3:8b) with the reasoning as context gives A-D
   probabilities; a boxed match, when found, decides the option (`decided_by` says which).
Specialists like this are trained on competition maths (numeric answers), not on conceptual MCQ.
"""

from __future__ import annotations

import json
import re
import time

import requests

from mtq.llm import LETTERS, Answer, OllamaLetterSolver, call_record

PROMPT = ("Solve the following math problem. Make sure to put the answer (and only answer) inside \\boxed{{}}. "
          "It is a multiple-choice question: if the answer is one of the options, you may box its letter.\n\n"
          "{question}\n\nOptions:\n{options}")
FINAL_PROMPT = "Given the solution above, which option is correct? Reply with exactly one letter: A, B, C or D."


def last_boxed(text: str) -> str | None:
    """Content of the last \\boxed{...}, with nested braces."""
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    depth, j = 0, i + len("\\boxed{")
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            if depth == 0:
                return text[j:k].strip()
            depth -= 1
    return None


def _norm(s: str) -> str:
    s = re.sub(r"\\text\{([^}]*)\}|\\mathrm\{([^}]*)\}", lambda m: m.group(1) or m.group(2), s or "")
    s = re.sub(r"\\d?frac\{([^}]*)\}\{([^}]*)\}", r"(\1)/(\2)", s)
    s = s.replace("\\left", "").replace("\\right", "").replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("$", "").replace("\\,", "").replace("\\!", "").replace("^\\circ", "").replace("\\%", "%")
    return re.sub(r"\s+", "", s).lower().rstrip(".")


def _value(s: str) -> float | None:
    t = _norm(s).replace("^", "**").replace("\\sqrt", "sqrt").replace("\\pi", "pi").replace("%", "/100")
    t = re.sub(r"sqrt\{([^}]*)\}", r"sqrt(\1)", t)
    if not re.fullmatch(r"[0-9a-z().+\-*/,]+", t) or re.search(r"[a-z]{2,}", re.sub(r"sqrt|pi", "", t)):
        return None
    try:
        from sympy.parsing.sympy_parser import implicit_multiplication_application, parse_expr, standard_transformations
        v = parse_expr(t.replace(",", ""), transformations=standard_transformations + (implicit_multiplication_application,))
        return float(v) if v.is_number else None
    except Exception:  # noqa: BLE001 - any parse failure means "not a number"
        return None


def match_option(boxed: str, options: list[dict]) -> int | None:
    """Option id whose text equals the boxed answer (letter, normalised text, or same numeric value)."""
    b = _norm(boxed).strip("()").strip()
    if len(b) == 1 and b.upper() in LETTERS[: len(options)]:
        return options[LETTERS.index(b.upper())]["id"]
    nb = _norm(boxed)
    for o in options:
        if _norm(o["text"]) == nb:
            return o["id"]
    vb = _value(boxed)
    if vb is not None:
        for o in options:
            vo = _value(o["text"])
            if vo is not None and abs(vo - vb) <= 1e-6 * max(1.0, abs(vb)):
                return o["id"]
    return None


class MathSpecialist:
    def __init__(self, model: str = "hf.co/bartowski/nvidia_OpenMath-Nemotron-1.5B-GGUF:Q8_0",
                 scorer_model: str = "qwen3:8b", base_url: str = "http://localhost:11434",
                 max_tokens: int = 6144, num_ctx: int = 8192, scoring_reserve_s: float = 1.5):
        self.model, self.base_url = model, base_url.rstrip("/")
        self.max_tokens, self.num_ctx, self.scoring_reserve_s = max_tokens, num_ctx, scoring_reserve_s
        self.scorer = OllamaLetterSolver(scorer_model, base_url=base_url, num_ctx=num_ctx)
        self.session = requests.Session()
        short = model.split("/")[-1].split(":")[0]
        self.name = f"math_specialist[{short}]"
        self.system = PROMPT

    def _stream(self, prompt: str, deadline: float) -> tuple[dict, dict, float]:
        body = {"model": self.model, "messages": [{"role": "user", "content": prompt}], "stream": True,
                "keep_alive": "2h", "options": {"temperature": 0.6, "top_p": 0.95, "seed": 0,
                                                 "num_predict": self.max_tokens, "num_ctx": self.num_ctx}}
        t = time.monotonic()
        out = {"message": {"role": "assistant", "content": ""}}
        with self.session.post(f"{self.base_url}/api/chat", json=body, stream=True,
                               timeout=(5, max(0.5, deadline - time.monotonic()))) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if line:
                    chunk = json.loads(line)
                    out["message"]["content"] += (chunk.get("message") or {}).get("content") or ""
                    if chunk.get("done"):
                        out.update({k: v for k, v in chunk.items() if k != "message"})
                        break
                if time.monotonic() > deadline:
                    out["done_reason"] = "deadline"
                    break
        return body, out, time.monotonic() - t

    def solve(self, question: dict, budget_s: float | None = None) -> Answer:
        start = time.monotonic()
        deadline = start + (28.0 if budget_s is None else budget_s)
        options_txt = "\n".join(f"{L}. {o['text']}" for L, o in zip(LETTERS, question["options"]))
        calls, fallback, reasoning = [], None, ""
        try:
            body, out, wall = self._stream(PROMPT.format(question=question["text"], options=options_txt),
                                           deadline - self.scoring_reserve_s)
            rec = call_record(body, out, wall)
            rec["role"] = "specialist_reasoning"
            calls.append(rec)
            reasoning = out["message"]["content"]
            if out.get("done_reason") in ("deadline", "length"):
                fallback = out["done_reason"]
        except requests.RequestException as e:
            fallback = f"error:{type(e).__name__}"

        # strip <think> wrappers some GGUF chat templates keep; the boxed answer is usually at the end
        boxed = last_boxed(reasoning)
        matched = match_option(boxed, question["options"]) if boxed else None

        answer = None
        left = deadline - time.monotonic()
        if left > 0.3:
            try:
                ctx = ("Solution by a maths model:\n" + reasoning[-5000:]) if reasoning else None
                body = self.scorer.request_body({**question}, context=ctx)
                body["messages"][-1]["content"] += "\n\n" + FINAL_PROMPT if ctx else ""
                t = time.monotonic()
                r = self.scorer.session.post(f"{self.base_url}/api/chat", json=body, timeout=max(0.3, left))
                r.raise_for_status()
                out = r.json()
                answer = self.scorer.parse(question, out, time.monotonic() - t)
                rec = call_record(body, out, time.monotonic() - t)
                rec["role"] = "final_scoring"
                calls.append(rec)
            except requests.RequestException as e:
                fallback = (fallback or "") + f"|scoring_error:{type(e).__name__}"
        answer = answer or Answer(option_id=None)
        decided_by = "scorer"
        if matched is not None:
            decided_by = "boxed_match"
            answer.option_id = matched
            answer.probs = answer.probs or {matched: 1.0}
        answer.latency_s = time.monotonic() - start
        answer.raw.update({"calls": calls, "fallback": fallback, "steps": len(calls), "boxed": boxed,
                           "boxed_matched": matched is not None, "decided_by": decided_by,
                           "reasoning_chars": len(reasoning)})
        return answer
