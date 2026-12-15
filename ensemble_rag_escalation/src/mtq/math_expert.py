"""Math expert: reasoning ("thinking") model + `run_python` tool, then letter scoring.

Agent loop on Ollama's native tool calling:
1. system + question -> model thinks, may call run_python(code)  (repeat, at most `max_steps`)
2. tool results go back as role="tool" messages
3. when the model gives a final text answer, one extra non-thinking call reads the probabilities of
   A/B/C/D after the whole conversation (same scoring as the baseline, so confidences are comparable).
Every call and tool run is recorded in Answer.raw ("calls", "spans") for the trace.
Time-aware: each call gets the remaining budget. If the loop fails or runs out of time, it falls
back to the fast letter solver while time remains.
"""

from __future__ import annotations

import json
import threading
import time

import requests

from mtq.llm import LETTERS, Answer, OllamaLetterSolver, call_record, format_question
from mtq.pytool import TOOL_SPEC, run_python, tool_message

SYSTEM_PROMPT = (
    "You are a careful mathematician answering a multiple-choice question.\n"
    "- Work step by step.\n"
    "- For any calculation beyond trivial mental arithmetic, call the run_python tool and print() the result; "
    "do not trust mental arithmetic for big numbers, modular arithmetic, probabilities or statistics.\n"
    "- Compare your result with every option; options may be rounded or written differently.\n"
    "- Finish with one line: 'Answer: <letter>'."
)
POT_PROMPT = (
    "You are a careful mathematician answering a multiple-choice question.\n"
    "- Briefly state the method, then immediately call the run_python tool with a short program that computes "
    "the quantity asked and prints it (and, if useful, prints the value of each option for comparison).\n"
    "- Do not do long calculations in your head.\n"
    "- After seeing the output, compare with the options and finish with one line: 'Answer: <letter>'."
)
FINAL_PROMPT = "Based on the work above, reply with exactly one letter: A, B, C or D."


class MathExpert:
    """think=True: hidden reasoning + tool; think=False: program-of-thought (short reasoning, code does the maths)."""

    def __init__(self, model: str = "qwen3:8b", base_url: str = "http://localhost:11434", think: bool = True,
                 max_steps: int = 4, max_tokens: int = 2048, num_ctx: int = 8192, scoring_reserve_s: float = 2.0,
                 py_timeout_s: float = 8.0):
        self.model, self.base_url, self.think = model, base_url.rstrip("/"), think
        self.name = "math_think" if think else "math_pot"
        self.max_steps, self.max_tokens, self.num_ctx = max_steps, max_tokens, num_ctx
        self.scoring_reserve_s, self.py_timeout_s = scoring_reserve_s, py_timeout_s
        self.session = requests.Session()
        self.scorer = OllamaLetterSolver(model, base_url=base_url, num_ctx=num_ctx)  # same num_ctx as all calls: a different value makes Ollama reload the model (~4 s)
        self.system = SYSTEM_PROMPT if think else POT_PROMPT

    def _chat(self, messages: list[dict], deadline: float, think: bool, tools: bool) -> tuple[dict, dict, float]:
        """Streaming chat that stops at `deadline`, keeping whatever was generated so far.

        Returns (request, response-like dict, wall seconds). A cut-off response has done_reason="deadline".
        """
        body = {"model": self.model, "messages": messages, "stream": True, "think": think, "keep_alive": "2h",
                "options": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": 0,
                            "num_predict": self.max_tokens, "num_ctx": self.num_ctx}}
        if tools:
            body["tools"] = [TOOL_SPEC]
        t = time.monotonic()
        out: dict = {"message": {"role": "assistant", "content": "", "thinking": "", "tool_calls": []}}
        read_timeout = max(0.5, deadline - time.monotonic())
        with self.session.post(f"{self.base_url}/api/chat", json=body, stream=True, timeout=(5, read_timeout)) as r:
            r.raise_for_status()
            # The loop below only sees the clock when a chunk arrives; if the stream stalls (e.g. Ollama busy
            # reloading another model) it would overrun. Closing the response at the deadline ends it on time.
            cutoff = threading.Timer(max(0.0, deadline - time.monotonic()), r.close)
            cutoff.daemon = True
            cutoff.start()
            try:
                for line in r.iter_lines():
                    if line:
                        chunk = json.loads(line)
                        msg = chunk.get("message") or {}
                        out["message"]["content"] += msg.get("content") or ""
                        out["message"]["thinking"] += msg.get("thinking") or ""
                        out["message"]["tool_calls"] += msg.get("tool_calls") or []
                        if chunk.get("done"):
                            out.update({k: v for k, v in chunk.items() if k != "message"})
                            break
                    if time.monotonic() > deadline:  # out of time: stop generating, keep the partial output
                        out["done_reason"] = "deadline"
                        break
            except Exception:  # closed by the cutoff timer (or a dropped tunnel) mid-stream
                if time.monotonic() < deadline:
                    raise
                out["done_reason"] = "deadline"
            finally:
                cutoff.cancel()
        if not out["message"]["tool_calls"]:
            del out["message"]["tool_calls"]
        return body, out, time.monotonic() - t

    def solve(self, question: dict, budget_s: float | None = None) -> Answer:
        start = time.monotonic()
        deadline = start + (budget_s if budget_s is not None else 120.0)
        left = lambda: deadline - time.monotonic()  # noqa: E731
        calls, spans, fallback = [], [], None
        messages = [{"role": "system", "content": self.system}, {"role": "user", "content": format_question(question)}]
        try:
            for step in range(self.max_steps):
                if left() < self.scoring_reserve_s + 1:
                    fallback = "out_of_time"
                    break
                body, out, wall = self._chat(messages, deadline - self.scoring_reserve_s, think=self.think, tools=True)
                rec = call_record(body, out, wall)
                rec.update(step=step, tools_offered=True, messages=None)  # full history is the trace's last call
                calls.append(rec)
                msg = out.get("message", {})
                messages.append({k: v for k, v in msg.items() if k in ("role", "content", "thinking", "tool_calls")})
                tool_calls = msg.get("tool_calls") or []
                if out.get("done_reason") == "deadline":
                    fallback = "deadline_cut"
                    break
                if not tool_calls:
                    if out.get("done_reason") == "length":
                        fallback = "token_limit"
                    break
                for tc in tool_calls:
                    fn = tc.get("function", {})
                    args = fn.get("arguments") or {}
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except ValueError:
                            args = {"code": args}
                    t = time.monotonic()
                    res = (run_python(args.get("code", ""), timeout_s=min(self.py_timeout_s, max(1.0, left() - 1)))
                           if fn.get("name") == "run_python" else
                           {"ok": False, "output": "", "error": f"unknown tool {fn.get('name')}", "dur_s": 0})
                    spans.append({"name": "tool:run_python", "start_s": round(t - start, 4), "dur_s": res["dur_s"],
                                  "input": args.get("code", "")[:2000], "output": res["output"][:1000],
                                  "error": res["error"], "step": step})
                    messages.append({"role": "tool", "tool_name": fn.get("name"), "content": tool_message(res)})
            else:
                fallback = "max_steps"
        except requests.RequestException as e:
            fallback = f"error:{type(e).__name__}"

        # final scoring: probabilities of A-D given the whole reasoning (non-thinking, 1 token)
        answer = None
        if left() > 0.3 and calls:
            try:
                body = self.scorer.request_body(question)
                body["messages"] = _visible(messages) + [{"role": "user", "content": FINAL_PROMPT}]
                t = time.monotonic()
                r = self.session.post(f"{self.base_url}/api/chat", json=body, timeout=max(0.3, left()))
                r.raise_for_status()
                out = r.json()
                answer = self.scorer.parse(question, out, time.monotonic() - t)
                rec = call_record(body, out, time.monotonic() - t)
                rec["role"] = "final_scoring"
                calls.append(rec)
            except requests.RequestException as e:
                fallback = (fallback or "") + f"|scoring_error:{type(e).__name__}"
        if answer is None or answer.option_id is None:  # last resort: fast baseline if time allows
            if left() > 0.3:
                try:
                    answer = self.scorer.solve(question, budget_s=left())
                    calls.append({**answer.raw.get("calls", [{}])[0], "role": "fallback_letter"})
                    fallback = fallback or "no_final_letter"
                except requests.RequestException:
                    answer = None
            answer = answer or Answer(option_id=None)

        answer.latency_s = time.monotonic() - start
        answer.raw.update({"calls": calls, "spans": spans, "fallback": fallback, "steps": len(calls),
                           "tool_runs": len(spans), "tool_errors": sum(bool(sp.get("error")) for sp in spans),
                           "messages": messages})
        stated = stated_letter(answer)
        picked = LETTERS[[o["id"] for o in question["options"]].index(answer.option_id)] if answer.option_id is not None else None
        answer.raw.update({"stated_letter": stated, "picked_letter": picked,
                           "stated_vs_picked": None if stated is None else stated == picked})
        return answer


def _visible(messages: list[dict]) -> list[dict]:
    """Make reasoning visible to the scoring call: fold `thinking` into the assistant content."""
    out = []
    for m in messages:
        if m.get("role") == "assistant" and m.get("thinking"):
            m = {**m, "content": f"(reasoning)\n{m['thinking'][-6000:]}\n\n{m.get('content') or ''}".strip()}
            m.pop("thinking", None)
        out.append(m)
    return out


def stated_letter(answer: Answer) -> str | None:
    """The letter the model wrote after 'Answer:' in its last reasoning message (for analysis)."""
    for m in reversed(answer.raw.get("messages", [])):
        if m.get("role") == "assistant" and "Answer:" in (m.get("content") or ""):
            tail = m["content"].rsplit("Answer:", 1)[1].strip().strip("*").strip()
            return tail[:1] if tail[:1] in LETTERS else None
    return None
