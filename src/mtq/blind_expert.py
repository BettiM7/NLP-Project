"""Blind-answer expert: answer WITHOUT seeing the options, then match to the options, steer if needed.

Pipeline (every intermediate result is logged in Answer.raw, so decision policies can be compared offline):
0. MC answer: the usual one-token letter scoring with options (fast; fallback + agreement signal).
1. Blindability check (rules): questions that only make sense with the options ("Which of the
   following...", "best describes", statements, long sentence options) skip the blind route.
2. Blind answer: the main model sees only the question and gives a short final answer.
3. Matcher: deterministic (exact / normalised / numeric) first, else a SMALL model judges which option
   states the same answer, or NONE.
4. Decision / steering:
   - match == MC answer            -> agree: answer it (two independent routes agree)
   - match != MC answer            -> "reveal" steering: main model sees the options AND its own blind
                                      answer, picks a letter (one-token logprobs)
   - no match                      -> "type hint" steering: re-ask blind with the expected answer type
                                      (number / year / name / short phrase, inferred from the options),
                                      re-match; still none -> "reveal" steering
"""

from __future__ import annotations

import json
import re
import time

import requests

from mtq.llm import LETTERS, Answer, OllamaLetterSolver, call_record, capabilities, format_question
from mtq.math_specialist import match_option

BLIND_SYSTEM = ("Answer the question. If a calculation is needed, think briefly. End with one line "
                "'Final answer: <answer>' where <answer> is as short as possible (a name, number, term or short phrase).")
MATCH_PROMPT = ("Question: {question}\nCandidate answer: {candidate}\n\nOptions:\n{options}\n\n"
                "Which option states the same answer as the candidate answer (same entity, value or meaning)? "
                "If none of them does, choose NONE.")
MATCH_SCHEMA = {"type": "object", "properties": {"option": {"type": "string", "enum": [*LETTERS, "NONE"]}},
                "required": ["option"]}
REVEAL_PROMPT = ("Earlier, without seeing the options, you answered this question with: \"{blind}\".\n"
                 "Now pick the correct option. Your earlier answer may be right or wrong: trust it only if it "
                 "really matches an option, otherwise reconsider.")
NOT_BLINDABLE = re.compile(r"which of the following|best describes|following statements?|statement 1|"
                           r"according to the (passage|article|text)|true statement|which statement|"
                           r"\bI\.\s|\bII\.\s|all of the above|none of the above", re.I)


def blindable(question: dict) -> tuple[bool, str]:
    text = question.get("text") or ""
    opts = [o.get("text") or "" for o in question["options"]]
    if NOT_BLINDABLE.search(text) or any(NOT_BLINDABLE.search(o) for o in opts):
        return False, "options_dependent_wording"
    if sum(len(o.split()) for o in opts) / max(1, len(opts)) > 8:
        return False, "sentence_options"
    return True, "ok"


def answer_type(options: list[dict]) -> str:
    texts = [o["text"].strip() for o in options]
    if all(re.fullmatch(r"(1[0-9]{3}|20[0-9]{2})( (BC|BCE|AD|CE))?", t) for t in texts):
        return "a year"
    if all(re.search(r"\d", t) and len(t.split()) <= 4 for t in texts):
        return "a number or numeric expression (with units if relevant)"
    if all(t[:1].isupper() and len(t.split()) <= 4 for t in texts):
        return "a name or proper noun (a few words)"
    return "a short phrase (a few words)"


def option_token_prob(logprobs: list[dict], choice: str) -> float:
    """Probability of the first token of the chosen value right after `"option": "`."""
    import math
    text = ""
    for tok in logprobs:
        if re.search(r'"option"\s*:\s*"?\s*$', text):
            return math.exp(tok.get("logprob", 0.0))
        text += tok.get("token", "")
    return 0.0


def final_line(text: str) -> str:
    """The text after the last 'Final answer:'; empty if the model never got there (e.g. token limit)."""
    m = re.findall(r"final answer\s*:\s*(.+)", text, flags=re.I)
    if not m:
        return ""
    return m[-1].strip(" 	*.$`_")[:200]


class BlindExpert:
    name = "blind_match"

    def __init__(self, model: str = "qwen3.5:9b", matcher_model: str = "qwen3:4b", base_url: str = "http://localhost:11434",
                 num_ctx: int = 8192, blind_tokens: int = 600, blind_tokens_math: int = 1500):
        self.model, self.matcher_model, self.base_url = model, matcher_model, base_url.rstrip("/")
        self.num_ctx, self.blind_tokens, self.blind_tokens_math = num_ctx, blind_tokens, blind_tokens_math
        self.mc = OllamaLetterSolver(model, base_url=base_url, num_ctx=num_ctx)
        self.session = requests.Session()
        self.system = BLIND_SYSTEM

    # -- model calls ------------------------------------------------------------------------------
    def _post(self, body: dict, timeout: float) -> tuple[dict, float]:
        t = time.monotonic()
        r = self.session.post(f"{self.base_url}/api/chat", json=body, timeout=max(0.5, timeout))
        r.raise_for_status()
        return r.json(), time.monotonic() - t

    def blind(self, question: dict, timeout: float, hint: str | None = None) -> tuple[str, dict]:
        user = question["text"] + (f"\n\n(The answer is expected to be {hint}.)" if hint else "")
        body = {"model": self.model, "stream": False, "keep_alive": "2h",
                "messages": [{"role": "system", "content": self.system}, {"role": "user", "content": user}],
                "options": {"temperature": 0, "seed": 0, "num_ctx": self.num_ctx,
                            "num_predict": self.blind_tokens_math if question.get("category") == "university_knowledge"
                            else self.blind_tokens}}
        if "thinking" in capabilities(self.base_url, self.model):
            body["think"] = False
        out, wall = self._post(body, timeout)
        rec = call_record(body, out, wall)
        rec["role"] = "blind_hint" if hint else "blind"
        return final_line((out.get("message") or {}).get("content") or ""), rec

    def match(self, question: dict, candidate: str, timeout: float) -> tuple[int | None, str, float, dict | None]:
        """(option id or None, method, confidence, call record)."""
        oid = match_option(candidate, question["options"]) if candidate else None
        if oid is not None:
            return oid, "deterministic", 1.0, None
        if not candidate:
            return None, "empty", 0.0, None
        opts = "\n".join(f"{L}. {o['text']}" for L, o in zip(LETTERS, question["options"]))
        body = {"model": self.matcher_model, "stream": False, "keep_alive": "2h", "format": MATCH_SCHEMA,
                "logprobs": True, "top_logprobs": 10,
                "messages": [{"role": "user", "content": MATCH_PROMPT.format(question=question["text"], candidate=candidate, options=opts)}],
                "options": {"temperature": 0, "seed": 0, "num_predict": 20, "num_ctx": self.num_ctx}}
        if "thinking" in capabilities(self.base_url, self.matcher_model):
            body["think"] = False
        out, wall = self._post(body, timeout)
        rec = call_record(body, out, wall)
        rec["role"] = "matcher"
        try:
            choice = json.loads(out["message"]["content"])["option"]
        except (ValueError, KeyError, TypeError):
            return None, "matcher_parse_error", 0.0, rec
        conf = option_token_prob(out.get("logprobs") or [], choice)
        if choice == "NONE" or choice not in LETTERS[: len(question["options"])]:
            return None, "matcher_none", conf, rec
        return question["options"][LETTERS.index(choice)]["id"], "matcher", conf, rec

    def reveal(self, question: dict, blind_answer: str, timeout: float) -> tuple[Answer, dict]:
        body = self.mc.request_body(question)
        body["messages"][-1]["content"] = REVEAL_PROMPT.format(blind=blind_answer) + "\n\n" + format_question(question)
        out, wall = self._post(body, timeout)
        rec = call_record(body, out, wall)
        rec["role"] = "reveal"
        return self.mc.parse(question, out, wall), rec

    # -- pipeline ---------------------------------------------------------------------------------
    def solve(self, question: dict, budget_s: float | None = None) -> Answer:
        start = time.monotonic()
        deadline = start + (28.0 if budget_s is None else budget_s)
        left = lambda: deadline - time.monotonic()  # noqa: E731
        texts = {o["id"]: o["text"] for o in question["options"]}
        calls, log = [], {}

        mc = self.mc.solve(question, budget_s=left())
        calls += mc.raw.get("calls", [])
        log.update(mc_option=mc.option_id, mc_text=texts.get(mc.option_id), mc_conf=round(mc.confidence, 4))
        final, final_by = mc, "mc_only"

        ok, why = blindable(question)
        log["blindable"] = why
        try:
            if ok and left() > 3:
                blind, rec = self.blind(question, left() - 2)
                calls.append(rec)
                oid, method, mconf, mrec = self.match(question, blind, min(5, left() - 1))
                calls += [mrec] if mrec else []
                log.update(blind_answer=blind, blind_option=oid, blind_text=texts.get(oid), match_method=method,
                           match_conf=round(mconf, 4))
                if oid is None and left() > 3:  # steering 1: answer-type hint, then re-match
                    hint = answer_type(question["options"])
                    blind2, rec = self.blind(question, left() - 2, hint=hint)
                    calls.append(rec)
                    oid, method, mconf, mrec = self.match(question, blind2, min(5, left() - 1))
                    calls += [mrec] if mrec else []
                    log.update(steer_hint=hint, blind_answer_2=blind2, blind_option=oid, blind_text=texts.get(oid),
                               match_method=method + "+hint", match_conf=round(mconf, 4))
                    blind = blind2 if oid is not None else blind
                if oid is not None and oid == mc.option_id:
                    final_by = "agree"
                elif left() > 1:  # disagreement or still no match: steering 2, reveal options with the blind answer
                    ans, rec = self.reveal(question, blind, left() - 0.5)
                    calls.append(rec)
                    log.update(reveal_option=ans.option_id, reveal_text=texts.get(ans.option_id),
                               reveal_conf=round(ans.confidence, 4))
                    if ans.option_id is not None:
                        final, final_by = ans, ("reveal_after_disagree" if oid is not None else "reveal_after_no_match")
        except requests.RequestException as e:
            log["error"] = f"{type(e).__name__}"
        log["final_by"] = final_by
        log["agree"] = log.get("blind_option") is not None and log.get("blind_option") == mc.option_id
        answer = Answer(option_id=final.option_id, probs=final.probs, letter_mass=final.letter_mass,
                        latency_s=time.monotonic() - start, raw={"calls": calls, "blind": log, "steps": len(calls)})
        return answer
