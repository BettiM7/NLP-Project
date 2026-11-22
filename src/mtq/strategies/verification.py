"""Retry reasoning questions with a short independent solve."""

import json
import time

from .single import SingleCall


class BoundedVerification(SingleCall):
    name = "bounded_verification"

    def __init__(self, llm, *, verification_seconds=5.0):
        super().__init__(llm)
        self.verification_seconds = verification_seconds

    def configuration(self):
        return {**super().configuration(), "verification_seconds": self.verification_seconds,
                "verification_category": "university_knowledge"}

    def predict(self, question, *, timeout):
        deadline = time.monotonic() + timeout
        baseline = super().predict(question, timeout=timeout)
        if question.get("category") != "university_knowledge":
            return baseline
        return self.verify(question, baseline, deadline)

    def verify(self, question, baseline, deadline):
        option_ids = [option["id"] for option in question["options"]]
        details = {"baseline_option_id": baseline["option_id"], "verification_status": "budget"}
        result = {**baseline, "strategy_details": details}
        remaining = min(self.verification_seconds, deadline - time.monotonic() - 0.1)
        if remaining <= 0:
            return result
        options = "\n".join(f'{option["id"]}: {option["text"]}' for option in question["options"])
        prompt = (
            "Independently solve this multiple-choice question. Use a short calculation, "
            "derivation, or logical check and compare the result against all options. "
            "If the question is factual recall or you cannot derive an answer, return null "
            "for option_id and an empty check. Otherwise give the supported option ID and "
            "a short concrete check. Return JSON with option_id and check.\n\n"
            f"Question: {question['text']}\nOptions:\n{options}"
        )
        schema = {"type": "object", "properties": {
            "option_id": {"enum": [*option_ids, None]},
            "check": {"type": "string"}},
            "required": ["option_id", "check"], "additionalProperties": False}
        try:
            raw = self.llm.generate(prompt, timeout=remaining, format_schema=schema, max_tokens=192)
            verdict = json.loads(raw)
            choice, check = verdict["option_id"], verdict["check"]
        except TimeoutError:
            details["verification_status"] = "timeout"
            return result
        except (RuntimeError, ValueError, KeyError, TypeError):
            details["verification_status"] = "failed"
            return result
        if type(choice) is not int or choice not in option_ids or not isinstance(check, str) or not check.strip():
            details["verification_status"] = "inconclusive"
            return result
        details["verification_status"] = "confirmed" if choice == baseline["option_id"] else "overridden"
        details["verification_check"] = check
        return {**result, "option_id": choice, "raw_response": raw}
