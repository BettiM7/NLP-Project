"""Retry reasoning questions with a short independent solve."""

import json
import time

from .single import SingleCall


class BoundedVerification(SingleCall):
    name = "bounded_verification"
    retry_seconds = 3

    def __init__(self, llm, *, verification_seconds=5.0, retry_seconds=3, max_tokens=192):
        super().__init__(llm)
        self.verification_seconds = verification_seconds
        self.retry_seconds = retry_seconds
        self.max_tokens = max_tokens

    def configuration(self):
        return {**super().configuration(), "verification_seconds": self.verification_seconds,
                "verification_category": "university_knowledge",
                "verification_retry_seconds": self.retry_seconds}

    def predict(self, question, *, timeout):
        deadline = time.monotonic() + timeout
        baseline = super().predict(question, timeout=timeout)
        if question.get("category") != "university_knowledge":
            return baseline
        return self.verify(question, baseline, deadline)

    def verify(self, question, baseline, deadline, *, proposed_option=None, compare_baseline=False):
        option_ids = [option["id"] for option in question["options"]]
        details = {"baseline_option_id": baseline["option_id"], "verification_status": "budget"}
        result = {**baseline, "strategy_details": details}
        deadline = min(deadline - 0.1, time.monotonic() + self.verification_seconds + self.retry_seconds)
        if deadline <= time.monotonic():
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
        checking_override = proposed_option is not None and baseline["option_id"] is not None
        if compare_baseline:
            prompt += (
                f"\n\nCompare your solution to provisional option {baseline['option_id']}. "
                "Return an alternative only if the calculation or rule distinguishes it from that option. "
                "State what rules out the provisional option in baseline_rejection. "
                "If it still fits or the question depends on an unstated convention, return null. "
                "Aim to finish your scratch work within 100 tokens. For a simple problem, use one check. "
                "Finish with one JSON object containing option_id, check, "
                "and baseline_rejection. Use empty strings for both text fields when returning null."
            )
        if checking_override:
            prompt += (
                f"\n\nCheck whether option {proposed_option} uniquely beats option {baseline['option_id']}. "
                "Compare their exact option texts and check the other choices for counterexamples. "
                "State a specific fact or derivation that rules out the baseline in baseline_rejection. "
                "If either could fit, the question is underspecified, or the check only establishes a "
                "property shared by both, return null with empty strings."
            )
        requires_rejection = checking_override or compare_baseline
        if requires_rejection:
            schema["properties"]["baseline_rejection"] = {"type": "string"}
            schema["required"].append("baseline_rejection")
        attempts = details["verification_attempts"] = []
        for attempt, cap in enumerate((self.verification_seconds, self.retry_seconds)):
            remaining = min(cap, deadline - time.monotonic())
            if remaining <= 0:
                return result
            record = {}
            attempts.append(record)
            kwargs = {"timeout": remaining, "format_schema": schema, "max_tokens": self.max_tokens}
            try:
                if hasattr(type(self.llm), "generate_with_metadata"):
                    generated = self.llm.generate_with_metadata(prompt, **kwargs)
                    raw = generated["response"]
                    record.update({key: generated[key] for key in ("done_reason", "eval_count",
                                                                   "thinking_present", "used_default_thinking",
                                                                   "thinking_chunks", "response_chunks",
                                                                   "inline_thinking_present",
                                                                   "response_nonspace_chars",
                                                                   "response_json_started")
                                   if key in generated})
                else:
                    raw = self.llm.generate(prompt, **kwargs)
            except TimeoutError as exc:
                record.update(getattr(exc, "progress", {}))
                record["error"] = "TimeoutError"
                details["verification_status"] = "timeout"
                return result
            except (RuntimeError, ValueError, KeyError, TypeError) as exc:
                record["error"] = type(exc).__name__
                details.update(verification_status="failed", verification_error=record["error"])
                return result
            try:
                if compare_baseline and isinstance(raw, str):
                    raw = raw.strip()
                    record["final_answer_present"] = bool(raw)
                    if raw.startswith("```json\n") and raw.endswith("\n```"):
                        raw = raw.removeprefix("```json\n").removesuffix("\n```")
                verdict = json.loads(raw)
                if compare_baseline and (not isinstance(verdict, dict) or verdict.keys() != schema["properties"].keys()):
                    raise ValueError("Unexpected verification fields")
                choice, check = verdict["option_id"], verdict["check"]
                if (choice is not None and (type(choice) is not int or choice not in option_ids)
                        or not isinstance(check, str)
                        or (requires_rejection and not isinstance(verdict["baseline_rejection"], str))):
                    raise ValueError("Invalid verification fields")
                details.pop("verification_error", None)
                break
            except (ValueError, KeyError, TypeError) as exc:
                record["error"] = type(exc).__name__
                details.update(verification_status="failed", verification_error=record["error"])
                if attempt:
                    return result
                prompt += "\nReturn a single complete JSON object. Keep each text field under 25 words."
        if (type(choice) is not int or choice not in option_ids or not isinstance(check, str) or not check.strip()
                or (proposed_option is not None and choice != proposed_option)):
            details["verification_status"] = "inconclusive"
            return result
        if checking_override or (compare_baseline and choice != baseline["option_id"]):
            rejection = verdict.get("baseline_rejection")
            if not isinstance(rejection, str) or not rejection.strip():
                details["verification_status"] = "inconclusive"
                return result
            details["baseline_rejection"] = rejection.strip()
        details["verification_status"] = "confirmed" if baseline["option_id"] in (None, choice) else "overridden"
        details["verification_check"] = check
        return {**result, "option_id": choice, "raw_response": raw}
