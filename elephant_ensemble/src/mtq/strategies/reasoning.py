"""Use native Ollama thinking for university questions after an Elephant decision."""

import math
import time
import warnings

from .elephant import ElephantDecision
from .tools import verify_university_math
from .verification import BoundedVerification


class UniversityReasoningFallback(BoundedVerification):
    def configuration(self):
        return {**super().configuration(), "max_tokens": self.max_tokens,
                "requires_baseline_rejection": True}

    def predict_with_baseline(self, question, baseline, *, timeout):
        started = time.monotonic()
        exact = verify_university_math(question)
        if exact is not None:
            return exact

        deadline = min(started + timeout, time.monotonic() + self.verification_seconds)
        result = self.verify(question, {"option_id": baseline}, deadline, compare_baseline=True)
        details = result["strategy_details"]
        if details["verification_status"] == "timeout" or time.monotonic() >= deadline:
            details["verification_status"] = "timeout"
            error = TimeoutError("Ministral did not finish within the reasoning budget")
            error.tool_details = details
            raise error
        if result["option_id"] == baseline:
            result["option_id"] = None
        return result

    def warmup(self, *, allow_generation_timeout=False):
        question = {"text": "How many integers from 1 through 12 are divisible by 3?",
                    "options": [{"id": 0, "text": "3"}, {"id": 1, "text": "4"}]}
        started = time.monotonic()
        try:
            self.llm.preload(timeout=90)
        except (TimeoutError, RuntimeError) as exc:
            raise RuntimeError(
                f"7c could not preload {self.llm.model}: {exc}. "
                f"{self._residency()}. Check ollama ps, nvidia-smi, and the Ollama server log."
            ) from exc
        preload_seconds = round(time.monotonic() - started, 3)
        residency = self._residency()
        started = time.monotonic()
        result = self.verify(question, {"option_id": 0}, started + self.verification_seconds,
                             compare_baseline=True)
        generation_seconds = round(time.monotonic() - started, 3)
        details = result["strategy_details"]
        attempts = details.get("verification_attempts", [])
        report = {"preload_seconds": preload_seconds, "generation_seconds": generation_seconds,
                  "residency": residency, "verification_status": details["verification_status"],
                  "last_attempt": attempts[-1] if attempts else {}}
        if allow_generation_timeout and details["verification_status"] == "timeout":
            warnings.warn("Ministral exceeded the quiz budget on the warmup question. "
                          "Replay can continue with Elephant as the fallback.", stacklevel=2)
            return report
        if result["option_id"] != 1:
            attempt = report["last_attempt"]
            hint = (" Increase REASONING_MAX_TOKENS or check that the model emits a final answer."
                    if attempt.get("done_reason") == "length" else
                    " Check the Ollama log if the request failed.")
            raise RuntimeError(
                f"7c preloaded {self.llm.model} in {preload_seconds:g}s, but generation "
                f"did not return a valid answer in {generation_seconds:g}s "
                f"({details['verification_status']}). {residency}. "
                f"Last attempt: {attempt or 'none'}.{hint}"
            )
        if not any(attempt.get("thinking_present") for attempt in attempts):
            warnings.warn(
                f"7c warmup returned the correct answer for {self.llm.model}, but Ollama did not "
                "report thinking. Check the Ollama version and model tag to confirm native thinking.",
                stacklevel=2,
            )
        return report

    def _residency(self):
        try:
            model = self.llm.loaded_model()
        except RuntimeError as exc:
            return str(exc)
        if model is None:
            return "Ollama does not list the model as loaded"
        context = model.get("context_length", "unknown")
        size, vram = model.get("size"), model.get("size_vram")
        if type(size) is int and type(vram) is int:
            return f"Ollama reports {vram / 2**30:.2f} of {size / 2**30:.2f} GiB in VRAM (context {context})"
        return f"Ollama reports the model is loaded (context {context}, VRAM usage unavailable)"


class ElephantTools7c(ElephantDecision):
    name = "elephant_tools_7c"

    def __init__(self, llm, *, base_url=None, model=None, reasoning_seconds=18.0,
                 reasoning_max_tokens=1024):
        if llm is None or llm.think is not True:
            raise ValueError("7c needs an Ollama reasoning model with THINK = True")
        if not math.isfinite(reasoning_seconds) or reasoning_seconds <= 0:
            raise ValueError("reasoning_seconds must be finite and positive")
        if type(reasoning_max_tokens) is not int or reasoning_max_tokens <= 0:
            raise ValueError("reasoning_max_tokens must be a positive integer")
        super().__init__(base_url=base_url, model=model)
        self.baseline = UniversityReasoningFallback(
            llm, verification_seconds=reasoning_seconds, retry_seconds=0, max_tokens=reasoning_max_tokens,
        )

    def configuration(self):
        config = super().configuration()
        del config["decision_margin"]
        return {**config, "fallback_routing": "university_knowledge",
                "university_override": "deterministic_math_or_reasoned_alternative"}

    def should_route(self, question, details):
        return question.get("category") == "university_knowledge"
