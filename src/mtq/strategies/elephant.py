"""Score options with Elephant-1 and optionally use it to route verification."""

import json
import math
import string
import subprocess
import sys
import time

from ..runtime import has_cuda_gpu
from ..vllm import api_base_url
from .single import SingleCall


class ElephantDecision:
    name = "elephant_decision"
    model = "baselabs/elephant-1"
    think = False
    supports_confidence = False

    def __init__(self, llm=None, *, cascade=False, decision_margin=0.15, base_url=None, model=None):
        if base_url is None and not has_cuda_gpu():
            raise RuntimeError("Elephant-1 requires a Linux runtime with a visible CUDA GPU")
        self.base_url = api_base_url(base_url or "http://127.0.0.1:8000")
        self.model = model or self.model
        if cascade and llm is None:
            raise ValueError("The Elephant cascade also needs a local chat model")
        if not 0 <= decision_margin <= 1:
            raise ValueError("decision_margin must be between 0 and 1")
        self.baseline = SingleCall(llm) if cascade else None
        self.decision_margin = decision_margin

    def configuration(self):
        config = {"model": self.model, "think": self.think, "backend": "vLLM /v1/systemone"}
        if self.baseline is not None:
            config.update(fallback=self.baseline.configuration(), decision_margin=self.decision_margin)
        return config

    def predict(self, question, *, timeout):
        deadline = time.monotonic() + timeout
        decision = self._score(question, timeout)
        if self.baseline is None:
            return decision
        details = decision["strategy_details"]
        details.update(fallback_status="not_needed", fallback_option_id=None,
                       answer_changed=False)
        if details["elephant_margin"] >= self.decision_margin:
            return decision
        remaining = deadline - time.monotonic() - 0.25
        if remaining <= 0:
            details["fallback_status"] = "budget"
            return decision
        try:
            if hasattr(self.baseline, "predict_with_baseline"):
                fallback = self.baseline.predict_with_baseline(question, decision["option_id"], timeout=remaining)
            else:
                fallback = self.baseline.predict(question, timeout=remaining)
            details["fallback_raw_response"] = fallback.get("raw_response")
            if "strategy_details" in fallback:
                details["tools"] = fallback["strategy_details"]
            choice = fallback["option_id"]
            if choice is None:
                details.update(fallback_status="inconclusive",
                               fallback_failure_reason="Fallback returned no supported option")
                return decision
            if type(choice) is not int or choice not in {o["id"] for o in question["options"]}:
                raise ValueError("Fallback returned an invalid option")
        except TimeoutError as exc:
            details["fallback_status"] = "timeout"
            if hasattr(exc, "tool_details"):
                details["tools"] = exc.tool_details
            return decision
        except (RuntimeError, ValueError, KeyError, TypeError) as exc:
            details["fallback_status"] = "failed"
            details["fallback_failure_reason"] = str(exc)
            if hasattr(exc, "tool_details"):
                details["tools"] = exc.tool_details
            return decision
        details.update(fallback_status="used", fallback_option_id=choice,
                       answer_changed=choice != decision["option_id"],
                       fallback_raw_response=fallback.get("raw_response"))
        if "strategy_details" in fallback:
            details["tools"] = fallback["strategy_details"]
        return {**decision, "option_id": choice}

    def _score(self, question, timeout):
        if timeout <= 0:
            raise TimeoutError("No time remains for Elephant-1 inference")
        options = question["options"]
        if not 2 <= len(options) <= 26:
            raise ValueError("Elephant-1 requires 2 to 26 options")
        option_ids = dict(zip(string.ascii_uppercase, (option["id"] for option in options)))
        payload = {"model": self.model, "state": None, "questions": {"quiz": {
            "type": "choice", "instructions": question["text"],
            "criteria": {label: option["text"] for label, option in zip(option_ids, options)},
        }}}
        try:
            process = subprocess.run(
                [sys.executable, "-m", "mtq.elephant_worker", self.base_url], input=json.dumps(payload),
                capture_output=True, text=True, check=True, timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError("Elephant-1 exceeded its inference budget") from exc
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"Elephant-1 request failed: {exc.stderr.strip()}") from exc

        response = json.loads(process.stdout)
        answer = response["answers"]["quiz"]
        choice, probabilities = answer["choice"], answer["probabilities"]
        if (choice not in option_ids or not isinstance(probabilities, dict)
                or probabilities.keys() != option_ids.keys()
                or any(type(p) not in (int, float) or not 0 <= p <= 1 for p in probabilities.values())
                or not math.isclose(sum(probabilities.values()), 1, abs_tol=0.001)):
            raise ValueError("Elephant-1 returned invalid option probabilities")
        first, second = sorted(probabilities.values(), reverse=True)[:2]
        if probabilities[choice] != first:
            raise ValueError("Elephant-1 choice does not match its highest-scoring option")
        details = {"elephant_option_id": option_ids[choice], "elephant_margin": first - second,
                   "elephant_probabilities": {str(option_ids[label]): p for label, p in probabilities.items()}}
        diagnostics = (response.get("diagnostics") or {}).get("quiz", {})
        if "label_mass" in diagnostics:
            details["elephant_label_mass"] = diagnostics["label_mass"]
        return {"option_id": option_ids[choice], "raw_response": json.dumps(answer), "strategy_details": details}
