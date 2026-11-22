"""Score options with Elephant-1 and optionally use it to route verification."""

import json
import math
import string
import subprocess
import sys
import time

from ..runtime import has_cuda_gpu
from .single import SingleCall
from .verification import BoundedVerification


class ElephantDecision:
    name = "elephant_decision"
    model = "baselabs/elephant-1"
    think = False
    supports_confidence = False

    def __init__(self, llm=None, *, cascade=False, decision_margin=0.15):
        if not has_cuda_gpu():
            raise RuntimeError("Elephant-1 requires a Linux runtime with a visible CUDA GPU")
        if cascade and llm is None:
            raise ValueError("The Elephant cascade also needs a local Ollama model")
        if not 0 <= decision_margin <= 1:
            raise ValueError("decision_margin must be between 0 and 1")
        self.baseline = SingleCall(llm) if cascade else None
        self.verifier = BoundedVerification(llm) if cascade else None
        self.decision_margin = decision_margin

    def configuration(self):
        config = {"model": self.model, "think": self.think, "backend": "vLLM /v1/systemone"}
        if self.baseline is not None:
            config.update(baseline=self.baseline.configuration(), decision_margin=self.decision_margin,
                          decision_seconds=5.0, verification_seconds=self.verifier.verification_seconds)
        return config

    def predict(self, question, *, timeout):
        if self.baseline is None:
            return self._score(question, timeout)
        deadline = time.monotonic() + timeout
        baseline = self.baseline.predict(question, timeout=timeout)
        details = {"baseline_option_id": baseline["option_id"], "elephant_status": "budget"}
        result = {**baseline, "strategy_details": details}
        remaining = min(5.0, deadline - time.monotonic() - 0.1)
        if remaining <= 0:
            return result
        try:
            decision = self._score(question, remaining)
        except TimeoutError:
            details["elephant_status"] = "timeout"
            return result
        except (RuntimeError, ValueError, KeyError, TypeError):
            details["elephant_status"] = "failed"
            return result

        details.update(decision["strategy_details"])
        disagree = baseline["option_id"] != decision["option_id"]
        if disagree or details["elephant_margin"] < self.decision_margin:
            details["elephant_status"] = "verify"
            verified = self.verifier.verify(question, baseline, deadline)
            return {**verified, "strategy_details": {**details, **verified["strategy_details"]}}
        details["elephant_status"] = "accepted_baseline"
        return result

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
                [sys.executable, "-m", "mtq.elephant_worker"], input=json.dumps(payload),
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
