"""Architecture 8: Elephant with permutation averaging, sampled votes and program evidence.

1. Elephant scores the question once. A confident top-two margin returns that choice.
2. Otherwise, in parallel and within one bounded budget:
   * Elephant rescores cyclic rotations of the options and the probabilities are averaged,
     which cancels position bias (not in entertainment, where it lowered accuracy);
   * the chat model gives several sampled votes, each on a differently rotated option list
     (skipped where the category's vote weight is zero: entertainment and science_nature);
   * for calculation-heavy categories, the chat model writes short Python programs that are
     run in a restricted worker, with one corrected retry after an error; a result counts
     only when its computed value matches exactly one option (text matches are recorded
     but ignored).
3. The evidence is pooled log-linearly. The answer moves away from the permutation-averaged
   Elephant choice only when the pooled distribution prefers another option by a clear margin.

Every component is recorded in ``strategy_details`` so the weights can be re-tuned offline
from a validation trace (see ``mtq.ensemble_tuning``).
"""

import json
import math
import re
import string
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, wait
from .elephant import ElephantDecision
from .tools import _matching_numeric_options

DEFAULT_WEIGHTS = {"elephant": 1.0, "votes": 0.5, "programs": 1.25}
# Article-based categories: Ministral's general knowledge disagrees with the source
# article more often than Elephant does (validation trace of 30 November 2026).
DEFAULT_CATEGORY_WEIGHTS = {"entertainment": {"votes": 0.0}, "science_nature": {"votes": 0.0},
                            # Votes beat Elephant on uncertain university questions (validation).
                            "university_knowledge": {"votes": 1.0}}
PROGRAM_RULES = (
    "You may import only math, cmath, fractions, decimal, statistics, itertools, functools, "
    "collections, datetime, calendar and sympy. Do not use lambdify, sympify, parse_expr, eval, "
    "exec, open or strings as SymPy input: build expressions from symbols(...) and operators. "
    "Define every name before use and use only functions that exist in those modules; for "
    "probability use statistics.NormalDist or explicit formulas instead of sympy.stats. "
    "Do not read input, files or the network. Assign the final result to a variable named answer: "
    "a number, a tuple of numbers in the same order as they appear in the options, or the exact "
    "text of the correct option when the result is not numeric. Keep the program short. "
    "Return a JSON object with one field \"code\" containing the program."
)
# High-school science programs only ever matched by option text, which carried no signal.
PROGRAM_CATEGORIES = ("university_knowledge",)
# Rotation averaging broke 7 correct entertainment answers and fixed 1 (validation, 30 Nov 2026).
NO_ROTATION_CATEGORIES = ("entertainment",)
# A program counts as evidence only when it computed a value or expression that matched one
# option. A verbatim copy of an option's text ("text") is recorded but not counted.
COMPUTED_MATCHES = frozenset({"numeric", "displayed_precision", "nearest", "symbolic"})


def program_evidence(programs):
    """Option IDs from programs whose computed value matched exactly one option."""
    return [program["option_id"] for program in programs
            if program.get("option_id") is not None and program.get("match") in COMPUTED_MATCHES]


def rotate(options, shift):
    shift %= len(options)
    return options[shift:] + options[:shift]


class ElephantEnsemble:
    name = "elephant_ensemble"
    supports_confidence = False
    think = False

    def __init__(self, llm, *, base_url=None, model=None, confident_margin=0.6, permutations=4,
                 votes=3, programs=2, program_categories=PROGRAM_CATEGORIES,
                 no_rotation_categories=NO_ROTATION_CATEGORIES, weights=None,
                 category_weights=None, override_margin=0.1, smoothing=0.5, ensemble_seconds=14.0,
                 reserve_seconds=0.5, vote_max_tokens=512, program_max_tokens=900,
                 vote_temperature=0.7, program_temperature=0.5, program_seconds=4.0,
                 program_retries=1):
        if llm is None:
            raise ValueError("Architecture 8 needs a local chat model")
        if not 0 <= confident_margin <= 1 or not 0 <= override_margin <= 1:
            raise ValueError("Margins must be between 0 and 1")
        if permutations < 1 or votes < 0 or programs < 0 or program_retries < 0 or smoothing <= 0:
            raise ValueError("Invalid ensemble sizes or smoothing")
        self.llm = llm
        self.elephant = ElephantDecision(None, base_url=base_url, model=model)
        self.model = self.elephant.model
        self.confident_margin = confident_margin
        self.permutations = permutations
        self.no_rotation_categories = tuple(no_rotation_categories)
        self.votes = votes
        self.programs = programs
        self.program_categories = tuple(program_categories)
        self.weights = {**DEFAULT_WEIGHTS, **(weights or {})}
        # Pass {} to use the same weights in every category.
        self.category_weights = {category: dict(overrides) for category, overrides in (
            DEFAULT_CATEGORY_WEIGHTS if category_weights is None else category_weights).items()}
        self.program_retries = program_retries
        self.override_margin = override_margin
        self.smoothing = smoothing
        self.ensemble_seconds = ensemble_seconds
        self.reserve_seconds = reserve_seconds
        self.vote_max_tokens = vote_max_tokens
        self.program_max_tokens = program_max_tokens
        self.vote_temperature = vote_temperature
        self.program_temperature = program_temperature
        self.program_seconds = program_seconds

    def configuration(self):
        return {"model": self.model, "think": self.think, "backend": "vLLM /v1/systemone",
                "chat_model": self.llm.model, "chat_think": self.llm.think,
                "confident_margin": self.confident_margin, "permutations": self.permutations,
                "no_rotation_categories": list(self.no_rotation_categories),
                "votes": self.votes, "programs": self.programs,
                "program_categories": list(self.program_categories), "weights": self.weights,
                "category_weights": self.category_weights, "program_retries": self.program_retries,
                "override_margin": self.override_margin, "smoothing": self.smoothing,
                "ensemble_seconds": self.ensemble_seconds, "reserve_seconds": self.reserve_seconds,
                "vote_max_tokens": self.vote_max_tokens, "program_max_tokens": self.program_max_tokens,
                "vote_temperature": self.vote_temperature,
                "program_temperature": self.program_temperature,
                "program_seconds": self.program_seconds}

    def weights_for(self, category):
        return weights_for(self.weights, self.category_weights, category)

    # Elephant ---------------------------------------------------------------

    def _score(self, question, timeout):
        return self.elephant._score(question, timeout)

    def _score_rotation(self, question, shift, timeout):
        rotated = {**question, "options": rotate(question["options"], shift)}
        started = time.monotonic()
        decision = self._score(rotated, timeout)
        return {"shift": shift, "probabilities": decision["strategy_details"]["elephant_probabilities"],
                "seconds": round(time.monotonic() - started, 3)}

    # Votes ------------------------------------------------------------------

    def _vote(self, question, index, timeout):
        options = rotate(question["options"], index + 1)
        letters = string.ascii_uppercase[:len(options)]
        listing = "\n".join(f"{letter}. {option['text']}" for letter, option in zip(letters, options))
        prompt = ("Answer the multiple-choice question. First reason in the \"reasoning\" field in "
                  "plain text without Markdown, at most 60 words including any calculation, then give "
                  "the letter of the best option in \"answer\".\n\n"
                  f"Question: {question['text']}\nOptions:\n{listing}")
        schema = {"type": "object", "properties": {
            "reasoning": {"type": "string"}, "answer": {"type": "string", "enum": list(letters)}},
            "required": ["reasoning", "answer"], "additionalProperties": False}
        started = time.monotonic()
        raw = self.llm.generate(prompt, timeout=timeout, format_schema=schema,
                                max_tokens=self.vote_max_tokens, temperature=self.vote_temperature,
                                seed=1000 + index)
        parsed = json.loads(raw)
        letter = parsed.get("answer") if isinstance(parsed, dict) else None
        if letter not in letters:
            raise ValueError("Vote returned no valid letter")
        return {"index": index, "option_id": options[letters.index(letter)]["id"],
                "reasoning": str(parsed.get("reasoning", ""))[:600],
                "seconds": round(time.monotonic() - started, 3)}

    # Programs ---------------------------------------------------------------

    def _program(self, question, index, deadline):
        listing = "\n".join(f"- {option['text']}" for option in question["options"])
        base = ("Write a short Python program that solves the question below exactly. "
                f"{PROGRAM_RULES}\n\nQuestion: {question['text']}\nOptions:\n{listing}")
        schema = {"type": "object", "properties": {"code": {"type": "string"}},
                  "required": ["code"], "additionalProperties": False}
        started = time.monotonic()
        attempts = []
        prompt = base
        for attempt in range(self.program_retries + 1):
            if attempt and deadline - time.monotonic() < 2.0:
                break
            record = {"attempt": attempt}
            attempts.append(record)
            try:
                raw = self.llm.generate(prompt, timeout=deadline - time.monotonic(), format_schema=schema,
                                        max_tokens=self.program_max_tokens,
                                        temperature=self.program_temperature,
                                        seed=2000 + 10 * index + attempt)
                parsed = json.loads(raw)
                code = parsed.get("code") if isinstance(parsed, dict) else None
                if not isinstance(code, str) or not code.strip():
                    raise ValueError("Program response has no code")
            except ValueError as exc:  # Includes JSON cut off at the token limit.
                record.update(status="error", error=f"{type(exc).__name__}: {str(exc)[:200]}")
                prompt = base + "\n\nThe previous reply was not a complete JSON object. Write a shorter program."
                continue
            record["code"] = code[:4000]
            remaining = min(self.program_seconds, deadline - time.monotonic())
            if remaining <= 0.2:
                raise TimeoutError("No time remains to run the program")
            record.update(run_program(code, timeout=remaining))
            if record["status"] == "ok":
                break
            prompt = (base + "\n\nThis earlier program failed:\n" + code[:2000]
                      + "\nError: " + record.get("error", "") + "\nWrite a corrected program.")
        final = attempts[-1] if attempts else {"status": "error", "error": "No attempt fitted the budget"}
        result = {"index": index, "attempts": attempts, "status": final.get("status", "error"),
                  "code": final.get("code"), "answer": final.get("answer"), "error": final.get("error")}
        if result["status"] == "ok":
            result["option_id"], result["match"] = match_answer(question["options"], result["answer"])
        else:
            result["option_id"], result["match"] = None, "none"
        result["seconds"] = round(time.monotonic() - started, 3)
        return result

    # Prediction -------------------------------------------------------------

    def predict(self, question, *, timeout):
        started = time.monotonic()
        deadline = started + timeout
        decision = self._score(question, timeout)
        details = decision["strategy_details"]
        details["elephant_seconds"] = round(time.monotonic() - started, 3)
        details.update(ensemble_status="confident", answer_changed=False)
        if details["elephant_margin"] >= self.confident_margin:
            return decision

        budget_end = min(deadline - self.reserve_seconds, time.monotonic() + self.ensemble_seconds)
        if budget_end - time.monotonic() <= 0.5:
            details["ensemble_status"] = "budget"
            return decision
        weights = self.weights_for(question.get("category"))
        use_programs = (self.programs > 0 and weights["programs"] > 0
                        and question.get("category") in self.program_categories)
        vote_count = self.votes if weights["votes"] > 0 else 0
        tasks = {}
        permutations = 1 if question.get("category") in self.no_rotation_categories else self.permutations
        workers = (permutations - 1) + vote_count + (self.programs if use_programs else 0)
        rotations, votes, programs = [], [], []
        failures = []
        if workers:
            pool = ThreadPoolExecutor(max_workers=workers)
            try:
                remaining = budget_end - time.monotonic()
                for shift in range(1, permutations):
                    tasks[pool.submit(self._score_rotation, question, shift, remaining)] = ("rotation", shift)
                for index in range(vote_count):
                    tasks[pool.submit(self._vote, question, index, remaining)] = ("vote", index)
                for index in range(self.programs if use_programs else 0):
                    tasks[pool.submit(self._program, question, index, budget_end)] = ("program", index)
                done, _ = wait(tasks, timeout=max(0.0, budget_end - time.monotonic()) + 0.2)
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
            for future, (kind, index) in tasks.items():
                if future not in done:
                    failures.append({"kind": kind, "index": index, "status": "timeout"})
                    continue
                try:
                    result = future.result()
                except (TimeoutError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                    failures.append({"kind": kind, "index": index, "status": "failed",
                                     "error": f"{type(exc).__name__}: {str(exc)[:200]}"})
                    continue
                {"rotation": rotations, "vote": votes, "program": programs}[kind].append(result)

        option_ids = [option["id"] for option in question["options"]]
        combined = combine(option_ids, details["elephant_probabilities"],
                           [rotation["probabilities"] for rotation in rotations],
                           [vote["option_id"] for vote in votes],
                           program_evidence(programs),
                           weights=weights, smoothing=self.smoothing,
                           override_margin=self.override_margin)
        details.update(weights_used=weights,
            ensemble_status="pooled", ensemble_seconds=round(time.monotonic() - started, 3),
            rotations=sorted(rotations, key=lambda item: item["shift"]),
            votes=sorted(votes, key=lambda item: item["index"]),
            programs=sorted(programs, key=lambda item: item["index"]),
            component_failures=failures, **combined)
        choice = combined["ensemble_option_id"]
        details["answer_changed"] = choice != decision["option_id"]
        return {**decision, "option_id": choice}


def weights_for(weights, category_weights, category):
    """Default weights with any overrides for the question's category."""
    return {**weights, **category_weights.get(category, {})}


def combine(option_ids, elephant, rotations, votes, programs, *, weights, smoothing, override_margin):
    """Pool Elephant probabilities, sampled votes and program results over the option IDs."""
    keys = [str(option_id) for option_id in option_ids]
    tables = [elephant, *rotations]
    averaged = {key: sum(table[key] for table in tables) / len(tables) for key in keys}
    total = sum(averaged.values())
    averaged = {key: value / total for key, value in averaged.items()}
    baseline = int(max(keys, key=lambda key: averaged[key]))

    def shares(choices):
        count = len(choices)
        return {key: (sum(str(choice) == key for choice in choices) + smoothing)
                / (count + smoothing * len(keys)) for key in keys}

    scores = {key: weights["elephant"] * math.log(max(averaged[key], 1e-6)) for key in keys}
    for name, choices in (("votes", votes), ("programs", programs)):
        if choices:
            table = shares(choices)
            for key in keys:
                scores[key] += weights[name] * math.log(table[key])
    peak = max(scores.values())
    exponentials = {key: math.exp(score - peak) for key, score in scores.items()}
    norm = sum(exponentials.values())
    pooled = {key: value / norm for key, value in exponentials.items()}
    ranked = sorted(keys, key=lambda key: pooled[key], reverse=True)
    pooled_margin = pooled[ranked[0]] - pooled[ranked[1]] if len(ranked) > 1 else 1.0
    choice = int(ranked[0])
    guarded = choice != baseline and pooled_margin < override_margin
    return {"averaged_probabilities": averaged, "averaged_option_id": baseline,
            "pooled_probabilities": pooled, "pooled_margin": pooled_margin,
            "override_guarded": guarded,
            "ensemble_option_id": baseline if guarded else choice}


def run_program(code, *, timeout):
    """Run a generated program in the restricted worker and return its JSON result."""
    try:
        process = subprocess.run(
            [sys.executable, "-m", "mtq.program_worker"],
            input=json.dumps({"code": code, "cpu_seconds": max(1, math.ceil(timeout))}),
            capture_output=True, text=True, timeout=timeout, check=True)
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError("Program exceeded its time budget") from exc
    except subprocess.CalledProcessError as exc:
        return {"status": "error", "error": f"worker exited with {exc.returncode}"}
    return json.loads(process.stdout)


_NUMBER = re.compile(r"[-+−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?|[-+−]?\.\d+")
_FRACTION = re.compile(r"\\[dt]?frac\{([^{}]+)\}\{([^{}]+)\}")
_SQRT = re.compile(r"(\d*\.?\d*)\s*\*?\s*\\?sqrt\s*(?:\{([^{}]+)\}|\(([^()]+)\)|(\d+))")


def _option_numbers(text):
    """Extract the numbers shown in an option, with their displayed precision."""
    text = text.replace("−", "-").replace("$", "")
    text = _FRACTION.sub(lambda m: _ratio(m.group(1), m.group(2)), text)
    text = _SQRT.sub(_root, text)
    text = re.sub(r"(?<![\d.])(-?\d+)\s*/\s*(\d+)(?![\d.])", lambda m: _ratio(m.group(1), m.group(2)), text)
    numbers = []
    for match in _NUMBER.finditer(text):
        token = match.group(0).replace(",", "").replace("−", "-")
        decimals = len(token.split(".")[1].split("e")[0].split("E")[0]) if "." in token else None
        numbers.append((float(token), decimals))
    return numbers


def _ratio(numerator, denominator):
    try:
        return repr(float(numerator) / float(denominator))
    except (ValueError, ZeroDivisionError):
        return f"{numerator}/{denominator}"


def _root(match):
    coefficient = float(match.group(1)) if match.group(1) not in ("", ".") else 1.0
    radicand = match.group(2) or match.group(3) or match.group(4)
    try:
        return repr(coefficient * math.sqrt(float(radicand)))
    except ValueError:
        return match.group(0)


def _close(value, shown, decimals):
    if decimals is not None and decimals > 8:
        # Values converted from a fraction or root in the option text.
        return abs(value - shown) <= 1e-9 * max(1.0, abs(shown))
    if decimals is None:
        exact = abs(value - shown) <= 1e-9 * max(1.0, abs(shown))
        return exact or (shown != int(shown) and abs(value - shown) <= 1e-6 * max(1.0, abs(shown)))
    return abs(value - shown) <= 0.5 * 10 ** -decimals + 1e-12


def _symbolic_form(text):
    """Drop multiplication signs, spacing and LaTeX markup so equal expressions compare equal."""
    text = str(text).replace("**", "^").replace("−", "-").replace("\\cdot", "")
    return re.sub(r"[\s*$\\{}]", "", text).casefold()


def match_answer(options, answer):
    """Return (option_id, match kind) for a program answer, or (None, reason)."""
    if isinstance(answer, str):
        wanted = re.sub(r"\s+", " ", answer).strip().casefold()
        hits = [o["id"] for o in options if re.sub(r"\s+", " ", o["text"]).strip().casefold() == wanted]
        if len(hits) == 1:
            return hits[0], "text"
        # A computed expression written differently from the option, e.g. 5*k for 5k.
        wanted = _symbolic_form(answer)
        hits = [o["id"] for o in options if _symbolic_form(o["text"]) == wanted]
        if wanted and len(hits) == 1:
            return hits[0], "symbolic"
        try:
            answer = float(answer)
        except ValueError:
            return None, "no_text_match"
    values = answer if isinstance(answer, list) else [answer]
    if not values or not all(type(value) in (int, float) for value in values):
        return None, "unsupported"
    if len(values) == 1:
        exact = _matching_numeric_options(options, values[0])
        if len(exact) == 1:
            return exact[0], "numeric"
    shown = {o["id"]: _option_numbers(o["text"]) for o in options}
    candidates = {option_id: numbers for option_id, numbers in shown.items() if len(numbers) == len(values)}
    hits = [option_id for option_id, numbers in candidates.items()
            if all(_close(value, number, decimals) for value, (number, decimals) in zip(values, numbers))]
    if len(hits) == 1:
        return hits[0], "displayed_precision"
    # Rounded tables can leave the true value slightly off every option; accept the
    # nearest option only when it is much closer than the runner-up.
    distances = sorted((max(abs(value - number) / max(abs(number), 1e-9)
                            for value, (number, _) in zip(values, numbers)), option_id)
                       for option_id, numbers in candidates.items())
    if len(distances) >= 2 and distances[0][0] <= 0.01 and distances[1][0] >= 4 * max(distances[0][0], 1e-9):
        return distances[0][1], "nearest"
    if len(distances) == 1 and distances[0][0] <= 0.01:
        return distances[0][1], "nearest"
    return None, "no_numeric_match"
