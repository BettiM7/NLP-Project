"""Evaluate recorded questions using explicit recorded correct/wrong outcomes.

Proposed answers without an outcome never become ground truth automatically.
"""

import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from mtq.solving import answer_schema, build_prompt, validate_choice


def load_questions(path: str | Path) -> list[dict]:
    questions = {}
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("mode") != "text":
                raise ValueError(f"Line {line_number}: only text questions are supported")
            key = (row["round_id"], row["question_id"])
            options = {option["id"]: option["text"] for option in row["options"]}
            if len(row['options']) != 4 or set(options) != {0, 1, 2, 3} or len(set(options.values())) != 4:
                raise ValueError(f'Line {line_number}: expected four distinct options with ids 0-3')
            if key not in questions:
                questions[key] = {**row, "evidence": {}}
            question = questions[key]
            if question["text"] != row["text"]:
                raise ValueError(f"Line {line_number}: conflicting question text for {key}")
            if {o['text'] for o in question['options']} != set(options.values()):
                raise ValueError(f'Line {line_number}: conflicting option texts for {key}')
            answer = row.get("answer")
            if answer and answer.get("outcome") in {"correct", "wrong"}:
                option_id = answer["option_id"]
                option_text = answer.get("option_text")
                if option_text is None:
                    option_text = options[option_id]
                if options.get(option_id) != option_text:
                    raise ValueError(f"Line {line_number}: answer does not match its option")
                outcome = answer["outcome"]
                previous = question["evidence"].get(option_text)
                if previous is not None and previous != outcome:
                    raise ValueError(f"Line {line_number}: conflicting answer evidence for {key}")
                question["evidence"][option_text] = outcome
                if list(question['evidence'].values()).count('correct') > 1:
                    raise ValueError(f'Line {line_number}: multiple recorded correct options for {key}')
                if list(question['evidence'].values()).count('wrong') == 4:
                    raise ValueError(f'Line {line_number}: all four options recorded wrong for {key}')
    return list(questions.values())


def assess(question: dict, choice: int) -> str:
    """Return correct, wrong, or unknown based only on recorded outcomes."""
    options = {o["id"]: o["text"] for o in question["options"]}
    if choice not in options:
        raise ValueError(f"Invalid option id: {choice}")
    evidence = question["evidence"]
    outcome = evidence.get(options[choice])
    if outcome:
        return outcome
    if "correct" in evidence.values():
        return "wrong"
    return "unknown"


def run_local_test(client, questions: list[dict], limit: int | None = None, *, network_margin: float = 1.0, trace_path: str | Path | None = None) -> dict:
    """Evaluate recorded questions and optionally save an incremental JSON trace.

    Outcomes compare with explicit recorded outcomes. A timeout
    or request error ends the run so an overlapping inference is not started.
    """
    if limit is not None and limit < 1:
        raise ValueError("limit must be at least 1 or None for all questions")
    if network_margin < 0:
        raise ValueError("network_margin must not be negative")
    report = {
            "model": client.model,
        "think": client.think,
        "generation_options": getattr(client, 'options', {}),
        "label_policy": 'explicit_recorded_outcomes_only',
        "started_at": datetime.now(timezone.utc).isoformat(),
        "network_margin_seconds": network_margin,
        "requested_questions": len(questions) if limit is None else min(limit, len(questions)),
        "questions": [],
        "summary": {},
    }

    def save_report():
        counts = Counter(item["outcome"] for item in report["questions"])
        assessed = counts["correct"] + counts["wrong"]
        report["summary"] = {
            "total": len(report["questions"]),
            "correct": counts["correct"], "wrong": counts["wrong"],
            "unknown": counts["unknown"], "invalid_response": counts["invalid_response"],
            "timeout": counts["timeout"], "error": counts["error"],
            "assessed": assessed,
            "accuracy_on_assessed": counts["correct"] / assessed if assessed else None,
            "assessment_coverage": assessed / len(report['questions']) if report['questions'] else None,
            "correct_fraction_of_attempts": counts['correct'] / len(report['questions']) if report['questions'] else None,
            "total_elapsed_seconds": round(sum(q["elapsed_seconds"] for q in report["questions"]), 3),
        }
        if trace_path is not None:
            path = Path(trace_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    save_report()
    for question in questions[:limit]:
        options = question["options"]
        prompt = build_prompt(question)
        time_limit = question["time_limit_ms"] / 1000
        budget = min(30.0, time_limit) - network_margin
        if budget <= 0:
            raise ValueError("network margin must be smaller than the question time limit")
        schema = answer_schema(question)
        started = time.monotonic()
        raw = None
        choice = None
        error = None
        try:
            raw = client.generate(prompt, timeout=budget, format_schema=schema)
            elapsed = time.monotonic() - started
            if elapsed >= budget:
                outcome, error = "timeout", "Response exceeded the inference budget."
            else:
                try:
                    choice = validate_choice(raw, question)
                    outcome = assess(question, choice)
                    if outcome == "wrong":
                        error = "Selected option differs from the reference or is recorded as wrong."
                    elif outcome == "unknown":
                        error = "Recorded evidence does not establish whether this option is correct."
                except (ValueError, KeyError, TypeError) as exc:
                    choice, outcome = None, "invalid_response"
                    error = f"Invalid model response: {exc}"
        except TimeoutError as exc:
            elapsed = time.monotonic() - started
            outcome, error = "timeout", str(exc) or "Inference exceeded the time budget."
        except Exception as exc:
            elapsed = time.monotonic() - started
            outcome, error = "error", f"{type(exc).__name__}: {exc}"

        reference = [option for option in options if question["evidence"].get(option["text"]) == "correct"]
        report["questions"].append({
            "question_id": question["question_id"], "category": question["category"],
            "prompt": prompt, "format_schema": schema,
            "generation_metadata": getattr(client, 'last_metadata', {}),
            "option_id": choice, "reference_option_id": reference[0]["id"] if len(reference) == 1 else None,
            "outcome": outcome, "correct": True if outcome == "correct" else False if outcome == "wrong" else None,
            "error": error, "elapsed_seconds": round(elapsed, 3),
            "time_limit_seconds": time_limit, "inference_budget_seconds": budget, "raw_response": raw,
        })
        save_report()
        if outcome in {"timeout", "error"}:
            break
    report["finished_at"] = datetime.now(timezone.utc).isoformat()
    save_report()
    return report
