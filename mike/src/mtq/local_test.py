"""Run predictions against recorded rehearsal questions.

The answered dataset supplies a proposed correct option without a server outcome.
Such labels are treated as reference answers, not independently verified truth.
"""

import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .strategies.single import SingleCall
from .architecture_hash import architecture_sha256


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
            if key not in questions:
                questions[key] = {**row, "evidence": {}, "server_evidence": {}}
            question = questions[key]
            if question["text"] != row["text"]:
                raise ValueError(f"Line {line_number}: conflicting question text for {key}")
            if "answers" in row:
                _add_labelled_answers(question, row["answers"], options, line_number, key)
                continue
            reference = row.get("answer")
            server = row.get("live_answer")
            if server is None and reference and "elapsed_ms" in reference:
                server = reference
            for evidence_key, answer in (("evidence", reference), ("server_evidence", server)):
                if not answer or answer.get("outcome", "correct") not in {"correct", "wrong"}:
                    continue
                option_id = answer["option_id"]
                option_text = answer.get("option_text")
                if option_text is None:
                    option_text = options[option_id]
                if options.get(option_id) != option_text:
                    raise ValueError(f"Line {line_number}: answer does not match its option")
                outcome = answer.get("outcome", "correct")
                previous = question[evidence_key].get(option_text)
                if previous is not None and previous != outcome:
                    raise ValueError(f"Line {line_number}: conflicting answer evidence for {key}")
                question[evidence_key][option_text] = outcome
    return list(questions.values())


def _add_labelled_answers(question, answers, options, line_number, key):
    """Read a validation row: server outcomes count as server evidence, checked labels do not."""
    for answer in answers:
        if answer.get("source") not in {"server", "checked"} or answer.get("outcome") not in {"correct", "wrong"}:
            raise ValueError(f"Line {line_number}: unsupported answer label for {key}")
        option_text = answer["option_text"]
        if options.get(answer["option_id"]) != option_text:
            raise ValueError(f"Line {line_number}: answer does not match its option")
        keys = ("evidence", "server_evidence") if answer["source"] == "server" else ("evidence",)
        for evidence_key in keys:
            previous = question[evidence_key].get(option_text)
            if previous is not None and previous != answer["outcome"]:
                raise ValueError(f"Line {line_number}: conflicting answer evidence for {key}")
            question[evidence_key][option_text] = answer["outcome"]
        if answer["outcome"] == "correct" and answer.get("points") is not None:
            question["points"] = answer["points"]


def question_points(question, outcome):
    """Quiz points for an outcome: +1/3/5 when the difficulty is known, -1 when wrong."""
    if outcome == "wrong":
        return -1
    if outcome == "correct":
        return question.get("points")
    return 0


def assess(question: dict, choice: int, *, evidence_key: str = "evidence") -> str:
    """Return correct, wrong, or unknown from the selected answer evidence."""
    options = {o["id"]: o["text"] for o in question["options"]}
    if choice not in options:
        raise ValueError(f"Invalid option id: {choice}")
    evidence = question.get(evidence_key, {})
    outcome = evidence.get(options[choice])
    if outcome:
        return outcome
    if "correct" in evidence.values():
        return "wrong"
    return "unknown"


def _accuracy(outcomes):
    counts = Counter(outcomes)
    assessed = counts["correct"] + counts["wrong"]
    return {"correct": counts["correct"], "wrong": counts["wrong"], "unknown": counts["unknown"],
            "assessed": assessed, "accuracy_on_assessed": counts["correct"] / assessed if assessed else None}


def _points_summary(rows, field):
    values = [row.get(field) for row in rows]
    return {"points": sum(value for value in values if value is not None),
            "correct_without_points": sum(value is None for value in values)}


def run_local_test(client, questions: list[dict], limit: int | None = None, *, network_margin: float = 1.0, trace_path: str | Path | None = None, strategy=None, progress_callback=None) -> dict:
    """Evaluate recorded questions and optionally save an incremental JSON trace.

    Outcomes compare with supplied labels, not verified server answers. A timeout
    or request error ends the run so an overlapping inference is not started.
    """
    if limit is not None and limit < 1:
        raise ValueError("limit must be at least 1 or None for all questions")
    if network_margin < 0:
        raise ValueError("network_margin must not be negative")
    strategy = strategy if strategy is not None else SingleCall(client)
    supports_abstention = getattr(strategy, "supports_abstention", False) is True
    report = {
        "model": client.model,
        "think": client.think,
        "architecture": strategy.name,
        "architecture_sha256": architecture_sha256(strategy),
        "architecture_config": strategy.configuration(),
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
            "total_elapsed_seconds": round(sum(q["elapsed_seconds"] for q in report["questions"]), 3),
            **_points_summary(report["questions"], "points"),
        }
        if supports_abstention:
            report["summary"]["abstained"] = counts["abstained"]
        fallback_rows = [item for item in report["questions"]
                         if "fallback_status" in item.get("strategy_details", {})]
        if fallback_rows:
            report["summary"]["fallback"] = {
                "statuses": dict(Counter(item["strategy_details"]["fallback_status"] for item in fallback_rows)),
                "answers_changed": sum(item["strategy_details"]["answer_changed"] for item in fallback_rows),
                "corrected": sum(item.get("elephant_outcome") == "wrong" and item["outcome"] == "correct" for item in fallback_rows),
                "regressed": sum(item.get("elephant_outcome") == "correct" and item["outcome"] == "wrong" for item in fallback_rows),
            }
        rows = report["questions"]
        elephant_rows = [row for row in rows if "elephant_outcome" in row]
        if elephant_rows:
            baseline = _accuracy(row["elephant_outcome"] for row in elephant_rows)
            timings = [row["strategy_details"].get("elephant_seconds") for row in elephant_rows]
            if all(seconds is not None for seconds in timings):
                baseline["total_elapsed_seconds"] = round(sum(timings), 3)
            baseline.update(_points_summary(elephant_rows, "elephant_points"))
            report["summary"]["elephant_baseline"] = baseline
        if any("server_outcome" in row for row in rows):
            server = _accuracy(row["server_outcome"] for row in rows if "server_outcome" in row)
            if elephant_rows:
                server["elephant_baseline"] = _accuracy(row["elephant_server_outcome"] for row in elephant_rows
                                                        if "elephant_server_outcome" in row)
                transitions = Counter((row.get("elephant_server_outcome"), row.get("server_outcome"))
                                      for row in elephant_rows)
                server["corrected"] = transitions["wrong", "correct"]
                server["regressed"] = transitions["correct", "wrong"]
            report["summary"]["server_evidence"] = server
        if trace_path is not None:
            path = Path(trace_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    save_report()
    for question in questions[:limit]:
        options = question["options"]
        time_limit = question["time_limit_ms"] / 1000
        budget = min(30.0, time_limit) - network_margin
        if budget <= 0:
            raise ValueError("network margin must be smaller than the question time limit")
        started = time.monotonic()
        raw = None
        choice = None
        error = None
        retrieval_status = None
        retrieval_documents = None
        retrieval_details = {}
        strategy_details = {}
        try:
            prediction = strategy.predict(question, timeout=budget)
            raw = prediction.get("raw_response")
            if "strategy_details" in prediction:
                strategy_details["strategy_details"] = prediction["strategy_details"]
            retrieval_status = prediction.get("retrieval_status")
            retrieval_documents = prediction.get("retrieval_documents")
            retrieval_details = {key: prediction[key] for key in (
                'query_status', 'search_query', 'retrieval_titles', 'retrieval_error',
                'retrieval_seconds') if key in prediction}
            elapsed = time.monotonic() - started
            if elapsed >= budget:
                outcome, error = "timeout", "Response exceeded the inference budget."
            else:
                try:
                    choice = prediction["option_id"]
                    if choice is None and supports_abstention:
                        outcome = "abstained"
                    elif type(choice) is not int:
                        raise ValueError("option_id must be an integer")
                    else:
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
        except (ValueError, KeyError, TypeError) as exc:
            elapsed = time.monotonic() - started
            outcome, error = "invalid_response", f"Invalid model response: {exc}"
        except Exception as exc:
            elapsed = time.monotonic() - started
            outcome, error = "error", f"{type(exc).__name__}: {exc}"

        reference = [option for option in options if question["evidence"].get(option["text"]) == "correct"]
        report["questions"].append({
            "question_id": question["question_id"], "category": question["category"],
            "option_id": choice, "reference_option_id": reference[0]["id"] if len(reference) == 1 else None,
            "outcome": outcome, "correct": True if outcome == "correct" else False if outcome == "wrong" else None,
            "error": error, "elapsed_seconds": round(elapsed, 3),
            "time_limit_seconds": time_limit, "inference_budget_seconds": budget, "raw_response": raw,
            "retrieval_status": retrieval_status, "retrieval_documents": retrieval_documents,
            **retrieval_details,
            **strategy_details,
        })
        row = report["questions"][-1]
        row["points"] = question_points(question, outcome)
        if choice is not None:
            row["server_outcome"] = assess(question, choice, evidence_key="server_evidence")
        if "strategy_details" in strategy_details:
            details = strategy_details["strategy_details"]
            if "elephant_option_id" in details:
                elephant = details["elephant_option_id"]
                row["elephant_outcome"] = assess(question, elephant)
                row["elephant_points"] = question_points(question, row["elephant_outcome"])
                row["elephant_server_outcome"] = assess(question, elephant, evidence_key="server_evidence")
            if details.get("fallback_option_id") is not None:
                row["fallback_outcome"] = assess(question, details["fallback_option_id"])
        save_report()
        if progress_callback is not None:
            progress_callback(len(report["questions"]))
        if outcome in {"timeout", "error"}:
            break
    report["finished_at"] = datetime.now(timezone.utc).isoformat()
    save_report()
    return report
