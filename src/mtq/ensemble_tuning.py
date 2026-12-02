"""Re-score an architecture 8 trace with other pooling settings, without model calls.

Every uncertain question in an ``elephant_ensemble`` trace records Elephant's
probabilities for each rotation, the sampled votes and the matched program
results. This module replays the pooling step over a grid of settings and
scores each setting against the validation labels.

A confident margin can only be raised above the value used for the run: rows
that were answered as confident have no recorded ensemble components.
"""

import itertools
import json
from pathlib import Path

from .local_test import assess, question_points
from .strategies.ensemble import combine, match_answer, program_evidence, weights_for


def _decide(row, question, *, weights, smoothing, override_margin, confident_margin,
            category_weights=None, no_rotation_categories=()):
    details = row["strategy_details"]
    if details.get("ensemble_status") != "pooled" or details["elephant_margin"] >= confident_margin:
        return details["elephant_option_id"]
    weights = weights_for(weights, category_weights or {}, row.get("category"))
    option_ids = [option["id"] for option in question["options"]]
    return combine(option_ids, details["elephant_probabilities"],
                   [] if row.get("category") in no_rotation_categories
                   else [rotation["probabilities"] for rotation in details.get("rotations", [])],
                   [vote["option_id"] for vote in details.get("votes", [])],
                   program_evidence([_rematch(program, question) for program in details.get("programs", [])]),
                   weights=weights, smoothing=smoothing,
                   override_margin=override_margin)["ensemble_option_id"]


def _rematch(program, question):
    """Match a recorded program answer with the current matching rules."""
    if program.get("status") != "ok" or "answer" not in program:
        return program
    option_id, match = match_answer(question["options"], program["answer"])
    return {**program, "option_id": option_id, "match": match}


def rescore(report, questions, **settings):
    """Return accuracy and points for one pooling setting.

    ``category_weights`` overrides weights per category, e.g. {"entertainment": {"votes": 0}}.
    ``no_rotation_categories`` drops recorded rotations for those categories.
    Recorded program answers are matched again with the current rules, and count only when
    a computed value or expression matched an option, as in the strategy.
    A component with zero weight drops out, so votes recorded in an older run can be ignored.
    """
    by_id = {question["question_id"]: question for question in questions}
    correct = wrong = points = 0
    for row in report["questions"]:
        details = row.get("strategy_details") or {}
        question = by_id.get(row["question_id"])
        if question is None or "elephant_option_id" not in details:
            continue
        outcome = assess(question, _decide(row, question, **settings))
        correct += outcome == "correct"
        wrong += outcome == "wrong"
        points += question_points(question, outcome) or 0
    assessed = correct + wrong
    return {"correct": correct, "wrong": wrong, "points": points,
            "accuracy_on_assessed": correct / assessed if assessed else None}


def grid_search(report, questions, *, vote_weights=(0, 0.25, 0.5, 0.75, 1.0),
                program_weights=(0, 0.5, 1.0, 1.5, 2.0), override_margins=(0, 0.05, 0.1, 0.2, 0.3),
                confident_margins=None, smoothing=0.5, elephant_weight=1.0, category_weights=None,
                no_rotation_categories=None):
    """Score every combination and return the results, best points first."""
    used = report["architecture_config"]["confident_margin"]
    confident_margins = confident_margins or (used,)
    if category_weights is None:
        category_weights = report["architecture_config"].get("category_weights", {})
    if no_rotation_categories is None:
        no_rotation_categories = tuple(report["architecture_config"].get("no_rotation_categories", ()))
    if any(margin < used for margin in confident_margins):
        raise ValueError(f"Confident margins below the run's {used} have no recorded components")
    results = []
    for votes, programs, override, confident in itertools.product(
            vote_weights, program_weights, override_margins, confident_margins):
        weights = {"elephant": elephant_weight, "votes": votes, "programs": programs}
        score = rescore(report, questions, weights=weights, smoothing=smoothing,
                        override_margin=override, confident_margin=confident,
                        category_weights=category_weights,
                        no_rotation_categories=no_rotation_categories)
        results.append({"weights": weights, "category_weights": category_weights,
                        "override_margin": override,
                        "confident_margin": confident, **score})
    results.sort(key=lambda item: (item["points"], item["correct"]), reverse=True)
    return results


def load_report(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
