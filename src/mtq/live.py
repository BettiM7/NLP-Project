"""Explicit, sequential live quiz runs with a durable local trace."""

import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from .architecture_hash import architecture_sha256

def run_live(client, strategy, *, category: str | list[str], count: int, round_id: int,
             practice: bool, trace_path: str | Path, margin: float = 2.0,
             confidence_threshold: float = 0.8) -> dict:
    """Play count questions per category, cycling topics in a specified round.

    The caller logs in and warms the model before invoking this function. A
    failed or timed-out answer is not retried; inspect status and the trace.
    """
    categories = [category] if isinstance(category, str) else category
    if (not isinstance(categories, list) or not categories
            or any(not isinstance(item, str) or not item.strip() for item in categories)
            or len(set(categories)) != len(categories)
            or type(count) is not int or count < 1):
        raise ValueError("Specify a category and a positive question count")
    if type(round_id) is not int or type(practice) is not bool:
        raise ValueError("Specify an integer round ID and a boolean practice flag")
    if margin <= 0:
        raise ValueError("margin must be positive")
    if (type(confidence_threshold) not in (int, float) or
            not math.isfinite(confidence_threshold) or not 0 <= confidence_threshold <= 1):
        raise ValueError('confidence_threshold must be between 0 and 1')
    path = Path(trace_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents overwriting an earlier run.
    with path.open('x', encoding='utf-8'):
        pass
    report = {"started_at": datetime.now(timezone.utc).isoformat(), "round_id": round_id,
              "practice": practice, "category": categories[0] if len(categories) == 1 else None,
              "categories": categories, "questions_per_category": count, "architecture": strategy.name,
              "architecture_sha256": architecture_sha256(strategy),
              "architecture_config": strategy.configuration(),
              "confidence_threshold": confidence_threshold if strategy.supports_confidence else None,
              "requested_questions": count * len(categories), "questions": [],
              "stop_reason": None}

    def save():
        entries = report['questions']
        answers = [entry['answer'] for entry in entries if isinstance(entry.get('answer'), dict)]
        correct = sum(answer.get('outcome') == 'correct' for answer in answers)
        wrong = sum(answer.get('outcome') == 'wrong' for answer in answers)
        assessed = correct + wrong
        report['summary'] = {
            'questions_received': len(entries),
            'answer_responses_received': len(answers),
            'correct': correct,
            'wrong': wrong,
            'late': sum(answer.get('outcome') == 'late' for answer in answers),
            'skipped': sum(entry.get('outcome') == 'skipped_low_confidence' for entry in entries),
            'assessed': assessed,
            'accuracy_on_assessed': correct / assessed if assessed else None,
            'uncertain_submissions': sum(entry.get('outcome') in
                                         {'answer_submission_started', 'answer_submission_uncertain'}
                                         for entry in entries),
            'points': sum(answer.get('points', 0) for answer in answers
                          if type(answer.get('points', 0)) in (int, float)),
        }
        temporary = path.with_name(path.name + '.tmp')
        with temporary.open('w', encoding='utf-8') as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)

    def stop(reason):
        report['stop_reason'] = reason
        report['finished_at'] = datetime.now(timezone.utc).isoformat()
        save()
        return report

    save()
    last_request = None
    for question_index in range(count * len(categories)):
        selected_category = categories[question_index % len(categories)]
        try:
            status = client.status()
        except Exception:
            return stop('status_failed; inspect the server before restarting')
        current = status.get('round') or {}
        if not status.get('open') or current.get('id') != round_id or current.get('practice') is not practice:
            return stop('round_closed_or_mismatch')
        if status.get('pending'):
            return stop('question_pending; inspect status before restarting')
        if last_request is not None:
            time.sleep(max(0, 1.1 - (time.monotonic() - last_request)))
        request_started = time.monotonic()
        last_request = request_started
        try:
            served = client.request_question(selected_category)
        except Exception:
            return stop('question_request_failed_or_uncertain; inspect status before restarting')
        entry = {'served': served, 'requested_category': selected_category,
                 'model_response': None, 'option_id': None, 'confidence': None,
                 'answer': None, 'outcome': 'served'}
        report['questions'].append(entry)
        save()
        try:
            question = served['question']
            options = question['options']
            ids = [o['id'] for o in options]
            if (question.get('mode', 'text') != 'text' or not ids or
                    any(type(i) is not int for i in ids)):
                raise ValueError('Invalid text question')
            # Starting at request initiation conservatively includes the outbound trip.
            deadline = request_started + served['remainingMs'] / 1000
            budget = deadline - time.monotonic() - margin
            if budget <= 0:
                raise TimeoutError('No inference time remains')
            started = time.monotonic()
            prediction = strategy.predict(question, timeout=budget)
            entry['inference_seconds'] = round(time.monotonic() - started, 3)
            entry['model_response'] = prediction.get('raw_response')
            if 'strategy_details' in prediction:
                entry['strategy_details'] = prediction['strategy_details']
            if 'retrieval_status' in prediction:
                entry['retrieval_status'] = prediction['retrieval_status']
                entry['retrieval_documents'] = prediction.get('retrieval_documents')
                for key in ('query_status', 'search_query', 'retrieval_titles',
                            'retrieval_error', 'retrieval_seconds'):
                    if key in prediction:
                        entry[key] = prediction[key]
            choice = prediction['option_id']
            if type(choice) is not int or choice not in ids:
                raise ValueError('Invalid strategy choice')
            entry['option_id'] = choice
            if strategy.supports_confidence:
                confidence = prediction['confidence']
                if (type(confidence) not in (int, float) or not math.isfinite(confidence) or
                        not 0 <= confidence <= 1):
                    raise ValueError('Invalid strategy confidence')
                entry['confidence'] = confidence
                if confidence < confidence_threshold:
                    entry['outcome'] = 'skipped_low_confidence'
                    save()
                    return stop('low_confidence; allow the question to expire before restarting')
            entry['outcome'] = 'answer_prepared'
            save()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError('No submission time remains')
        except Exception as exc:
            entry['outcome'] = 'inference_or_validation_failed'
            entry['error_type'] = type(exc).__name__
            save()
            return stop('question_unanswered; allow it to expire before restarting')
        try:
            # Persist the attempt before sending, including in case the response is lost.
            entry['outcome'] = 'answer_submission_started'
            save()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                entry['outcome'] = 'deadline_elapsed_before_submission'
                save()
                return stop('question_unanswered; allow it to expire before restarting')
            entry['answer'] = client.answer(question['id'], entry['option_id'],
                                            timeout=min(client.timeout, remaining))
            entry['outcome'] = entry['answer'].get('outcome', 'unknown')
            save()
        except Exception as exc:
            entry['outcome'] = 'answer_submission_uncertain'
            entry['error_type'] = type(exc).__name__
            save()
            return stop('answer_submission_uncertain; inspect status before restarting')
    return stop('completed')
