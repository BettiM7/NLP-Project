"""Play a balanced Rehearsal schedule and record the starting pool counts."""
import argparse
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import re

from dotenv import load_dotenv

from mtq.challenge import ChallengeClient, ChallengeError
from mtq.checked_hybrid import CheckedHybridSolver
from mtq.reliable_hybrid import ReliableHybridSolver
from mtq.robust_speech import RobustWhisperTranscriber
from mtq.speech import WhisperTranscriber
from mtq.text_baseline_batch import CATEGORIES, metrics
from mtq.typed_practice import TypedPracticeBatch
from mtq.voice_profile_v4 import build_voice_profile
from scripts.checked_hybrid_experiment import ROOT, save, setup


def run_batch(client, text, voice, categories, output, *, per_mode=5, include_nonempty=False):
    controller = TypedPracticeBatch(client, text, trace_path=output.with_suffix('.events.jsonl'),
                                    team_delta_path=output.with_suffix('.team.jsonl'))

    def status():
        return controller.call('GET', '/api/challenge/status')[0]

    initial = status()
    round_id = controller.check_status(initial)
    catalog, _ = controller.call('GET', '/api/challenge/categories')
    pools = {item['id']: item['remaining'] for item in catalog['categories']}
    if not include_nonempty and any(pools.get(category) != 0 for category in categories):
        raise ValueError('This run only measures categories explicitly reporting zero remaining')
    rows = []
    report = {'status': 'running', 'initial_status': initial, 'results': rows,
              'scope': 'Rehearsal only, with possible repeat exposure',
              'remaining_before': pools, 'per_mode_category': per_mode,
              'categories': categories, 'closed_categories': [], 'attempted': 0}
    save(output, report)
    seen = set()
    in_flight = None
    try:
        for index in range(2 * per_mode):
            mode = 'text' if index % 2 == 0 else 'voice'
            for category in categories:
                if category in report['closed_categories']:
                    continue
                in_flight = None
                controller.check_status(status(), round_id)
                slot = {'mode': mode, 'category': category}
                report['attempted'] += 1
                save(output, report)
                try:
                    envelope, started = controller.call('POST', '/api/challenge/questions', body=slot)
                except ChallengeError as error:
                    if error.status != 410 or error.code != 'category_exhausted':
                        raise
                    report['closed_categories'].append(category)
                    save(output, report)
                    continue
                served = client._served(envelope, started)
                question = served.question
                qid = str(question['id'])
                row = {**slot, 'question_id': question['id'], 'submitted': False}
                in_flight = row
                rows.append(row)
                controller.log({'event': 'served', 'question': question}, team=True)
                save(output, report)
                if (qid in seen or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', qid)
                        or any(question.get(k, 'text' if k == 'mode' else None) != v for k, v in slot.items())):
                    raise RuntimeError('Unexpected or repeated question ID in this batch')
                seen.add(qid)
                budget = min(28.5, served.remaining() - 1.5)
                if mode == 'text' and budget <= 0:
                    raise TimeoutError('No safe inference budget')
                result = (voice.solve_served(client, served) if mode == 'voice'
                          else text.solve(question, budget))
                row['prediction'] = result
                if result.get('status') == 'invalid':
                    raise RuntimeError('Invalid solver output')
                if not result.get('answer_allowed'):
                    row['abstained'] = True
                    save(output, report)
                    controller.sleep(served.remaining() + .35)
                    controller.check_status(status(), round_id)
                else:
                    answer = result['option_id']
                    if type(answer) is not int or answer not in {item['id'] for item in question['options']}:
                        raise ValueError('Invalid mapped option')
                    feedback, _ = controller.call('POST', f'/api/challenge/questions/{qid}/answer',
                                                  body={'optionId': answer}, deadline=served.deadline)
                    row.update(option_id=answer, submitted=True, server_outcome=feedback)
                    if str(feedback.get('questionId')) != qid or feedback.get('outcome') not in {'correct', 'wrong'}:
                        raise RuntimeError('Unexpected server feedback')
                    row['server_correct'] = feedback['outcome'] == 'correct'
                controller.log({'event': 'result', **row}, team=True)
                save(output, report)
                print(f"{len(rows)} {category} {mode}: {row.get('server_outcome', {}).get('outcome', 'abstained')}", flush=True)
                in_flight = None
        report['final_status'] = status()
        controller.check_status(report['final_status'], round_id)
        report['status'] = 'complete'
    except Exception as error:
        if in_flight is not None:
            in_flight['error'] = type(error).__name__
        report.update(status='stopped', error=str(error))
        try:
            report['final_status'] = status()
        except Exception as status_error:
            report['status_lookup_error'] = type(status_error).__name__
        raise
    finally:
        report['summary'] = metrics(rows)
        save(output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--categories', nargs='+', choices=CATEGORIES, required=True)
    parser.add_argument('--per-mode-category', type=int, default=5, choices=range(1, 11))
    parser.add_argument('--include-nonempty', action='store_true')
    args = parser.parse_args()
    if len(set(args.categories)) != len(args.categories):
        raise ValueError('Categories must be unique')
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        lock = stack.enter_context((ROOT / 'local_test_results/quiz.lock').open('a'))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if output.exists():
            raise FileExistsError(output)
        guard = stack.enter_context(output.with_suffix('.guard').open('x'))
        guard.write('Balanced Rehearsal batch\n')
        load_dotenv(ROOT / '.env')
        client = ChallengeClient()
        stack.callback(client.close)
        client.login(os.getenv('MTQ_USERNAME'), os.getenv('MTQ_PASSWORD'))
        TypedPracticeBatch.check_status(client.status())
        model, retriever = setup()
        solver = ReliableHybridSolver(CheckedHybridSolver(model, retriever))
        weights = ROOT / 'local_models/whisper-small-en'
        primary = stack.enter_context(WhisperTranscriber(weights))
        secondary = stack.enter_context(RobustWhisperTranscriber(weights))
        voice = build_voice_profile(primary, secondary, solver, output.with_suffix('.audio'))
        run_batch(client, solver, voice, args.categories, output,
                  per_mode=args.per_mode_category, include_nonempty=args.include_nonempty)


if __name__ == '__main__':
    main()
