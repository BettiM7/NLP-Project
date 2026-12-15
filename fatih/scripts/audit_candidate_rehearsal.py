"""Audit recorded live scores and identify where the candidate made decisions."""
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics

from mtq.text_baseline_batch import CATEGORIES, metrics
from mtq.voice_pipeline import wav_info


def read(path):
    return json.loads(path.read_text())


def audit(path):
    report = read(path)
    if report['status'] not in {'complete', 'stopped'}:
        raise ValueError('The batch must finish or stop before a final audit')
    review = {}
    ids = set()
    for mode in ('text', 'voice'):
        batch = report[mode]
        rows = batch['results']
        events = [json.loads(line) for line in path.with_suffix(f'.{mode}.events.jsonl').read_text().splitlines()]
        served = {event['question']['id']: event['question'] for event in events
                  if event['event'] == 'served'}
        if ids & served.keys() or set(served) != {r['question_id'] for r in rows}:
            raise ValueError('Repeated or mismatched question IDs')
        ids.update(served)
        expected = Counter({category: report['per_mode_category'] for category in report['categories']})
        counts = Counter(row['category'] for row in rows)
        if counts - expected or (batch['stop_reason'] == 'schedule_complete' and counts != expected):
            raise ValueError('Uneven or incomplete schedule')
        if metrics(rows) != batch['summary'] or len(rows) != batch['question_posts_attempted']:
            raise ValueError('Question accounting mismatch')
        if not batch['initial_status']['round']['practice']:
            raise ValueError('Invalid round')
        pending = batch['final_status'].get('pending')

        details = []
        recordings_verified = 0
        for row in rows:
            question_id = row['question_id']
            question = served[question_id]
            prediction = row.get('prediction', {})
            outcome = row.get('server_outcome', {})
            if row['submitted'] and (
                str(outcome.get('questionId')) != str(question_id)
                or (outcome.get('outcome') == 'correct') != row['server_correct']
                or row['option_id'] != prediction['option_id']
            ):
                raise ValueError(f'Unexpected answer feedback for {question_id}')
            if mode == 'voice' and prediction:
                transcript = prediction['text_question']
                if [o['id'] for o in question['options']] != [o['id'] for o in transcript['options']]:
                    raise ValueError(f'Changed recording option IDs for {question_id}')
                manifest = read(Path(prediction['audio_archive']) / 'recordings.json')
                if set(manifest) != {'question', *(f'option_{i}' for i in range(4))}:
                    raise ValueError(f'Missing audio for {question_id}')
                for clip in manifest.values():
                    if any(clip[k] != v for k, v in wav_info(Path(clip['path']).read_bytes()).items()):
                        raise ValueError(f'Audio verification failed for {question_id}')
                    recordings_verified += 1
            trace = {event['phase']: event.get('result', {}) for event in prediction.get('trace', [])}
            draft = trace.get('draft', {}).get('option_id')
            check = trace.get('option_check', {}).get('option_id')
            details.append({
                'question_id': question_id, 'category': row['category'],
                'grade': outcome.get('outcome', 'error' if 'error' in row else 'abstained'),
                'points': outcome.get('points', 0),
                'server_ms': outcome.get('elapsedMs'),
                'solver_seconds': row.get('solver_seconds'),
                'option_id': row.get('option_id'),
                'known_correct_option_id': row.get('option_id') if row.get('server_correct') is True else None,
                'draft_option_id': draft, 'check_option_id': check,
                'check_changed': 'draft' in trace and 'option_check' in trace and draft != check,
                'retrieved': 'retrieval' in trace,
                'retrieval_changed': 'evidence_decision' in trace and check != prediction.get('option_id'),
                'verified_math': prediction.get('answer_source', '').startswith('verified_'),
                'optional_fallback': 'optional_evidence_failed' in trace,
                'redecoded': bool(prediction.get('text_question', {}).get('asr_quality', {}).get('replaced_clips')),
            })
        points = sum(item['points'] for item in details)
        delta = batch['final_status']['score']['total'] - batch['initial_status']['score']['total']
        if points != delta and batch['stop_reason'] == 'schedule_complete':
            raise ValueError(f'{mode} score differs from the sum of server points')
        by_category = {}
        for category in CATEGORIES:
            items = [item for item in details if item['category'] == category]
            by_category[category] = {
                'served': len(items), 'correct': sum(x['grade'] == 'correct' for x in items),
                'wrong': sum(x['grade'] == 'wrong' for x in items),
                'abstained': sum(x['grade'] == 'abstained' for x in items),
                'errors': sum(x['grade'] == 'error' for x in items),
                'points': sum(x['points'] for x in items),
            }
        response_times = [item['server_ms'] for item in details if item['server_ms'] is not None]
        review[mode] = {
            'summary': batch['summary'], 'points': points, 'by_category': by_category,
            'stop_reason': batch['stop_reason'],
            'server_score_delta': delta,
            'unattributed_points': delta - points,
            'pending_question_id_at_stop': pending.get('question', {}).get('id') if pending else None,
            'median_server_ms': statistics.median(response_times) if response_times else None,
            'max_server_ms': max(response_times, default=None),
            'recordings_verified': recordings_verified,
            'component_activations': {
                key: sum(item[key] for item in details)
                for key in ('check_changed', 'retrieved', 'retrieval_changed', 'verified_math',
                            'optional_fallback', 'redecoded')
            },
            'questions': details,
        }
    review['score_before'] = report['initial_status']['score']['total']
    review['score_after'] = report.get('final_status', report['voice']['final_status'])['score']['total']
    review['run_status'] = report['status']
    review['attributed_points'] = sum(review[m]['points'] for m in ('text', 'voice'))
    if report['status'] == 'complete' and review['score_after'] - review['score_before'] != review['attributed_points']:
        raise ValueError('Total score attribution mismatch')
    return review


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    args = parser.parse_args()
    review = audit(args.report)
    args.report.with_suffix('.audit.json').write_text(json.dumps(review, indent=2) + '\n')
    print(json.dumps({key: {k: v for k, v in value.items() if k != 'questions'}
                     if isinstance(value, dict) else value for key, value in review.items()}, indent=2))
