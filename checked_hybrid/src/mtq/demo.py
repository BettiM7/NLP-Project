"""A quiz simulator backed by saved questions; never contacts the course server."""

from collections import defaultdict, deque
from copy import deepcopy
import time

from mtq.challenge import ChallengeError, ServedQuestion
from mtq.local_test import assess


class RecordedQuiz:
    def __init__(self, questions, *, clock=time.monotonic):
        self.clock = clock
        self.groups = defaultdict(deque)
        self.original = {}
        for q in questions:
            self.groups[q['category']].append(q)
            self.original[q['question_id']] = q

    def status(self):
        return {'open': True, 'round': {'name': 'OFFLINE DEMO', 'practice': True}, 'pending': None}

    def categories(self):
        return [{'id': name, 'remaining': len(items)} for name, items in sorted(self.groups.items())]

    def request_question(self, category, mode='text'):
        if mode != 'text':
            raise ValueError('Recorded demo currently contains text only')
        if not self.groups[category]:
            raise ChallengeError(410, {'code': 'category_exhausted'})
        row = self.groups[category].popleft()
        # Evidence is deliberately excluded from the question handed to the controller.
        question = {'id': row['question_id'], 'category': category, 'mode': 'text',
                    'text': row['text'], 'options': deepcopy(row['options'])}
        return ServedQuestion(question, self.clock() + 30., {'demo': True, 'remainingMs': 30000})

    def answer(self, served, option_id):
        if served.remaining(self.clock) <= 0:
            raise TimeoutError('Demo answer expired')
        return {'demo': True, 'recorded_outcome': assess(self.original[served.question['id']], option_id),
                'note': 'Simulated submission only; no real score or points.'}


def load_development(root):
    """Validate the frozen source hash and load development questions only."""
    import hashlib
    import json
    from mtq.local_test import load_questions
    manifest = json.loads((root / 'local_test/evaluation/splits.json').read_text())
    source = root / manifest['source']
    if hashlib.sha256(source.read_bytes()).hexdigest() != manifest['source_sha256']:
        raise ValueError('Recorded data changed; review/regenerate audit')
    adjudications = root / 'local_test/adjudications.json'
    if hashlib.sha256(adjudications.read_bytes()).hexdigest() != manifest['adjudications_sha256']:
        raise ValueError('Adjudications changed; review/regenerate audit')
    lookup = {(q['round_id'], q['question_id']): q for q in load_questions(source)}
    return [lookup[(key['round_id'], key['question_id'])] for key in manifest['development']]
