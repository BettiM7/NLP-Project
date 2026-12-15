import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from mtq.challenge import ChallengeClient, ChallengeError
from mtq.competition import CATEGORIES, CompetitionBatch


class CompetitionTests(unittest.TestCase):
    def run_batch(self, *, practice=False, count=2, late=False, conflict=False):
        with tempfile.TemporaryDirectory() as folder:
            now = [0.]
            clock = lambda: now[0]

            def sleep(seconds):
                now[0] += seconds

            client = ChallengeClient(clock=clock, sleep=sleep)
            posts = []
            status = {'open': True, 'round': {'id': 42, 'practice': practice, 'status': 'open'},
                      'pending': None}
            answer = {'answer_allowed': True, 'option_id': 2}
            text = Mock()
            text.solve.return_value = answer
            voice = Mock()
            voice.solve_served.return_value = answer
            checkpoints = []

            def request(method, path, *, body=None, timeout=None):
                if method == 'GET':
                    return (status if path.endswith('status') else {
                        'categories': [{'id': category, 'remaining': count} for category in CATEGORIES]
                    })
                posts.append((path, body))
                if path == '/api/challenge/questions':
                    return {'question': {'id': len(posts), **body,
                            'options': [{'id': i} for i in range(4)]}, 'remainingMs': 25000}
                self.assertEqual(body, {'optionId': 2})
                if conflict:
                    status['pending'] = {'question': {'id': 99}}
                    raise ChallengeError(409, {'code': 'already_answered'})
                return {'questionId': int(path.split('/')[-2]),
                        'outcome': 'late' if late else 'correct', 'points': 3}

            client._request = request
            batch = CompetitionBatch(client, text, clock=clock, sleep=sleep,
                                     trace_path=Path(folder) / 'trace',
                                     team_delta_path=Path(folder) / 'team')
            run = lambda: batch.run(42, 1, 1, voice,
                                    checkpoint=lambda data: checkpoints.append(copy.deepcopy(data)))
            if practice or count < 2 or late or conflict:
                with self.assertRaises(RuntimeError):
                    run()
                self.assertEqual(checkpoints[-1]['status'], 'stopped')
                if conflict:
                    self.assertEqual(checkpoints[-1]['status_at_conflict']['pending']['question']['id'], 99)
                    self.assertEqual(checkpoints[-1]['results'][-1]['api_error']['code'], 'already_answered')
            else:
                report = run()
                self.assertEqual(report['status'], 'complete')
                self.assertEqual(report['summary']['correct'], 12)
                for category in CATEGORIES:
                    self.assertEqual(report['by_category'][category]['correct'], 2)
                self.assertEqual(text.solve.call_count, 6)
                self.assertEqual(voice.solve_served.call_count, 6)
            return posts

    def test_all_six_categories_in_both_modes(self):
        self.assertEqual(len(self.run_batch()), 24)

    def test_wrong_round_or_insufficient_pool_stops_before_posts(self):
        self.assertEqual(self.run_batch(practice=True), [])
        self.assertEqual(self.run_batch(count=1), [])

    def test_late_feedback_is_checkpointed_without_retry(self):
        self.assertEqual(len(self.run_batch(late=True)), 2)

    def test_shared_account_conflict_is_checkpointed_without_retry(self):
        self.assertEqual(len(self.run_batch(conflict=True)), 2)
