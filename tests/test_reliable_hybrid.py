import unittest
from unittest.mock import Mock

from mtq.reliable_hybrid import ReliableHybridSolver


class ReliableHybridTests(unittest.TestCase):
    def setUp(self):
        self.question = {'text': 'Which?', 'options': [
            {'id': i, 'text': str(i)} for i in range(4)
        ]}
        self.base = Mock()
        self.draft = {'answer_allowed': True, 'option_id': 2}
        self.checked = dict(self.draft)
        self.base.last_trace = [
            {'phase': 'draft', 'result': self.draft},
            {'phase': 'option_check', 'result': self.checked},
        ]
        self.base.solve.side_effect = TimeoutError('Optional lookup timed out')

    def test_agreement_survives_optional_failure(self):
        answer = ReliableHybridSolver(self.base).solve(self.question)
        self.assertEqual(answer['option_id'], 2)
        self.assertEqual(answer['trace'][-1]['phase'], 'optional_evidence_failed')

    def test_disagreement_does_not_guess(self):
        self.draft['option_id'] = 1
        with self.assertRaises(TimeoutError):
            ReliableHybridSolver(self.base).solve(self.question)

    def test_deadline_still_applies(self):
        with self.assertRaises(TimeoutError):
            ReliableHybridSolver(self.base, clock=Mock(side_effect=[0, 30])).solve(
                self.question, 28.5
            )

    def test_failure_before_check_still_propagates(self):
        self.base.last_trace.pop()
        with self.assertRaises(TimeoutError):
            ReliableHybridSolver(self.base).solve(self.question)

    def test_healthy_answer_is_untouched(self):
        self.base.solve.side_effect = None
        self.base.solve.return_value = {'option_id': 1}
        self.assertIs(ReliableHybridSolver(self.base).solve(self.question),
                      self.base.solve.return_value)
