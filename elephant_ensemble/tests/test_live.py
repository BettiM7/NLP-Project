import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from mtq.live import run_live
from mtq.strategies import create_strategy


class LiveTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'trace.json'
        self.client = Mock(timeout=5)
        self.client.status.return_value = {'open': True, 'round': {'id': 2, 'practice': True}, 'pending': None}
        self.client.request_question.return_value = {'remainingMs': 30000, 'question': {'id': 5, 'mode': 'text', 'text': 'Question?', 'options': [{'id': 0, 'text': 'A'}, {'id': 1, 'text': 'B'}]}}
        self.client.answer.return_value = {'outcome': 'correct', 'points': 3}
        self.llm = Mock(model='local', think=False)
        self.llm.generate.return_value = '{"option_id": 1, "confidence": 0.9}'
        self.strategy = create_strategy(1, self.llm)

    def run_test(self, **kwargs):
        return run_live(self.client, self.strategy, category='entertainment', count=kwargs.pop('count', 1), round_id=2, practice=True, trace_path=self.path, **kwargs)

    def test_multiple_answers_and_trace(self):
        with patch('mtq.live.time.sleep'):
            report = self.run_test(count=2)
        self.assertEqual(report['stop_reason'], 'completed')
        self.assertEqual(self.client.answer.call_count, 2)
        self.assertEqual(json.loads(self.path.read_text())['questions'][0]['answer']['points'], 3)
        self.assertEqual(report['summary']['correct'], 2)
        self.assertEqual(report['summary']['assessed'], 2)
        self.assertEqual(report['summary']['accuracy_on_assessed'], 1.0)
        self.assertEqual(report['summary']['points'], 6)
        self.assertEqual(json.loads(self.path.read_text())['summary'], report['summary'])

    def test_pending_stops_before_request(self):
        self.client.status.return_value['pending'] = {'question': {}}
        self.assertEqual(self.run_test()['stop_reason'], 'question_pending; inspect status before restarting')
        self.client.request_question.assert_not_called()

    def test_cycles_all_topics_in_one_run_and_stops_on_uncertain_answer(self):
        topics = ['high_school_science', 'university_knowledge', 'science_nature',
                  'ancient_history', 'entertainment', 'philosophy_psychology']
        with patch('mtq.live.time.sleep'):
            report = run_live(self.client, self.strategy, category=topics, count=10,
                              round_id=2, practice=True, trace_path=self.path)
        self.assertEqual(report['requested_questions'], 60)
        self.assertEqual(report['summary']['questions_received'], 60)
        self.assertEqual([call.args[0] for call in self.client.request_question.call_args_list], topics * 10)
        self.assertEqual(report['categories'], topics)
        self.assertEqual(report['questions'][6]['requested_category'], topics[0])

        self.client.reset_mock()
        self.path = Path(self.temp.name) / 'uncertain.json'
        self.client.answer.side_effect = TimeoutError()
        report = run_live(self.client, self.strategy, category=topics, count=10,
                          round_id=2, practice=True, trace_path=self.path)
        self.assertEqual(self.client.request_question.call_count, 1)
        self.assertIn('uncertain', report['stop_reason'])

    def test_uncertain_submission_stops_without_retry(self):
        self.client.answer.side_effect = TimeoutError()
        report = self.run_test(count=2)
        self.assertEqual(report['questions'][0]['outcome'], 'answer_submission_uncertain')
        self.assertEqual(self.client.request_question.call_count, 1)
        self.assertEqual(self.client.answer.call_count, 1)
        self.assertEqual(report['summary']['uncertain_submissions'], 1)
        self.assertEqual(report['summary']['assessed'], 0)
        self.assertIsNone(report['summary']['accuracy_on_assessed'])

    def test_late_is_not_assessed(self):
        self.client.answer.return_value = {'outcome': 'late', 'points': 0}
        summary = self.run_test()['summary']
        self.assertEqual(summary['late'], 1)
        self.assertEqual(summary['assessed'], 0)
        self.assertIsNone(summary['accuracy_on_assessed'])

    def test_invalid_model_output_does_not_submit(self):
        self.llm.generate.return_value = '{"option_id": true, "confidence": 0.9}'
        self.assertEqual(self.run_test()['questions'][0]['outcome'], 'inference_or_validation_failed')
        self.client.answer.assert_not_called()

    def test_low_confidence_skips_and_stops(self):
        self.llm.generate.return_value = '{"option_id": 1, "confidence": 0.3}'
        report = self.run_test(count=2)
        self.assertEqual(report['summary']['skipped'], 1)
        self.assertEqual(report['questions'][0]['confidence'], 0.3)
        self.assertEqual(report['architecture'], 'single_call_confidence')
        self.assertEqual(self.client.request_question.call_count, 1)
        self.client.answer.assert_not_called()

    def test_baseline_submits_without_confidence(self):
        self.strategy = create_strategy(2, self.llm)
        self.llm.generate.return_value = '{"option_id": 1}'
        report = self.run_test(confidence_threshold=1)
        self.assertEqual(report['architecture'], 'single_call')
        self.assertIsNone(report['confidence_threshold'])
        self.assertIsNone(report['questions'][0]['confidence'])
        self.assertEqual(report['summary']['correct'], 1)
        self.client.answer.assert_called_once()
        schema = self.llm.generate.call_args.kwargs['format_schema']
        self.assertEqual(schema['required'], ['option_id'])

    def test_abstaining_strategy_stops_without_submitting_or_requesting_another_question(self):
        self.strategy = Mock(supports_abstention=True, supports_confidence=False)
        self.strategy.name = 'mock_abstaining_strategy'
        self.strategy.configuration.return_value = {}
        self.strategy.predict.return_value = {'option_id': None}
        report = self.run_test(count=2)
        self.assertEqual(report['questions'][0]['outcome'], 'abstained')
        self.assertEqual(report['summary']['skipped'], 1)
        self.client.request_question.assert_called_once()
        self.client.answer.assert_not_called()

    def test_invalid_confidence_is_not_submitted(self):
        for value in ('true', '-0.1', '1.1', 'NaN'):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as directory:
                self.path = Path(directory) / 'trace.json'
                self.llm.generate.return_value = '{"option_id": 1, "confidence": ' + value + '}'
                report = self.run_test()
                self.assertEqual(report['questions'][0]['outcome'], 'inference_or_validation_failed')
                self.client.answer.assert_not_called()

    def test_round_mismatch_stops(self):
        self.client.status.return_value['round']['id'] = 3
        self.assertEqual(self.run_test()['stop_reason'], 'round_closed_or_mismatch')
        self.client.request_question.assert_not_called()


if __name__ == '__main__':
    unittest.main()
