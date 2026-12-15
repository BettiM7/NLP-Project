import json
import subprocess
import unittest
from unittest.mock import Mock, patch

from mtq.strategies import create_strategy
from mtq.local_test import run_local_test


class WikipediaStrategyTests(unittest.TestCase):
    def setUp(self):
        self.llm = Mock(model='local', think=False)
        self.llm.generate.side_effect = ['{"query": "piano 88 keys"}', '{"option_id": 1}']
        self.strategy = create_strategy(3, self.llm)
        self.question = {'text': 'Which instrument has 88 keys?',
                         'options': [{'id': 0, 'text': 'Violin'}, {'id': 1, 'text': 'Piano'}]}

    @patch('mtq.strategies.wikipedia.subprocess.run')
    def test_retrieved_text_is_given_to_model(self, run):
        run.return_value.stdout = json.dumps([{'title': 'Piano', 'extract': 'A piano has 88 keys.'}])
        result = self.strategy.predict(self.question, timeout=20)
        self.assertEqual(result['option_id'], 1)
        self.assertEqual(result['retrieval_status'], 'retrieved')
        self.assertEqual(result['retrieval_documents'], 1)
        self.assertEqual(result['search_query'], 'piano 88 keys')
        self.assertEqual(json.loads(run.call_args.kwargs['input'])['query'], 'piano 88 keys')
        self.assertEqual(self.llm.generate.call_count, 2)
        self.assertFalse(self.strategy.supports_confidence)
        self.assertEqual(self.llm.generate.call_args.kwargs['format_schema']['required'], ['option_id'])
        self.assertIn('A piano has 88 keys.', self.llm.generate.call_args.args[0])
        self.assertLessEqual(run.call_args.kwargs['timeout'], 4)
        self.assertLessEqual(self.llm.generate.call_args.kwargs['timeout'], 20)

    @patch('mtq.strategies.wikipedia.subprocess.run', side_effect=subprocess.TimeoutExpired('worker', 2))
    def test_timeout_falls_back_to_model(self, run):
        result = self.strategy.predict(self.question, timeout=4)
        self.assertEqual(result['option_id'], 1)
        self.assertEqual(result['retrieval_status'], 'failed')
        self.assertIn('Reference material: []', self.llm.generate.call_args.args[0])
        self.assertLessEqual(run.call_args.kwargs['timeout'], 2)
        self.assertEqual(result['retrieval_error'], 'timeout')

    @patch('mtq.strategies.wikipedia.subprocess.run')
    def test_invalid_query_falls_back_to_question(self, run):
        self.llm.generate.side_effect = ['{}', '{"option_id": 1}']
        run.return_value.stdout = '[]'
        result = self.strategy.predict(self.question, timeout=20)
        self.assertEqual(result['query_status'], 'fallback')
        self.assertEqual(json.loads(run.call_args.kwargs['input'])['query'], self.question['text'])

    @patch('mtq.strategies.wikipedia.subprocess.run')
    def test_local_test_uses_retrieval_and_records_it(self, run):
        run.return_value.stdout = json.dumps([{'title': 'Piano', 'extract': 'A piano has 88 keys.'}])
        question = {**self.question, 'question_id': 1, 'category': 'test',
                    'time_limit_ms': 30000, 'evidence': {'Piano': 'correct'}}
        report = run_local_test(self.llm, [question], strategy=self.strategy)
        self.assertEqual(report['architecture'], 'wikipedia_rag')
        self.assertEqual(report['questions'][0]['retrieval_status'], 'retrieved')
        self.assertEqual(report['questions'][0]['outcome'], 'correct')
        self.assertIn('A piano has 88 keys.', self.llm.generate.call_args.args[0])


if __name__ == '__main__':
    unittest.main()
