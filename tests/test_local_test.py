import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from mtq.local_test import assess, load_questions, run_local_test


class LocalTestTests(unittest.TestCase):
    def test_notebook_passes_selected_architecture_to_local_runner(self):
        import ast

        notebook_path = Path(__file__).resolve().parents[1] / 'main.ipynb'
        notebook = json.loads(notebook_path.read_text())
        cells = [''.join(cell.get('source', [])) for cell in notebook['cells']]
        source = next(cell for cell in cells if 'report = run_local_test(' in cell)
        tree = ast.parse(source)
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Name) and node.func.id == 'run_local_test']
        self.assertEqual(len(calls), 1)
        self.assertTrue(any(kw.arg == 'strategy' and isinstance(kw.value, ast.Name)
                            and kw.value.id == 'local_strategy' for kw in calls[0].keywords))
        self.assertIn('create_strategy(ARCHITECTURE_ID, llm)', source)

    def test_selected_architecture_runs_and_is_recorded(self):
        question = {"question_id": 1, "category": "test", "text": "Q", "options": [{"id": 0, "text": "A"}], "evidence": {"A": "correct"}, "time_limit_ms": 30000}
        client = Mock(model="test-model", think=False)
        strategy = Mock(name="ignored")
        strategy.name = "custom_architecture"
        strategy.configuration.return_value = {"model": "test-model", "setting": 3}
        strategy.predict.return_value = {"option_id": 0, "raw_response": "answer",
                                         "retrieval_status": "retrieved", "retrieval_documents": 2}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.json"
            report = run_local_test(client, [question], strategy=strategy, trace_path=path)
            self.assertEqual(json.loads(path.read_text())["architecture"], "custom_architecture")
        self.assertEqual(report["architecture_config"]["setting"], 3)
        self.assertEqual(report["questions"][0]["outcome"], "correct")
        self.assertEqual(report["questions"][0]["retrieval_documents"], 2)
        strategy.predict.assert_called_once_with(question, timeout=29)
        client.generate.assert_not_called()

    def test_abstention_is_counted_and_replay_continues(self):
        question = {"question_id": 1, "category": "test", "text": "Q", "options": [{"id": 0, "text": "A"}],
                    "evidence": {"A": "correct"}, "time_limit_ms": 30000}
        strategy = Mock(supports_abstention=True)
        strategy.name = "mock_abstaining_strategy"
        strategy.configuration.return_value = {}
        strategy.predict.side_effect = [{"option_id": None}, {"option_id": 0}]
        report = run_local_test(Mock(), [question, {**question, "question_id": 2}], strategy=strategy)
        self.assertEqual([row["outcome"] for row in report["questions"]], ["abstained", "correct"])
        self.assertEqual(report["summary"]["abstained"], 1)

    def test_duplicate_rows_merge_evidence_and_wrong_is_not_an_answer_key(self):
        question = {"round_id": 2, "question_id": 1, "mode": "text", "category": "test", "text": "Question?", "time_limit_ms": 30000, "options": [{"id": 0, "text": "A"}, {"id": 1, "text": "B"}], "answer": None}
        answered = {**question, "answer": {"option_id": 0, "option_text": "A", "outcome": "wrong"}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "questions.jsonl"
            path.write_text(json.dumps(question) + "\n" + json.dumps(answered) + "\n")
            loaded = load_questions(path)
        self.assertEqual(len(loaded), 1)
        self.assertEqual(assess(loaded[0], 0), "wrong")
        self.assertEqual(assess(loaded[0], 1), "unknown")
        loaded[0]["evidence"]["B"] = "correct"
        self.assertEqual(assess(loaded[0], 1), "correct")

    def test_answered_file_label_is_reference_answer(self):
        row = {"round_id": 2, "question_id": 2, "mode": "text", "category": "test", "text": "Q", "time_limit_ms": 30000, "options": [{"id": 0, "text": "A"}, {"id": 1, "text": "B"}], "answer": {"option_id": 1, "option_text": "B"}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "questions.jsonl"
            path.write_text(json.dumps(row) + "\n")
            question = load_questions(path)[0]
        self.assertEqual(assess(question, 1), "correct")
        self.assertEqual(assess(question, 0), "wrong")

    def test_replay_reports_curated_and_server_grades_for_each_elephant_choice(self):
        base = {"round_id": 2, "mode": "text", "category": "test", "text": "Question?",
                "time_limit_ms": 30000, "options": [{"id": 0, "text": "A"}, {"id": 1, "text": "B"}],
                "answer": {"option_id": 1, "outcome": "correct", "source": "curated"}}
        rows = [
            {**base, "question_id": 1, "live_answer": {"option_id": 1, "outcome": "wrong"}},
            {**base, "question_id": 2, "live_answer": {"option_id": 0, "outcome": "correct"}},
            {**base, "question_id": 3, "live_answer": {"option_id": 0, "outcome": "wrong"}},
        ]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "questions.jsonl"
            path.write_text("\n".join(map(json.dumps, rows)))
            questions = load_questions(path)
        client = Mock(model="test-model", think=False)
        strategy = Mock(name="strategy")
        strategy.name = "test"
        strategy.configuration.return_value = {}
        strategy.predict.side_effect = [
            {"option_id": 1, "strategy_details": {"elephant_option_id": 1, "elephant_seconds": 0.6}},
            {"option_id": 1, "strategy_details": {"elephant_option_id": 0, "elephant_seconds": 0.7}},
            {"option_id": 1, "strategy_details": {"elephant_option_id": 0, "elephant_seconds": 0.6}},
        ]
        report = run_local_test(client, questions, strategy=strategy)
        self.assertEqual([(row["outcome"], row["server_outcome"]) for row in report["questions"]],
                         [("correct", "wrong"), ("correct", "wrong"), ("correct", "unknown")])
        self.assertEqual(report["summary"]["elephant_baseline"]["correct"], 1)
        self.assertEqual(report["summary"]["elephant_baseline"]["total_elapsed_seconds"], 1.9)
        self.assertEqual(report["summary"]["server_evidence"]["regressed"], 1)
        self.assertEqual(report["summary"]["server_evidence"]["assessed"], 2)

    def test_timeout_stops_run_and_reserves_network_margin(self):
        question = {"question_id": 1, "category": "test", "text": "Q", "options": [{"id": 0, "text": "A"}], "evidence": {}, "time_limit_ms": 30000}
        client = Mock(model="test-model", think=False)
        client.generate.side_effect = TimeoutError()
        results = run_local_test(client, [question, question], limit=2)
        self.assertEqual(len(results["questions"]), 1)
        self.assertEqual(results["questions"][0]["outcome"], "timeout")
        self.assertEqual(client.generate.call_args.kwargs["timeout"], 29)

    def test_trace_is_saved_with_summary_and_error_details(self):
        question = {"question_id": 12, "category": "test", "text": "Q", "options": [{"id": 0, "text": "A"}, {"id": 1, "text": "B"}], "evidence": {"B": "correct"}, "time_limit_ms": 30000}
        client = Mock(model="test-model", think=True)
        client.generate.return_value = '{"option_id": 0}'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.json"
            report = run_local_test(client, [question], trace_path=path)
            self.assertEqual(json.loads(path.read_text()), report)
        self.assertTrue(report["think"])
        self.assertEqual(report["questions"][0]["reference_option_id"], 1)
        self.assertIsNotNone(report["questions"][0]["error"])
        self.assertEqual(report["summary"]["wrong"], 1)
        self.assertEqual(report["summary"]["accuracy_on_assessed"], 0)

    def test_default_runs_all_questions(self):
        question = {"question_id": 1, "category": "test", "text": "Q", "options": [{"id": 0, "text": "A"}], "evidence": {"A": "correct"}, "time_limit_ms": 30000}
        client = Mock(model="test-model", think=False)
        client.generate.return_value = '{"option_id": 0}'
        report = run_local_test(client, [question] * 6)
        self.assertEqual(report["requested_questions"], 6)
        self.assertEqual(report["summary"]["total"], 6)
        schema = client.generate.call_args.kwargs["format_schema"]
        self.assertEqual(schema["properties"]["option_id"]["enum"], [0])
        self.assertFalse(schema["additionalProperties"])

    def test_runner_records_response_and_invalid_output(self):
        question = {"question_id": 1, "category": "test", "text": "Q", "options": [{"id": 0, "text": "A"}], "evidence": {"A": "correct"}, "time_limit_ms": 30000}
        client = Mock(model="test-model", think=False)
        client.generate.side_effect = ['{"option_id": 0}', 'not json']
        results = run_local_test(client, [question, question], limit=2)
        self.assertEqual([r["outcome"] for r in results["questions"]], ["correct", "invalid_response"])
        self.assertEqual(results["questions"][0]["time_limit_seconds"], 30)


if __name__ == "__main__":
    unittest.main()
