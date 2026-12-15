import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from mtq.local_test import run_local_test
from mtq.ollama import OllamaClient
from mtq.passages import build_index, search_passages
from mtq.strategies import create_strategy


class ExperimentalStrategyTests(unittest.TestCase):
    def setUp(self):
        self.question = {
            "question_id": 123,
            "category": "university_knowledge",
            "text": "Which mission was first to land people on the Moon?",
            "options": [{"id": 7, "text": "Apollo 10"}, {"id": 3, "text": "Apollo 11"}],
            "evidence": {"Apollo 11": "correct"},
            "time_limit_ms": 30000,
        }
        self.llm = Mock(model="test-model", think=False)
        self.baseline = '{"option_id": 7}'

    def test_verifier_overrides_only_after_concrete_check(self):
        self.llm.generate.side_effect = [self.baseline, '{"option_id": 3, "check": "Derived result."}']
        strategy = create_strategy(4, self.llm)
        row, = run_local_test(self.llm, [self.question], strategy=strategy)["questions"]
        self.assertEqual(row["outcome"], "correct")
        self.assertEqual(row["strategy_details"]["baseline_option_id"], 7)
        self.assertLessEqual(self.llm.generate.call_args.kwargs["timeout"], 5)

    def test_verifier_timeout_keeps_direct_answer(self):
        self.llm.generate.side_effect = [self.baseline, TimeoutError]
        prediction = create_strategy(4, self.llm).predict(self.question, timeout=29)
        self.assertEqual(prediction["option_id"], 7)
        self.assertEqual(prediction["strategy_details"]["verification_status"], "timeout")

    def test_7c_bounds_native_thinking_and_keeps_elephant_on_failure(self):
        llm = OllamaClient("test-reasoning", think=True)
        strategy = create_strategy("7c", llm, base_url="http://localhost:8000",
                                   reasoning_seconds=18, reasoning_max_tokens=1024)
        verdict = {"option_id": 3, "check": "Apollo 11 landed in July 1969.",
                   "baseline_rejection": "Apollo 10 tested the lunar module without landing."}
        complete = {"response": json.dumps(verdict), "thinking_present": True, "done_reason": "stop"}
        for reply, expected, status in (
            (complete, 3, "used"),
            ({"response": json.dumps({**verdict, "baseline_rejection": ""})}, 7, "inconclusive"),
            ({"response": '{"option_id":', "done_reason": "length"}, 7, "inconclusive"),
            ({"response": ""}, 7, "inconclusive"),
            (TimeoutError("generation timed out"), 7, "timeout"),
        ):
            with self.subTest(reply=reply):
                decision = {"option_id": 7, "strategy_details": {"elephant_option_id": 7}}
                with patch.object(strategy, "_score", return_value=decision), patch.object(
                    llm, "generate_with_metadata", side_effect=[reply],
                ) as generate:
                    result = strategy.predict(self.question, timeout=25)

                self.assertEqual(result["option_id"], expected)
                self.assertEqual(result["strategy_details"]["fallback_status"], status)
                generate.assert_called_once()
                self.assertLessEqual(generate.call_args.kwargs["timeout"], 18)
                self.assertEqual(generate.call_args.kwargs["max_tokens"], 1024)
        decision = {"option_id": 7, "strategy_details": {"elephant_option_id": 7}}
        with patch.object(strategy, "_score", return_value=decision), patch.object(
            llm, "generate_with_metadata", return_value=complete,
        ) as generate:
            strategy.predict(self.question, timeout=3)
        self.assertLess(generate.call_args.kwargs["timeout"], 2.75)

    def test_7c_exact_solver_and_other_categories_skip_ollama(self):
        llm = Mock(model="test-reasoning", think=True)
        strategy = create_strategy("7c", llm, base_url="http://localhost:8000")
        exact = {**self.question, "text": "Find the order of the quotient group (Z_12 x Z_18)/(<2, 3>)",
                 "options": [{"id": 7, "text": "6"}, {"id": 3, "text": "36"}]}
        for question, expected in ((exact, 3), ({**self.question, "category": "entertainment"}, 7)):
            decision = {"option_id": 7, "strategy_details": {"elephant_option_id": 7}}
            with patch.object(strategy, "_score", return_value=decision):
                self.assertEqual(strategy.predict(question, timeout=25)["option_id"], expected)
        llm.generate.assert_not_called()

    def test_7c_warmup_distinguishes_missing_thinking_from_a_missing_answer(self):
        llm = OllamaClient("test-reasoning", think=True)
        strategy = create_strategy("7c", llm, base_url="http://localhost:8000")
        verdict = {"option_id": 1, "check": "3, 6, 9 and 12 are divisible by 3.",
                   "baseline_rejection": "There are four multiples."}
        with patch.object(llm, "preload") as preload, patch.object(
            llm, "loaded_model", return_value={"size": 8 * 2**30, "size_vram": 4 * 2**30, "context_length": 2048},
        ):
            with patch.object(llm, "generate_with_metadata", return_value={
                "response": "```json\n" + json.dumps(verdict) + "\n```", "done_reason": "stop",
            }) as generate, self.assertWarnsRegex(UserWarning, "did not report thinking"):
                report = strategy.baseline.warmup()
            self.assertIn("4.00 of 8.00 GiB in VRAM", report["residency"])
            preload.assert_called_once_with(timeout=90)
            self.assertLessEqual(generate.call_args.kwargs["timeout"], 18)

            with patch.object(llm, "generate_with_metadata", return_value={
                "response": "", "thinking_present": True, "done_reason": "length", "eval_count": 1024,
            }), self.assertRaisesRegex(RuntimeError, "Increase REASONING_MAX_TOKENS"):
                strategy.baseline.warmup()

            timeout = TimeoutError("deadline")
            timeout.progress = {"thinking_chunks": 18, "response_chunks": 0}
            with patch.object(llm, "generate_with_metadata", side_effect=timeout):
                with self.assertWarnsRegex(UserWarning, "Replay can continue"):
                    report = strategy.baseline.warmup(allow_generation_timeout=True)
                self.assertEqual(report["verification_status"], "timeout")
                self.assertEqual(report["last_attempt"]["thinking_chunks"], 18)
                with self.assertRaisesRegex(RuntimeError, "thinking_chunks"):
                    strategy.baseline.warmup()

            preload.side_effect = TimeoutError("load exceeded the request budget")
            with patch.object(llm, "generate_with_metadata") as generate, self.assertRaisesRegex(
                RuntimeError, "could not preload.*4.00 of 8.00",
            ):
                strategy.baseline.warmup()
            generate.assert_not_called()

    def test_retrieval_requires_a_verbatim_quote(self):
        passage = "Apollo 11 was the first crewed mission to land on the Moon."
        self.question["category"] = "science_nature"
        with tempfile.TemporaryDirectory() as folder:
            corpus = Path(folder) / "wikipedia.jsonl"
            corpus.write_text(json.dumps({"title": "Apollo 11", "text": passage}) + "\n")
            index = Path(folder) / "wikipedia.sqlite3"
            build_index(corpus, index)
            strategy = create_strategy(6, self.llm, passage_index=index)
            for quote, choice in ((passage, 3), ("Fabricated line in the article.", 7)):
                with self.subTest(quote=quote):
                    self.llm.generate.side_effect = [
                        self.baseline, '{"entity": "Apollo", "relation": "Moon landing"}',
                        json.dumps({"option_id": 3, "passage": 0, "quote": quote}),
                    ]
                    prediction = strategy.predict(self.question, timeout=29)
                    self.assertEqual(prediction["option_id"], choice)
                    self.assertEqual(prediction["strategy_details"]["retrieval_titles"], ["Apollo 11"])
                    self.assertEqual(prediction["strategy_details"]["retrieval_passages"][0]["text"], passage)

    def test_passage_search_requires_entity_and_prioritizes_relation_matches(self):
        with tempfile.TemporaryDirectory() as folder:
            corpus = Path(folder) / "wikipedia.jsonl"
            index = Path(folder) / "wikipedia.sqlite3"
            corpus.write_text("\n".join(json.dumps({"title": title, "text": passage}) for title, passage in [
                ("Moon landing", "The first crewed lunar landing was a historic milestone."),
                ("Project Apollo overview", "An office coordinated procurement."),
                ("Lunar missions", "Project Apollo achieved the first crewed lunar landing."),
                ("Apollo history project", "An account of the first crewed lunar landing."),
            ]))
            build_index(corpus, index)
            results = search_passages(index, "Project Apollo", "first crewed lunar landing", timeout=1)
            self.assertEqual([doc["title"] for doc in results], ["Lunar missions", "Project Apollo overview"])

    @patch("mtq.strategies.elephant.has_cuda_gpu", return_value=False)
    def test_elephant_is_cuda_only(self, cuda):
        with self.assertRaisesRegex(RuntimeError, "Linux runtime"):
            create_strategy(5, None)

    @patch("mtq.strategies.elephant.has_cuda_gpu", return_value=True)
    @patch("mtq.strategies.elephant.subprocess.run")
    def test_elephant_scores_labels_and_maps_to_original_ids(self, run, cuda):
        run.return_value.stdout = json.dumps({"answers": {"quiz": {
            "choice": "B", "probabilities": {"A": 0.2, "B": 0.8},
        }}})
        strategy = create_strategy(5, None, model="elephant-4bit")
        prediction = strategy.predict(self.question, timeout=17)
        self.assertEqual(prediction["option_id"], 3)
        self.assertEqual(prediction["strategy_details"]["elephant_probabilities"], {"7": 0.2, "3": 0.8})
        request = json.loads(run.call_args.kwargs["input"])
        self.assertEqual(request["model"], "elephant-4bit")
        self.assertEqual(strategy.configuration()["model"], "elephant-4bit")
        self.assertEqual(request["questions"]["quiz"]["criteria"], {"A": "Apollo 10", "B": "Apollo 11"})
        self.assertEqual(run.call_args.kwargs["timeout"], 17)

    @patch("mtq.strategies.elephant.has_cuda_gpu", return_value=True)
    def test_elephant_cascade_routes_and_tracks_changes(self, cuda):
        strategy = create_strategy(5, self.llm, cascade=True, decision_margin=0.15)
        def decision(margin):
            return {"option_id": 7, "raw_response": "elephant", "strategy_details": {
                "elephant_option_id": 7, "elephant_margin": margin}}
        with patch.object(strategy, "_score", return_value=decision(0.7)):
            result = strategy.predict(self.question, timeout=29)
            self.assertEqual(result["option_id"], 7)
            self.llm.generate.assert_not_called()
        self.llm.generate.return_value = '{"option_id": 3}'
        with patch.object(strategy, "_score", return_value=decision(0.1)):
            report = run_local_test(self.llm, [self.question], strategy=strategy)
        row = report["questions"][0]
        self.assertEqual((row["elephant_outcome"], row["fallback_outcome"]), ("wrong", "correct"))
        self.assertTrue(row["strategy_details"]["answer_changed"])
        self.assertEqual(report["summary"]["fallback"]["corrected"], 1)

    @patch("mtq.strategies.elephant.has_cuda_gpu", return_value=True)
    def test_elephant_cascade_keeps_answer_when_fallback_fails(self, cuda):
        strategy = create_strategy(5, self.llm, cascade=True)
        self.llm.generate.side_effect = TimeoutError()
        with patch.object(strategy, "_score", return_value={"option_id": 7, "strategy_details": {
                "elephant_option_id": 7, "elephant_margin": 0.1}}):
            result = strategy.predict(self.question, timeout=29)
        self.assertEqual(result["option_id"], 7)
        self.assertEqual(result["strategy_details"]["fallback_status"], "timeout")
