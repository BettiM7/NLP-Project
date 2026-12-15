import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from mtq import program_worker
from mtq.ensemble_tuning import grid_search, rescore
from mtq.local_test import load_questions, run_local_test
from mtq.ollama import OllamaClient
from mtq.strategies import create_strategy
from mtq.strategies.ensemble import DEFAULT_WEIGHTS, combine, program_evidence, match_answer, rotate, run_program
from mtq.validation_set import build_validation


def options(*texts):
    return [{"id": index, "text": text} for index, text in enumerate(texts)]


class MatchAnswerTests(unittest.TestCase):
    def test_numbers_fractions_roots_and_tuples(self):
        cases = [
            (options("78", "59", "60", "54"), 78.27, 0),
            (options("78", "59", "60", "54"), 70.0, None),
            (options("78", "59", "60", "54"), 78, 0),
            (options("7", "\\frac{1}{49}", "3", "\\frac{1}{7}"), 1 / 49, 1),
            (options("4", "2sqrt(2)", "16", "8"), 8 ** 0.5, 1),
            (options("One", "Four", "None", "Five"), 5, 3),
            (options("$405", "$190", "$91", "$24"), 405.0, 0),
            (options("1/144", "1/6", "-1/72", "-1/144"), -1 / 144, 3),
            (options("μ = 4.177, σ = 3.561", "μ = 3.977, σ = 3.861",
                     "μ = 4.377, σ = 3.261", "μ = 3.677, σ = 3.561"), [3.97723, 3.85729], 1),
            (options("(-inf, 9)", "(-inf, 8)", "(-inf, 10)", "(-inf, 7)"), "(-inf, 8)", 1),
            (options("0.8333", "0.9869", "0.0132", "0.1667"), 0.013134, 2),
            (options("3k", "1", "3k+1", "5k"), "5*k", 3),
            (options("x^2+1", "2x", "x", "1"), "x**2 + 1", 0),
            (options("3k", "1", "3k+1", "5k"), "7*k", None),
        ]
        for choices, answer, expected in cases:
            with self.subTest(answer=answer):
                self.assertEqual(match_answer(choices, answer)[0], expected)


class ProgramWorkerTests(unittest.TestCase):
    def test_runs_allowed_code(self):
        self.assertEqual(program_worker.run("from fractions import Fraction\nanswer = Fraction(6, 3)"), 2)
        self.assertEqual(program_worker.run("import math\nanswer = (math.sqrt(4), 3)"), [2.0, 3])

    def test_rejects_unsafe_code(self):
        for code in ("import os\nanswer = 1", "answer = open('x').read()", "answer = (1).__class__",
                     "from sympy import sympify\nanswer = sympify('1')", "answer = eval('1')",
                     "x = 1"):
            with self.subTest(code=code), self.assertRaises(Exception):
                program_worker.run(code)

    def test_sympy_in_a_worker_process(self):
        # Run in a subprocess: disabling SymPy string parsing must not leak into this process.
        refused = run_program("import sympy\nanswer = sympy.simplify('2 + 2')", timeout=60)
        self.assertEqual(refused["status"], "error")
        self.assertIn("disabled", refused["error"])
        allowed = run_program("from sympy import symbols, simplify, sqrt\nx = symbols('x')\n"
                              "answer = simplify((x**2 - 1) / (x - 1)).subs(x, 3) * sqrt(4)", timeout=60)
        self.assertEqual(allowed, {"status": "ok", "answer": 8})


class CombineTests(unittest.TestCase):
    def test_rotation_average_and_guard(self):
        ids = [0, 1, 2, 3]
        elephant = {"0": 0.45, "1": 0.40, "2": 0.1, "3": 0.05}
        rotation = {"0": 0.30, "1": 0.55, "2": 0.1, "3": 0.05}
        weights = {"elephant": 1.0, "votes": 0.5, "programs": 1.0}
        result = combine(ids, elephant, [rotation], [], [], weights=weights, smoothing=0.5,
                         override_margin=0.1)
        self.assertEqual(result["averaged_option_id"], 1)
        self.assertEqual(result["ensemble_option_id"], 1)
        # Two agreeing programs move the answer; a narrow pooled preference does not.
        moved = combine(ids, elephant, [], [], [2, 2], weights=DEFAULT_WEIGHTS, smoothing=0.5,
                        override_margin=0.1)
        self.assertEqual(moved["ensemble_option_id"], 2)
        single = combine(ids, elephant, [], [], [2], weights=DEFAULT_WEIGHTS, smoothing=0.5,
                         override_margin=0.1)
        self.assertEqual(single["ensemble_option_id"], 0)
        guarded = combine(ids, elephant, [], [1], [], weights=weights, smoothing=0.5, override_margin=0.3)
        self.assertTrue(guarded["override_guarded"])
        self.assertEqual(guarded["ensemble_option_id"], 0)


class EnsembleStrategyTests(unittest.TestCase):
    def setUp(self):
        self.question = {"question_id": 9, "category": "university_knowledge", "time_limit_ms": 30000,
                         "text": "What is 6 times 7?", "options": options("41", "42", "43", "44"),
                         "evidence": {"42": "correct"}, "server_evidence": {}, "points": 3}
        self.llm = Mock(model="chat", think=False)
        self.strategy = create_strategy(8, self.llm, base_url="http://localhost:8000")

    @staticmethod
    def elephant(question, timeout):
        # Position bias: the first listed option gets extra mass.
        probabilities = {str(o["id"]): 0.1 for o in question["options"]}
        probabilities[str(question["options"][0]["id"])] += 0.3
        probabilities["1"] += 0.15
        total = sum(probabilities.values())
        probabilities = {key: value / total for key, value in probabilities.items()}
        best = max(probabilities, key=probabilities.get)
        margin = sorted(probabilities.values())[-1] - sorted(probabilities.values())[-2]
        return {"option_id": int(best), "raw_response": "{}", "strategy_details": {
            "elephant_option_id": int(best), "elephant_margin": margin,
            "elephant_probabilities": probabilities}}

    def generate(self, prompt, **kwargs):
        if "Python program" in prompt:
            return json.dumps({"code": "answer = 6 * 7"})
        letters = {line[3:]: line[0] for line in prompt.splitlines() if line[1:3] == ". "}
        return json.dumps({"reasoning": "6*7=42", "answer": letters["42"]})

    def test_confident_answer_skips_ensemble(self):
        confident = {"option_id": 1, "strategy_details": {"elephant_option_id": 1, "elephant_margin": 0.9,
                                                          "elephant_probabilities": {}}}
        with patch.object(self.strategy, "_score", return_value=confident) as score:
            result = self.strategy.predict(self.question, timeout=29)
        self.assertEqual(result["strategy_details"]["ensemble_status"], "confident")
        self.assertEqual(score.call_count, 1)
        self.llm.generate.assert_not_called()

    def test_uncertain_question_pools_rotations_votes_and_programs(self):
        self.llm.generate.side_effect = self.generate
        with patch.object(self.strategy, "_score", side_effect=self.elephant), \
                patch("mtq.strategies.ensemble.run_program", return_value={"status": "ok", "answer": 42}):
            report = run_local_test(self.llm, [self.question], strategy=self.strategy)
        row, = report["questions"]
        details = row["strategy_details"]
        self.assertEqual(details["elephant_option_id"], 0)
        self.assertEqual(row["option_id"], 1)
        self.assertEqual(row["outcome"], "correct")
        self.assertEqual(len(details["rotations"]), 3)
        self.assertEqual({vote["option_id"] for vote in details["votes"]}, {1})
        self.assertEqual([program["match"] for program in details["programs"]], ["numeric", "numeric"])
        self.assertTrue(details["answer_changed"])
        self.assertEqual(report["summary"]["points"], 3)
        self.assertEqual(report["summary"]["elephant_baseline"]["points"], -1)
        temperatures = {call.kwargs["temperature"] for call in self.llm.generate.call_args_list}
        self.assertEqual(temperatures, {0.7, 0.5})

        tuned = rescore(report, [self.question], weights={"elephant": 1, "votes": 0, "programs": 0},
                        smoothing=0.5, override_margin=0.1, confident_margin=0.6)
        self.assertEqual(tuned["correct"], 1)  # The rotation average alone corrects the bias.
        self.assertEqual(grid_search(report, [self.question])[0]["points"], 3)

    def test_failed_components_keep_elephant(self):
        self.llm.generate.side_effect = TimeoutError("slow")

        def failing_rotation(question, timeout):
            if question["options"][0]["id"] != 0:
                raise RuntimeError("server down")
            return self.elephant(question, timeout)

        with patch.object(self.strategy, "_score", side_effect=failing_rotation):
            result = self.strategy.predict(self.question, timeout=29)
        details = result["strategy_details"]
        self.assertEqual(result["option_id"], 0)
        self.assertEqual(len(details["component_failures"]), 3 + 3 + 2)
        self.assertFalse(details["answer_changed"])

    def test_article_categories_skip_votes_and_entertainment_skips_rotations(self):
        for category, rotations, choice in (("science_nature", 3, 1), ("entertainment", 0, 0)):
            with self.subTest(category=category):
                question = {**self.question, "category": category}
                with patch.object(self.strategy, "_score", side_effect=self.elephant) as score:
                    result = self.strategy.predict(question, timeout=29)
                details = result["strategy_details"]
                self.llm.generate.assert_not_called()
                self.assertEqual(details["weights_used"]["votes"], 0.0)
                self.assertEqual((details["votes"], details["programs"]), ([], []))
                self.assertEqual((len(details["rotations"]), score.call_count), (rotations, rotations + 1))
                self.assertEqual(result["option_id"], choice)
        uniform = create_strategy(8, self.llm, base_url="http://localhost:8000", category_weights={})
        self.assertEqual(uniform.weights_for("entertainment")["votes"], 0.5)

    def test_program_retries_after_error_and_truncated_json(self):
        replies = iter(['{"code": "answer = 6 *', json.dumps({"code": "answer = six * 7"}),
                        json.dumps({"code": "answer = 6 * 7"})])
        prompts = []

        def generate(prompt, **kwargs):
            prompts.append(prompt)
            return next(replies)

        self.llm.generate.side_effect = generate
        self.strategy.program_retries = 2
        runs = iter([{"status": "error", "error": "NameError: name 'six' is not defined"},
                     {"status": "ok", "answer": 42}])
        with patch("mtq.strategies.ensemble.run_program", side_effect=lambda code, timeout: next(runs)):
            result = self.strategy._program(self.question, 0, time.monotonic() + 20)
        self.assertEqual([attempt.get("status") for attempt in result["attempts"]], ["error", "error", "ok"])
        self.assertIn("not a complete JSON object", prompts[1])
        self.assertIn("NameError", prompts[2])
        self.assertEqual((result["option_id"], result["match"]), (1, "numeric"))
        self.assertIn("lambdify", prompts[0])

    def test_tuning_applies_category_weights(self):
        self.llm.generate.side_effect = self.generate
        question = {**self.question, "category": "entertainment"}
        strategy = create_strategy(8, self.llm, base_url="http://localhost:8000", category_weights={},
                                   permutations=1)
        with patch.object(strategy, "_score", side_effect=self.elephant):
            report = run_local_test(self.llm, [question], strategy=strategy)
        settings = dict(weights={"elephant": 1, "votes": 0.5, "programs": 1.25}, smoothing=0.5,
                        override_margin=0.1, confident_margin=0.6)
        self.assertEqual(rescore(report, [question], **settings)["correct"], 1)
        muted = rescore(report, [question], **settings, category_weights={"entertainment": {"votes": 0}})
        self.assertEqual(muted["wrong"], 1)

    def test_only_numeric_program_matches_count(self):
        programs = [{"option_id": 2, "match": "numeric"}, {"option_id": 1, "match": "text"},
                    {"option_id": 3, "match": "displayed_precision"}, {"option_id": None, "match": "none"}]
        programs.append({"option_id": 0, "match": "symbolic"})
        self.assertEqual(program_evidence(programs), [2, 3, 0])
        self.assertEqual(match_answer(options("3k", "5k"), "5k"), (1, "text"))
        self.assertEqual(self.strategy.weights_for("university_knowledge")["votes"], 1.0)
        self.assertNotIn("high_school_science", self.strategy.program_categories)

    def test_rotation(self):
        self.assertEqual([o["id"] for o in rotate(options("a", "b", "c"), 1)], [1, 2, 0])


class OllamaSamplingTests(unittest.TestCase):
    def test_temperature_and_seed_reach_the_request(self):
        client = OllamaClient("chat")
        with patch.object(client, "_run_request", return_value={"response": "{}"}) as run:
            client.generate("hi", timeout=5, temperature=0.7, seed=3)
        request = run.call_args.args[0]
        self.assertEqual((request["temperature"], request["seed"]), (0.7, 3))
        with patch.object(client, "_run_request", return_value={"response": "{}"}) as run:
            client.generate("hi", timeout=5)
        self.assertNotIn("temperature", run.call_args.args[0])


class ValidationSetTests(unittest.TestCase):
    def test_merge_keeps_server_labels_and_scores_points(self):
        store = [
            {"qkey": "a", "category": "entertainment", "mode": "text", "text": "Q1", "options": ["x", "y", "z", "w"],
             "servings": [{"source": "live", "served_id": 5, "chosen_text": "y", "outcome": "correct", "points": 5}],
             "answer": {}},
            {"qkey": "b", "category": "university_knowledge", "mode": "text", "text": "Q2",
             "options": ["1", "2", "3", "4"],
             "servings": [{"source": "harvest:probe", "served_id": 6, "chosen_text": "1", "outcome": "wrong",
                           "points": -1}], "answer": {}},
            {"qkey": "voice:7", "category": "entertainment", "mode": "voice", "text": None,
             "options": [None] * 4, "servings": [], "answer": {}},
        ]
        local = [
            {"round_id": 2, "mode": "text", "category": "entertainment", "question_id": 50, "text": "Q1",
             "options": options("w", "x", "y", "z"), "answer": {"option_id": 1, "option_text": "x"}},
            {"round_id": 2, "mode": "text", "category": "university_knowledge", "question_id": 51, "text": "Q2",
             "options": options("4", "3", "2", "1"), "answer": {"option_id": 2, "option_text": "2"}},
        ]
        checked = [{"qkey": "b", "option_text": "2", "note": "1+1"}]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "store.jsonl").write_text("".join(json.dumps(row) + "\n" for row in store))
            (root / "local.jsonl").write_text("".join(json.dumps(row) + "\n" for row in local))
            (root / "checked.json").write_text(json.dumps(checked))
            rows, stats = build_validation(root / "store.jsonl", root / "checked.json", [root / "local.jsonl"])
            (root / "validation.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            questions = load_questions(root / "validation.jsonl")
        self.assertEqual(stats["skipped_voice"], 1)
        self.assertEqual(stats["proposed_contradicted"], 1)
        self.assertEqual(stats["checked_labels"], 1)
        first, second = questions
        self.assertEqual(first["evidence"], {"y": "correct"})
        self.assertEqual(first["server_evidence"], {"y": "correct"})
        self.assertEqual(first["points"], 5)
        self.assertEqual(second["evidence"], {"1": "wrong", "2": "correct"})
        self.assertEqual(second["server_evidence"], {"1": "wrong"})

    def test_conflicting_server_outcomes_fail(self):
        store = [{"qkey": "a", "category": "entertainment", "mode": "text", "text": "Q",
                  "options": ["x", "y", "z", "w"], "answer": {},
                  "servings": [{"source": "live", "served_id": 1, "chosen_text": "x", "outcome": "correct", "points": 1},
                               {"source": "live", "served_id": 2, "chosen_text": "x", "outcome": "wrong", "points": -1}]}]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "store.jsonl").write_text(json.dumps(store[0]) + "\n")
            (root / "checked.json").write_text("[]")
            with self.assertRaises(ValueError):
                build_validation(root / "store.jsonl", root / "checked.json", [])


if __name__ == "__main__":
    unittest.main()
