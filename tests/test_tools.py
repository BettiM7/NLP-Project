import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from mtq.passages import build_index
from mtq.strategies import create_strategy
from mtq.tool_worker import convert_units, symbolic


def request(tool, **values):
    data = {"tool": tool, "option_id": None, "expression": "", "operation": "",
            "variable": "", "source": "", "target": "", "entity": "", "relation": ""}
    data.update(values)
    return json.dumps(data)


class ToolTests(unittest.TestCase):
    def test_calculator_pow_uses_the_same_limits_as_the_exponent_operator(self):
        from mtq.calculator import calculate

        self.assertAlmostEqual(calculate("pow(0.8, 4)"), 0.4096)
        self.assertEqual(calculate("powmod(2, 4, 3)"), 1)
        for expression in ("pow(2, 101)", "pow(2, -101)", "pow(2, 4, 3)", "2**101"):
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                calculate(expression)

    def test_verification_retries_invalid_json_and_logs_ollama_metadata(self):
        from mtq.ollama import OllamaClient
        from mtq.strategies.verification import BoundedVerification
        import time

        llm = OllamaClient("test")
        question = {"text": "What is 1+1?", "options": [{"id": 0, "text": "1"}, {"id": 1, "text": "2"}]}
        responses = [
            {"response": '{"option_id":', "done_reason": "length", "eval_count": 192},
            {"response": '{"option_id": 1, "check": "1+1=2"}', "done_reason": "stop", "eval_count": 18},
        ]
        with patch.object(llm, "generate_with_metadata", side_effect=responses) as generate:
            decision = BoundedVerification(llm).verify(
                question, {"option_id": 0}, time.monotonic() + 15)
        self.assertEqual(decision["option_id"], 1)
        self.assertEqual(decision["strategy_details"]["verification_attempts"], [
            {"done_reason": "length", "eval_count": 192, "error": "JSONDecodeError"},
            {"done_reason": "stop", "eval_count": 18},
        ])
        self.assertEqual(generate.call_args.kwargs["timeout"], 3)

    def test_structured_math_checks_require_unique_options_and_valid_inputs(self):
        from mtq.strategies.math_checks import verify_math_option

        def check(text, *option_texts):
            options = [{"id": i, "text": option} for i, option in enumerate(option_texts)]
            return verify_math_option({"text": text, "options": options})

        group = "Find the order of the quotient group (Z_12 x Z_18)/(<2, 3>)"
        self.assertEqual(check(group, "6", "36"), (1, "cyclic_quotient_order", 36))
        self.assertIsNone(check(group, "36", "36"))
        normal = ("Suppose that 60% last over 3 years, while 70% last less than 6 years. "
                  "Assuming a normal distribution, what are the mean and standard deviation?")
        labels = ("μ = 3.977, σ = 3.861", "μ = 3.977, σ = 3.261")
        self.assertEqual(check(normal, *labels)[:2], (0, "normal_quantiles"))
        self.assertIsNone(check(normal, labels[0], "μ = 3.977, σ = 3.857"))
        convex = "f is strictly convex and passes through (-2,5) and (2,9). What is the range of values for f(1)?"
        self.assertEqual(check(convex, "(-inf,8]", "(-inf,8)")[:2], (1, "strict_convexity"))
        self.assertIsNone(check(convex.replace("f(1)", "f(3)"), "(-inf,8)"))
        linear = "Let T: R^2 -> R^2 be the linear transformation that maps (1, 2) to (2, 3) and (-1, 2) to (2, -3). Then T maps (2, 1) to"
        self.assertEqual(check(linear, "(1, 6)", "(-4, 3)"), (0, "linear_transformation", ["1", "6"]))
        self.assertIsNone(check(linear.replace("(-1, 2)", "(2, 4)"), "(1, 6)"))
        self.assertIsNone(check(linear, "(1, 6)", "(1.0,6)"))
        weekday = "What day of the week is 16 days before Monday?"
        self.assertEqual(check(weekday, "Monday", "Saturday"), (1, "weekday_arithmetic", "Saturday"))
        self.assertIsNone(check(weekday, "Saturday", "saturday"))
        birthday = ("Carlos Montado was born on Saturday, November 9, 2002. "
                    "On what day of the week will Carlos be 706 days old? (Spell out the entire day of the week.)")
        self.assertEqual(check(birthday, "Tuesday", "Friday"), (1, "weekday_arithmetic", "Friday"))
        self.assertIsNone(check(birthday.replace("will Carlos", "will Olivia"), "Friday"))

    def test_selection_and_review_timeouts_keep_elephant_and_record_stage(self):
        llm = Mock(model="test", think=False)
        strategy = create_strategy(7, llm, base_url="http://localhost:8000")
        question = {"text": "Calculate 1+1", "options": [{"id": 0, "text": "1"}, {"id": 1, "text": "2"}]}
        for responses, stage, tool in [
            ([TimeoutError("selection timed out")], "selection", None),
            ([request("calculator", expression="1+1"), TimeoutError("review timed out")], "review", "calculator"),
        ]:
            with self.subTest(stage=stage):
                llm.generate.reset_mock()
                llm.generate.side_effect = responses
                decision = {"option_id": 0, "strategy_details": {"elephant_margin": 0.1, "elephant_option_id": 0}}
                with patch.object(strategy, "_score", return_value=decision):
                    result = strategy.predict(question, timeout=29)
                details = result["strategy_details"]
                self.assertEqual(result["option_id"], 0)
                self.assertEqual(details["fallback_status"], "timeout")
                self.assertEqual(details["tools"]["stage"], stage)
                self.assertEqual(details["tools"]["tool"], tool)
                self.assertIn("timed out", details["tools"]["failure_reason"])
                self.assertEqual(llm.generate.call_args_list[0].kwargs["timeout"], 8)
                self.assertNotIn("passages", llm.generate.call_args_list[0].kwargs["format_schema"]["properties"]["tool"]["enum"])
                if stage == "review":
                    self.assertEqual(llm.generate.call_args_list[1].kwargs["timeout"], 5)

    def test_retry_and_override_validation(self):
        llm = Mock(model="test", think=False)
        strategy = create_strategy(7, llm, base_url="http://localhost:8000")
        question = {"text": "Calculate 1+1", "options": [{"id": 0, "text": "1"}, {"id": 1, "text": "2"}]}

        def run(responses):
            llm.generate.side_effect = responses
            decision = {"option_id": 0, "strategy_details": {"elephant_margin": 0.1, "elephant_option_id": 0}}
            with patch.object(strategy, "_score", return_value=decision):
                return strategy.predict(question, timeout=29)

        result = run([request("calculator", expression="unknown"),
                      request("calculator", expression="1+1"), '{"option_id": 1}'])
        self.assertEqual(result["option_id"], 1)
        self.assertEqual(len(result["strategy_details"]["tools"]["attempts"]), 1)
        abstain = '{"option_id": null, "check": "", "baseline_rejection": ""}'
        result = run([request("none", option_id=1), abstain])
        self.assertEqual(result["option_id"], 0)
        self.assertEqual(result["strategy_details"]["fallback_status"], "inconclusive")
        self.assertIn("tools", result["strategy_details"])
        result = run([request("none", option_id=1), '{"option_id": 1, "check": "1+1=2"}', abstain])
        self.assertEqual(result["option_id"], 0)
        self.assertEqual(result["strategy_details"]["fallback_status"], "inconclusive")
        result = run([request("none", option_id=1), '{"option_id": 1, "check": "1+1=2", "baseline_rejection": "The baseline is 1, but the sum is 2."}'])
        self.assertEqual(result["option_id"], 1)
        result = run([request("none", option_id=None)])
        self.assertEqual(result["strategy_details"]["fallback_status"], "inconclusive")
        self.assertIn("request", result["strategy_details"]["tools"])

    def test_7b_routes_university_and_requires_unique_calculator_match(self):
        llm = Mock(model="test", think=False)
        strategy = create_strategy("7b", llm, base_url="http://localhost:8000")
        question = {"category": "university_knowledge", "text": "What is 1+1?",
                    "options": [{"id": 0, "text": "1"}, {"id": 1, "text": "2"}]}
        def review(choice, requested="sum of 1 and 1", computed="sum of 1 and 1", matches=True):
            return json.dumps({"option_id": choice, "requested_quantity": requested,
                               "computed_quantity": computed, "matches_requested_quantity": matches})

        def run(responses):
            llm.generate.side_effect = responses
            decision = {"option_id": 0, "strategy_details": {"elephant_margin": 0.9, "elephant_option_id": 0}}
            with patch.object(strategy, "_score", return_value=decision):
                return strategy.predict(question, timeout=20)
        result = run(['{"expression": "1+1"}', review(1)])
        self.assertEqual(result["option_id"], 1)
        selection = llm.generate.call_args_list[-2].kwargs["format_schema"]
        self.assertEqual(selection["properties"], {"expression": {"type": ["string", "null"]}})
        question["text"] = "How many positive integers n give exactly 99 trailing zeros in n!?"
        question["options"][1]["text"] = "Five"
        result = run(['{"expression": "factorials_with_zeros(99)"}',
                      review(1, "count of factorials", "count of factorials")])
        self.assertEqual(result["option_id"], 1)
        question["text"] = "What is 1+1?"
        question["options"][1]["text"] = "2"
        result = run(['{"expression": "5"}', review(1)])
        self.assertEqual(result["option_id"], 0)
        self.assertEqual(result["strategy_details"]["fallback_status"], "inconclusive")
        result = run(['{"expression": null}'])
        self.assertEqual(result["strategy_details"]["fallback_status"], "inconclusive")
        result = run(['{"expression": "unknown"}', '{"expression": "1+1"}', review(1)])
        self.assertEqual(result["option_id"], 1)
        result = run(['{"expression": "unknown"}', '{"expression": null}'])
        self.assertEqual(result["strategy_details"]["fallback_status"], "inconclusive")
        question["text"] = "If x+y=2 and y=3, what is x-y?"
        result = run(['{"expression": "2"}', review(1, "x-y", "x+y", matches=False)])
        self.assertEqual(result["option_id"], 0)
        details = result["strategy_details"]
        self.assertEqual(details["fallback_status"], "inconclusive")
        self.assertEqual(details["tools"]["quantity_review"]["computed_quantity"], "x+y")

        question["text"] = "Which survey design is least likely to reduce bias?"
        question["options"][0]["text"], question["options"][1]["text"] = "Stratified sampling", "Random selection"
        llm.generate.reset_mock()
        result = run(['{"expression": null}'])
        self.assertEqual(result["option_id"], 0)
        self.assertEqual(llm.generate.call_count, 1)

        question["text"] = "What is the standard deviation of the total costs?"
        for first, second in [("$190", "$405"), ("190 m", "405 m")]:
            question["options"][0]["text"], question["options"][1]["text"] = first, second
            result = run(['{"expression": "sqrt(65**2 + 380**2 + 125**2)"}',
                          review(1, "standard deviation", "standard deviation")])
            self.assertEqual(result["option_id"], 1)
        question["options"][0]["text"], question["options"][1]["text"] = "$405.3", "$405"
        result = run(['{"expression": "sqrt(65**2 + 380**2 + 125**2)"}',
                      review(1, "standard deviation", "standard deviation")])
        self.assertEqual(result["option_id"], 0)
        self.assertEqual(result["strategy_details"]["fallback_status"], "inconclusive")

        question["category"] = "ancient_history"
        llm.generate.reset_mock()
        result = run([])
        self.assertEqual(result["strategy_details"]["fallback_status"], "not_needed")
        llm.generate.assert_not_called()

    def test_7b_warmup_accepts_calculator_or_abstention(self):
        llm = Mock(model="test", think=False)
        fallback = create_strategy("7b", llm, base_url="http://localhost:8000").baseline
        for response in ('{"expression": "17*23"}', '{"expression": null}'):
            with self.subTest(response=response):
                llm.generate.reset_mock()
                llm.generate.return_value = response
                self.assertGreaterEqual(fallback.warmup(), 0)
                self.assertEqual([call.kwargs["timeout"] for call in llm.generate.call_args_list], [60, 8])

        llm.generate.return_value = request("none", option_id=0)
        with self.assertRaisesRegex(ValueError, "Expected only the expression field"):
            fallback.warmup()

    def test_7b_solves_explicit_linear_system_and_checks_the_requested_form(self):
        llm = Mock(model="test", think=False)
        strategy = create_strategy("7b", llm, base_url="http://localhost:8000")
        question = {"category": "university_knowledge",
                    "text": r"If $725x + 727y = 1500$ and $729x+ 731y = 1508$, what is $x - y$ ?",
                    "options": [{"id": 0, "text": "2"}, {"id": 1, "text": "-2"}, {"id": 2, "text": "-48"}]}
        decision = {"option_id": 1, "strategy_details": {"elephant_margin": 0.08}}
        with patch.object(strategy, "_score", return_value=decision):
            result = strategy.predict(question, timeout=20)
        self.assertEqual(result["option_id"], 2)
        self.assertEqual(result["strategy_details"]["tools"]["tool"], "linear_system")
        llm.generate.assert_not_called()

    def test_symbolic_domain_preserves_nested_denominators(self):
        result = symbolic("domain", "1/(1+1/(1+1/x))", "x")
        self.assertIn("-1/2", result["result"])
        self.assertIn("0", result["result"])
        self.assertEqual(symbolic("solve", "x**2-4", "x")["result"], "{-2, 2}")
        self.assertIn("1", symbolic("simplify", "(x**2-1)/(x-1)", "x")["domain"])
        with self.assertRaises(ValueError):
            symbolic("solve", "__import__('os')", "x")

    def test_unit_conversion_and_incompatible_dimensions(self):
        self.assertAlmostEqual(convert_units(1, "kilometer", "meter")["value"], 1000)
        self.assertAlmostEqual(convert_units(0, "degC", "degF")["value"], 32)
        with self.assertRaises(Exception):
            convert_units(1, "meter", "second")

    def test_routed_tools_and_evidence_gate(self):
        llm = Mock(model="test", think=False)
        q = {"category": "university_knowledge", "text": "Calculate 1 km in meters.",
             "options": [{"id": 0, "text": "1"}, {"id": 1, "text": "1000"}]}
        with tempfile.TemporaryDirectory() as folder:
            corpus, index = Path(folder) / "docs.jsonl", Path(folder) / "index.db"
            passage = "Apollo 11 was the first crewed mission to land on the Moon."
            corpus.write_text(json.dumps({"title": "Apollo 11", "text": passage}) + "\n")
            build_index(corpus, index)
            strategy = create_strategy(7, llm, base_url="http://localhost:8000", passage_index=index)

            def run(responses):
                llm.generate.side_effect = responses
                decision = {"option_id": 0, "strategy_details": {"elephant_margin": 0.1, "elephant_option_id": 0}}
                with patch.object(strategy, "_score", return_value=decision):
                    return strategy.predict(q, timeout=20)

            cases = [
                request("calculator", expression="500*2"),
                request("units", expression="1", source="kilometer", target="meter"),
                request("symbolic", operation="solve", expression="x-1000", variable="x"),
            ]
            for call in cases:
                with self.subTest(call=call):
                    result = run([call, '{"option_id": 1}'])
                    self.assertEqual(result["option_id"], 1)
                    self.assertEqual(result["strategy_details"]["tools"]["tool"], json.loads(call)["tool"])
            call = request("passages", entity="Apollo 11", relation="first crewed landing")
            result = run([call, json.dumps({"option_id": 1, "passage": 0, "quote": passage})])
            self.assertEqual(result["option_id"], 1)
            self.assertEqual(result["strategy_details"]["tools"]["quote"], passage)
            result = run([call, json.dumps({"option_id": 1, "passage": 0, "quote": "Made up quotation"})])
            self.assertEqual(result["option_id"], 0)
            self.assertEqual(result["strategy_details"]["fallback_status"], "failed")
            result = run([request("units", expression="1", source="meter", target="second"),
                          request("units", expression="1", source="meter", target="second")])
            self.assertEqual(result["option_id"], 0)
            self.assertEqual(result["strategy_details"]["fallback_status"], "failed")

    def test_no_fallback_above_margin(self):
        llm = Mock(model="test", think=False)
        strategy = create_strategy(7, llm, base_url="http://localhost:8000")
        decision = {"option_id": 0, "strategy_details": {"elephant_margin": 0.9, "elephant_option_id": 0}}
        with patch.object(strategy, "_score", return_value=decision):
            self.assertEqual(strategy.predict({"text": "", "options": []}, timeout=2)["option_id"], 0)
        llm.generate.assert_not_called()

    def test_7b_uses_factual_evidence_above_general_margin(self):
        llm = Mock(model="test", think=False)
        question = {"category": "entertainment", "text": "What was the title of Alex's first album?",
                    "options": [{"id": 0, "text": "Second Light"}, {"id": 1, "text": "First Light"}]}
        passage = "Alex Example released the debut album First Light in May."
        with tempfile.TemporaryDirectory() as folder:
            corpus, index = Path(folder) / "docs.jsonl", Path(folder) / "index.db"
            corpus.write_text(json.dumps({"title": "Alex Example", "text": passage}) + "\n")
            build_index(corpus, index)
            strategy = create_strategy("7b", llm, base_url="http://localhost:8000", passage_index=index)
            for quote, choice in [("Fabricated quote", 0), (passage, 1)]:
                llm.generate.side_effect = ['{"entity": "Alex Example", "relation": "debut album"}',
                                            json.dumps({"option_id": 1, "passage": 0, "quote": quote})]
                decision = {"option_id": 0, "strategy_details": {"elephant_margin": 0.23}}
                with patch.object(strategy, "_score", return_value=decision):
                    result = strategy.predict(question, timeout=20)
                self.assertEqual(result["option_id"], choice)
                details = result["strategy_details"]["tools"]
                self.assertEqual(details["retrieval_titles"], ["Alex Example"])
            index.unlink()
            llm.generate.reset_mock()
            with patch.object(strategy, "_score", return_value=decision):
                self.assertEqual(strategy.predict(question, timeout=20)["option_id"], 0)
            llm.generate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
