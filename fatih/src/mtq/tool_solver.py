"""One bounded calculator decision and at most one follow-up model call."""

import json
import time

from mtq.calculator import calculate
from mtq.solving import DirectSolver, answer_schema, build_prompt, format_question, validate_choice

PLAN_SCHEMA = {
    'type': 'object',
    'properties': {'action': {'type': 'string', 'enum': ['answer', 'calculate']},
                   'option_id': {'type': 'integer', 'enum': [0, 1, 2, 3]},
                   'expression': {'type': 'string'}},
    'required': ['action', 'option_id', 'expression'], 'additionalProperties': False,
}


class CalculatorSolver:
    def __init__(self, client, *, clock=time.monotonic):
        self.client, self.clock = client, clock
        self.last_trace = []

    def solve(self, question, timeout):
        deadline = self.clock() + timeout
        self.last_trace = []
        # Include only question text/options; never saved answers or evaluation evidence.
        prompt = (
            'Solve the multiple-choice question. You may request one calculator evaluation. '
            'If arithmetic or a statistical calculation would help, set action="calculate" '
            'and expression to a single numeric expression. Otherwise set action="answer" '
            'and expression="". Always include your best candidate option_id. '
            'Return only JSON with action, option_id, expression. '
            'Calculator operators: + - * / ** (exponent magnitude <=12), parentheses. '
            'Functions: sqrt(x), log(x) (natural logarithm), log10(x), exp(x), abs(x), '
            'round(x), normal_ppf(p) (standard normal quantile for cumulative probability p). '
            'Constants: pi, e. Use numeric values, not variables or units. '
            'Do not use a calculator for a question that only asks for factual knowledge.\n\n'
            + format_question(question))
        plan_budget = min(8., max(0., (deadline - self.clock()) * .4))
        if plan_budget <= 0:
            raise TimeoutError('No tool-planning time remains')
        raw = self.client.generate(prompt, timeout=plan_budget, format_schema=PLAN_SCHEMA)
        self.last_trace.append({'stage': 'plan', 'prompt': prompt, 'schema': PLAN_SCHEMA,
                                'raw_response': raw, 'metadata': dict(getattr(self.client, 'last_metadata', {}))})
        try:
            plan = json.loads(raw)
            if not isinstance(plan, dict) or set(plan) != {'action', 'option_id', 'expression'}:
                raise ValueError('Invalid tool-plan fields')
            if plan['action'] not in {'answer', 'calculate'} or not isinstance(plan['expression'], str):
                raise ValueError('Invalid action or expression')
            candidate = validate_choice(json.dumps({'option_id': plan['option_id']}), question)
        except (ValueError, KeyError, TypeError) as error:
            self.last_trace.append({'stage': 'fallback', 'reason': f'Invalid plan: {error}'})
            remaining = deadline - self.clock()
            if remaining <= 0:
                raise TimeoutError('No direct fallback time remains')
            result = DirectSolver(self.client).solve(question, remaining)
            return {**result, 'strategy': 'calculator-v1', 'tool_trace': self.last_trace,
                    'used_calculator': False}

        def candidate_result(reason):
            return {'option_id': candidate, 'raw_response': raw, 'prompt': prompt,
                    'format_schema': PLAN_SCHEMA, 'strategy': 'calculator-v1',
                    'tool_trace': self.last_trace, 'used_calculator': False,
                    'decision': reason,
                    'generation_metadata': dict(getattr(self.client, 'last_metadata', {}))}

        if plan['action'] == 'answer':
            return candidate_result('Model chose direct answering')
        try:
            value = calculate(plan['expression'])
        except ValueError as error:
            self.last_trace.append({'stage': 'calculator', 'expression': plan['expression'], 'error': str(error)})
            return candidate_result('Rejected calculator expression; retained valid candidate')
        self.last_trace.append({'stage': 'calculator', 'expression': plan['expression'], 'result': value})
        remaining = deadline - self.clock()
        if remaining < .5:
            result = candidate_result('Insufficient follow-up time; retained candidate')
            result['used_calculator'] = True
            return result
        final_prompt = (build_prompt(question) + '\n\nCalculator result (use it to select the matching option):\n'
                        + json.dumps({'expression': plan['expression'], 'result': value}))
        schema = answer_schema(question)
        final_raw = self.client.generate(final_prompt, timeout=remaining, format_schema=schema)
        self.last_trace.append({'stage': 'final_answer', 'prompt': final_prompt, 'schema': schema,
                                'raw_response': final_raw,
                                'metadata': dict(getattr(self.client, 'last_metadata', {}))})
        return {'option_id': validate_choice(final_raw, question), 'raw_response': final_raw,
                'prompt': final_prompt, 'format_schema': schema, 'strategy': 'calculator-v1',
                'tool_trace': self.last_trace, 'used_calculator': True,
                'generation_metadata': dict(getattr(self.client, 'last_metadata', {}))}
