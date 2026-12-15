"""Question-to-answer interface shared by offline and live execution."""

import json


def format_question(question):
    return ('Question: ' + question['text'] + '\nOptions:\n'
            + '\n'.join(f"{o['id']}: {o['text']}" for o in question['options']))


def build_prompt(question):
    return ('Answer the multiple-choice question. Return only a JSON object '
            'with one integer field named "option_id".\n\n' + format_question(question))


def answer_schema(question):
    ids = [o['id'] for o in question['options']]
    if len(ids) != 4 or set(ids) != {0, 1, 2, 3} or any(type(i) is not int for i in ids):
        raise ValueError('Question must have four positional option IDs 0-3')
    return {'type': 'object', 'properties': {'option_id': {'type': 'integer', 'enum': ids}},
            'required': ['option_id'], 'additionalProperties': False}


def validate_choice(raw, question):
    parsed = json.loads(raw)
    if not isinstance(parsed, dict) or set(parsed) != {'option_id'}:
        raise ValueError('Response must contain only option_id')
    choice = parsed['option_id']
    if type(choice) is not int or choice not in {o['id'] for o in question['options']}:
        raise ValueError('option_id must be an integer from this question')
    return choice


class DirectSolver:
    def __init__(self, client):
        self.client = client

    def solve(self, question, timeout):
        prompt, schema = build_prompt(question), answer_schema(question)
        raw = self.client.generate(prompt, timeout=timeout, format_schema=schema)
        return {'option_id': validate_choice(raw, question), 'raw_response': raw,
                'prompt': prompt, 'format_schema': schema,
                'generation_metadata': dict(getattr(self.client, 'last_metadata', {}))}
