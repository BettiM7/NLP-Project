"""Single local model call with self-reported confidence."""
import json


class SingleCallConfidence:
    name = 'single_call_confidence'
    supports_confidence = True

    def __init__(self, llm):
        self.llm = llm

    def configuration(self):
        return {'model': self.llm.model, 'think': self.llm.think}

    def predict(self, question, *, timeout):
        options = question['options']
        ids = [option['id'] for option in options]
        prompt = (
            'Answer the multiple-choice question. Return only a JSON object with '
            '"option_id" (the integer ID of your answer) and "confidence" '
            '(your estimated probability from 0 to 1 that your answer is correct).\n\n'
            'Question: ' + question['text'] + '\nOptions:\n'
            + '\n'.join(f"{option['id']}: {option['text']}" for option in options)
        )
        schema = {'type': 'object', 'properties': {
            'option_id': {'type': 'integer', 'enum': ids},
            'confidence': {'type': 'number', 'minimum': 0, 'maximum': 1}},
            'required': ['option_id', 'confidence'], 'additionalProperties': False}
        raw = self.llm.generate(prompt, timeout=timeout, format_schema=schema)
        parsed = json.loads(raw)
        if not isinstance(parsed, dict) or set(parsed) != {'option_id', 'confidence'}:
            raise ValueError('Expected option_id and confidence')
        return {'option_id': parsed['option_id'], 'confidence': parsed['confidence'],
                'raw_response': raw}


class SingleCall:
    """Baseline: one model call requesting only an answer."""
    name = 'single_call'
    supports_confidence = False

    def __init__(self, llm):
        self.llm = llm

    def configuration(self):
        return {'model': self.llm.model, 'think': self.llm.think}

    def predict(self, question, *, timeout):
        options = question['options']
        ids = [option['id'] for option in options]
        prompt = ('Answer the multiple-choice question. Return only a JSON object '
                  'with one integer field named "option_id".\n\nQuestion: '
                  + question['text'] + '\nOptions:\n'
                  + '\n'.join(f"{option['id']}: {option['text']}" for option in options))
        schema = {'type': 'object', 'properties': {
            'option_id': {'type': 'integer', 'enum': ids}},
            'required': ['option_id'], 'additionalProperties': False}
        raw = self.llm.generate(prompt, timeout=timeout, format_schema=schema)
        parsed = json.loads(raw)
        if not isinstance(parsed, dict) or set(parsed) != {'option_id'}:
            raise ValueError('Expected only option_id')
        return {'option_id': parsed['option_id'], 'raw_response': raw}
