"""One sequential quiz controller, with explicit remaining-time checks."""

import json
import time
from datetime import datetime, timezone
from pathlib import Path

from mtq.challenge import ChallengeError


class QuizRunner:
    def __init__(self, client, solver, *, trace_path, network_margin=1.5,
                 transcriber=None, clock=time.monotonic):
        if network_margin <= 0:
            raise ValueError('network_margin must be positive')
        self.client, self.solver = client, solver
        self.trace_path = Path(trace_path)
        self.margin, self.transcriber, self.clock = network_margin, transcriber, clock

    def _log(self, event):
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        record = {'at': datetime.now(timezone.utc).isoformat(), **event}
        with self.trace_path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
            stream.flush()

    def play_one(self, served):
        started = self.clock()
        question = served.question
        # Log serving before inference, so crashes leave a recoverable question ID.
        self._log({'event': 'served', 'question': question, 'envelope': served.envelope,
                   'remaining_seconds': served.remaining(self.clock)})
        result = {'question_id': question['id'], 'category': question.get('category'),
                  'mode': question.get('mode', 'text'), 'submitted': False}
        try:
            if question.get('mode', 'text') == 'voice':
                if self.transcriber is None:
                    raise ValueError('Voice mode needs an installed and warmed transcriber')
                question = self.transcriber.transcribe_question(
                    self.client, served, deadline=served.deadline - self.margin)
                self._log({'event': 'transcription', 'question_id': question['id'], 'text_question': question})
            budget = served.remaining(self.clock) - self.margin
            if budget <= 0:
                raise TimeoutError('Question has insufficient inference time remaining')
            answer = self.solver.solve(question, budget)
            result.update(answer)
            self._log({'event': 'prediction', **result})
            if served.remaining(self.clock) <= self.margin:
                raise TimeoutError('Answer arrived too late to leave a submission margin')
            outcome = self.client.answer(served, answer['option_id'])
            result.update(submitted=True, server_outcome=outcome)
            if outcome.get('outcome') in {'late', 'expired'}:
                result.update(error_type='TimeoutError', error='Server recorded an expired deadline; stopping batch')
        except Exception as error:
            # Never request another question after an uncertain solver/network failure.
            result.update(error_type=type(error).__name__, error=str(error))
            trace = getattr(self.solver, 'last_trace', None)
            if isinstance(trace, list):
                result['tool_trace'] = trace
        result['elapsed_seconds'] = round(self.clock() - started, 3)
        self._log({'event': 'result', **result})
        return result

    def run(self, count, *, mode='text', categories=None, allow_competition=False, resume=False):
        if count < 1:
            raise ValueError('count must be positive')
        if mode not in {'text', 'voice'}:
            raise ValueError('mode must be text or voice')
        if mode == 'voice' and self.transcriber is None:
            raise ValueError('Voice mode needs an installed and warmed transcriber')
        status = self.client.status()
        if not status.get('open'):
            raise RuntimeError('No quiz round is open')
        round_info = status.get('round') or {}
        if not round_info.get('practice') and not allow_competition:
            raise RuntimeError('Competition execution requires explicit allow_competition')
        pending = None
        if status.get('pending'):
            if not resume:
                raise RuntimeError('Team has a pending question; explicitly resume or wait for expiry')
            pending = self.client.pending()
        available = [c['id'] for c in self.client.categories() if c.get('remaining', 0) > 0]
        if categories:
            unknown = set(categories) - set(available)
            if unknown:
                raise ValueError(f'Unavailable categories: {sorted(unknown)}')
            available = list(dict.fromkeys(categories))
        self._log({'event': 'run', 'round': round_info, 'mode': mode, 'count': count,
                   'categories': available, 'network_margin_seconds': self.margin,
                   'team': status.get('team'), 'initial_score': status.get('score')})
        results, index = [], 0
        while len(results) < count and (available or pending):
            category = available[index % len(available)] if available else None
            try:
                served = pending if pending else self.client.request_question(category, mode)
                pending = None
            except ChallengeError as error:
                if error.code == 'category_exhausted':
                    available.remove(category)
                    continue
                self._log({'event': 'request_error', 'status': error.status,
                           'code': error.code, 'retry_after': error.retry_after})
                raise
            if served.question.get('mode', 'text') == 'voice' and self.transcriber is None:
                raise RuntimeError('Pending voice question needs a transcriber; no new request was sent')
            result = self.play_one(served)
            results.append(result)
            if 'error' in result:
                break
            index += 1
        return results
