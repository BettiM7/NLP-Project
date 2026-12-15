"""Quiz API client; constructing it never requests a question."""

import time
from dataclasses import dataclass
from urllib.parse import urlparse

import requests

BASE_URL = 'https://mai-nlp-course.usi.ch'


class ChallengeError(RuntimeError):
    def __init__(self, status, payload, retry_after=None):
        self.status, self.payload, self.retry_after = status, payload, retry_after
        self.code = payload.get('code', 'http_error')
        super().__init__(f'Quiz API {status}: {self.code}')


@dataclass
class ServedQuestion:
    question: dict
    deadline: float
    envelope: dict

    def remaining(self, clock=time.monotonic):
        return max(0., self.deadline - clock())


class ChallengeClient:
    def __init__(self, timeout=5., *, base_url=BASE_URL, session=None,
                 clock=time.monotonic, sleep=time.sleep):
        if timeout <= 0:
            raise ValueError('timeout must be positive')
        parsed = urlparse(base_url)
        if parsed.scheme != 'https' and parsed.hostname not in {'127.0.0.1', 'localhost'}:
            raise ValueError('Quiz credentials require HTTPS (except localhost tests)')
        self.session = session if session is not None else requests.Session()
        self.timeout, self.base_url = timeout, base_url.rstrip('/')
        self.clock, self.sleep = clock, sleep
        self._last_question_request = None

    @staticmethod
    def _payload(response):
        try:
            result = response.json()
        except ValueError:
            result = {'code': 'non_json_response'}
        if not isinstance(result, dict):
            raise ValueError('Quiz response must be a JSON object')
        return result

    def _request(self, method, path, *, body=None, timeout=None):
        timeout = self.timeout if timeout is None else min(self.timeout, timeout)
        if timeout <= 0:
            raise TimeoutError('No network budget remains')
        response = self.session.request(method, self.base_url + path, json=body,
                                        timeout=(timeout / 2, timeout / 2))
        payload = self._payload(response)
        if not 200 <= response.status_code < 300:
            raise ChallengeError(response.status_code, payload, response.headers.get('Retry-After'))
        return payload

    def login(self, username, password):
        if not username or not password:
            raise ValueError('Set MTQ_USERNAME and MTQ_PASSWORD before logging in')
        self._request('POST', '/api/auth/login', body={'username': username, 'password': password})

    def status(self):
        return self._request('GET', '/api/challenge/status')

    def categories(self):
        return self._request('GET', '/api/challenge/categories')['categories']

    def _served(self, payload, started):
        question = payload['question']
        ids = [o['id'] for o in question['options']]
        if len(ids) != 4 or set(ids) != {0, 1, 2, 3} or any(type(i) is not int for i in ids):
            raise ValueError('Expected four integer option IDs 0-3')
        remaining_ms = payload.get('remainingMs')
        if type(remaining_ms) not in {int, float} or remaining_ms < 0:
            raise ValueError('Question response needs nonnegative remainingMs')
        # Conservatively subtract the full network round trip; no wall-clock sync.
        return ServedQuestion(question, started + remaining_ms / 1000., payload)

    def pending(self):
        started = self.clock()
        pending = self.status().get('pending')
        return self._served(pending, started) if pending else None

    def request_question(self, category, mode='text'):
        if mode not in {'text', 'voice'}:
            raise ValueError('mode must be text or voice')
        if self._last_question_request is not None:
            wait = 1.1 - (self.clock() - self._last_question_request)
            if wait > 0:
                self.sleep(wait)
        started = self.clock()
        self._last_question_request = started
        try:
            payload = self._request('POST', '/api/challenge/questions',
                                    body={'category': category, 'mode': mode})
        except ChallengeError as error:
            if error.status == 409 and error.code == 'question_pending':
                return self._served(error.payload['pending'], started)
            if error.status < 500:
                raise
            recovered = self.pending()
            if recovered:
                return recovered
            raise
        except requests.RequestException:
            # Never blindly repeat a question POST that may already have succeeded.
            recovered = self.pending()
            if recovered:
                return recovered
            raise
        return self._served(payload, started)

    def answer(self, served, option_id):
        if type(option_id) is not int or option_id not in {o['id'] for o in served.question['options']}:
            raise ValueError('Answer must be an integer ID from this question')
        for attempt in range(2):
            try:
                return self._request('POST', f"/api/challenge/questions/{served.question['id']}/answer",
                                     body={'optionId': option_id}, timeout=served.remaining(self.clock))
            except ChallengeError as error:
                if error.status == 409 and error.code == 'already_answered':
                    return {'already_answered': True, **error.payload}
                if attempt or error.status < 500:
                    raise
            except requests.RequestException:
                if attempt:
                    raise
        raise RuntimeError('Answer retry did not complete')

    def download_audio(self, path, *, deadline, max_bytes=10_000_000):
        # Authenticated recordings must never redirect cookies to an arbitrary host.
        if not isinstance(path, str) or not path.startswith('/api/challenge/questions/') or '?' in path or '..' in path:
            raise ValueError('Audio URL must be a quiz-relative recording path')
        budget = min(self.timeout, deadline - self.clock())
        if budget <= 0:
            raise TimeoutError('No audio-download budget remains')
        with self.session.get(self.base_url + path, timeout=(budget / 2, budget / 2), stream=True,
                              allow_redirects=False) as response:
            if response.status_code != 200:
                raise ValueError(f'Audio download returned HTTP {response.status_code}')
            chunks, size = [], 0
            for chunk in response.iter_content(chunk_size=65536):
                if self.clock() >= deadline:
                    raise TimeoutError('Audio download exceeded deadline')
                size += len(chunk)
                if size > max_bytes:
                    raise ValueError('Audio recording exceeds size limit')
                chunks.append(chunk)
        return b''.join(chunks)

    def close(self):
        self.session.close()
