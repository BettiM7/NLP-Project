"""Quiz session helpers; callers explicitly request and answer questions."""

import requests

BASE_URL = "https://mai-nlp-course.usi.ch"


class ChallengeClient:
    def __init__(self, timeout: float = 5):
        self.session = requests.Session()
        self.timeout = timeout

    def login(self, username: str, password: str) -> None:
        if not username or not password:
            raise ValueError("Set MTQ_USERNAME and MTQ_PASSWORD before logging in")
        response = self.session.post(
            f"{BASE_URL}/api/auth/login",
            json={"username": username, "password": password},
            timeout=self.timeout,
        )
        response.raise_for_status()

    def status(self) -> dict:
        response = self.session.get(f"{BASE_URL}/api/challenge/status", timeout=self.timeout)
        response.raise_for_status()
        return response.json()

    def request_question(self, category: str) -> dict:
        response = self.session.post(
            f"{BASE_URL}/api/challenge/questions",
            json={"category": category, "mode": "text"}, timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()

    def answer(self, question_id: int, option_id: int, *, timeout: float) -> dict:
        response = self.session.post(
            f"{BASE_URL}/api/challenge/questions/{question_id}/answer",
            json={"optionId": option_id}, timeout=timeout,
        )
        response.raise_for_status()
        return response.json()

    def close(self) -> None:
        self.session.close()
