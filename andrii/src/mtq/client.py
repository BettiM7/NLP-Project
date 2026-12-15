"""Thin client for the quiz server. Every HTTP call of the project goes through QuizClient."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import requests

from mtq.config import BASE_URL, TIMEOUT


class ApiError(RuntimeError):
    """A non-2xx response, with the HTTP status and the server's machine-readable code."""

    def __init__(self, status: int, code: str | None, message: str, body: dict | None = None,
                 retry_after: float | None = None):
        super().__init__(f"HTTP {status} {code}: {message}")
        self.status, self.code, self.body = status, code, body or {}
        self.retry_after = retry_after  # seconds, from the Retry-After header of a 429


@dataclass
class Served:
    """A question as served, with its deadline on this machine's monotonic clock."""

    payload: dict[str, Any]  # the full 201 (or pending) response
    deadline: float  # time.monotonic() value at which the server deadline passes

    @property
    def question(self) -> dict[str, Any]:
        return self.payload["question"]

    def remaining(self) -> float:
        return self.deadline - time.monotonic()


class QuizClient:
    def __init__(self, username: str, password: str, base_url: str = BASE_URL):
        self.base = base_url.rstrip("/")
        self._credentials = {"username": username, "password": password}
        self.session = requests.Session()

    # -- low level -------------------------------------------------------------------------
    def _call(self, method: str, path: str, *, retry_auth: bool = True, **kwargs) -> requests.Response:
        kwargs.setdefault("timeout", TIMEOUT)
        for attempt in range(3):
            try:
                response = self.session.request(method, self.base + path, **kwargs)
            except requests.ConnectionError:
                if attempt == 2:
                    raise
                time.sleep(3)
                continue
            if response.status_code >= 500 and attempt < 2:  # server restarting: wait and retry
                time.sleep(3)
                continue
            if response.status_code == 401 and retry_auth and path != "/api/auth/login":
                code = _json(response).get("code")
                if code in ("not_authenticated", "invalid_session"):  # 8 h cookie expired
                    self.login()
                    return self._call(method, path, retry_auth=False, **kwargs)
            return response
        return response

    @staticmethod
    def _check(response: requests.Response) -> dict[str, Any]:
        if response.ok:
            return _json(response)
        body = _json(response)
        retry = response.headers.get("Retry-After")
        raise ApiError(response.status_code, body.get("code"), body.get("error", response.reason), body,
                       float(retry) if retry and retry.replace(".", "", 1).isdigit() else None)

    # -- endpoints ---------------------------------------------------------------------------
    def login(self) -> dict[str, Any]:
        r = self._call("POST", "/api/auth/login", json=self._credentials, retry_auth=False)
        return self._check(r)["user"]

    def status(self) -> dict[str, Any]:
        return self._check(self._call("GET", "/api/challenge/status"))

    def categories(self) -> list[dict[str, Any]]:
        return self._check(self._call("GET", "/api/challenge/categories"))["categories"]

    def leaderboard(self, round_id: int | None = None) -> dict[str, Any]:
        params = {"round": round_id} if round_id is not None else None
        return self._check(self._call("GET", "/api/challenge/leaderboard", params=params))

    def request_question(self, category: str, mode: str = "text") -> Served:
        """Serve a question; the DEADLINE starts now.

        Returns the pending question instead if one is still open (409 question_pending).
        Raises ApiError for 410 category_exhausted, 429 rate_limited and other errors.
        """
        r = self._call("POST", "/api/challenge/questions", json={"category": category, "mode": mode})
        if r.status_code == 409 and _json(r).get("code") == "question_pending":
            return _served(_json(r)["pending"])
        return _served(self._check(r))

    def pending(self) -> Served | None:
        """The team's open question, if any (e.g. after a request that timed out)."""
        pending = self.status().get("pending")
        return _served(pending) if pending else None

    def answer(self, question_id: int, option_id: int) -> dict[str, Any]:
        """Submit an answer. A repeated answer returns the first outcome (409 already_answered)."""
        url = f"/api/challenge/questions/{question_id}/answer"
        r = self._call("POST", url, json={"optionId": int(option_id)})
        if r.status_code == 409 and _json(r).get("code") == "already_answered":
            return _json(r)
        return self._check(r)

    def download(self, path: str) -> bytes:
        """Bytes of a recording, from an address the server gave (voice mode)."""
        r = self._call("GET", path)
        if not r.ok:
            self._check(r)
        return r.content


def _json(response: requests.Response) -> dict[str, Any]:
    try:
        body = response.json()
        return body if isinstance(body, dict) else {}
    except ValueError:
        return {}


def _served(payload: dict[str, Any]) -> Served:
    return Served(payload=payload, deadline=time.monotonic() + payload["remainingMs"] / 1000)
