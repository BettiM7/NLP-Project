"""Client for the Parakeet speech-to-text worker (``mtq.parakeet_worker``)."""

import base64
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from urllib.parse import urlsplit

import requests

DEFAULT_PARAKEET_URL = "http://127.0.0.1:18100"


def worker_url(base_url: str) -> str:
    url = base_url.strip().rstrip("/")
    parsed = urlsplit(url)
    if (not parsed.hostname or parsed.username is not None or parsed.path
            or parsed.query or parsed.fragment or parsed.scheme not in {"http", "https"}):
        raise ValueError("Set the Parakeet URL as scheme://host:port without a path or credentials")
    if parsed.scheme == "http" and parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("Use HTTPS or an SSH tunnel for a remote Parakeet worker")
    return url


class ParakeetClient:
    """Send the five recordings of a voice question to the worker in one batch."""

    def __init__(self, base_url: str = DEFAULT_PARAKEET_URL):
        self.base_url = worker_url(base_url)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="parakeet")

    def _session(self):
        session = requests.Session()
        session.trust_env = False  # Never route the tunnelled worker through a proxy.
        return session

    def health(self, *, timeout: float = 5) -> dict:
        try:
            with self._session() as session:
                response = session.get(f"{self.base_url}/health", timeout=timeout)
                response.raise_for_status()
                return response.json()
        except (requests.RequestException, ValueError) as exc:
            raise ConnectionError(f"Cannot reach the Parakeet worker at {self.base_url} "
                                  f"({type(exc).__name__}: {exc}); check PARAKEET_BASE_URL "
                                  "and the SSH tunnel") from exc

    def _post(self, payload, timeout):
        with self._session() as session:
            response = session.post(f"{self.base_url}/v1/transcribe", json=payload,
                                    timeout=(min(3.0, timeout), timeout))
        if response.status_code != 200:
            try:
                detail = response.json().get("error", "")
            except ValueError:
                detail = ""
            raise RuntimeError(f"Parakeet returned HTTP {response.status_code} {detail}".strip())
        return response.json()

    def transcribe(self, recordings: list[bytes], *, timeout: float) -> dict:
        """Return {"texts": [...], "seconds": ...} within a wall-clock timeout."""
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        if not recordings or not all(isinstance(item, bytes) and item for item in recordings):
            raise ValueError("recordings must be a nonempty list of WAV bytes")
        payload = {"audio": [base64.b64encode(item).decode("ascii") for item in recordings]}
        # requests has no total deadline (the upload is unbounded), so bound the wait here.
        future = self._pool.submit(self._post, payload, timeout)
        try:
            result = future.result(timeout=timeout)
        except FutureTimeout:
            raise TimeoutError(f"Parakeet exceeded the {timeout:g}s transcription budget") from None
        texts = result.get("texts") if isinstance(result, dict) else None
        if (not isinstance(texts, list) or len(texts) != len(recordings)
                or not all(isinstance(text, str) for text in texts)):
            raise RuntimeError("Parakeet returned a malformed transcription")
        return result

    def close(self):
        self._pool.shutdown(wait=False, cancel_futures=True)
