"""Client for a self-hosted vLLM server."""

import json
import os
import subprocess
import sys
from urllib.parse import urlsplit

import requests


# Upstream checkpoint and whether its chat template supports enable_thinking.
VLLM_MODELS = {
    "ministral-3:14b": ("mistralai/Ministral-3-14B-Instruct-2512", False),
    "qwen3.5:9b": ("Qwen/Qwen3.5-9B", True),
    "gemma4:12b": ("google/gemma-4-12B-it", True),
}


def api_base_url(base_url: str) -> str:
    url = base_url.strip().rstrip("/")
    parsed = urlsplit(url)
    if (not parsed.hostname or parsed.username is not None
            or parsed.query or parsed.fragment or parsed.scheme not in {"http", "https"}):
        raise ValueError("Set a vLLM URL without credentials, query parameters, or a fragment")
    if parsed.scheme == "http" and parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("Use HTTPS or an SSH tunnel for remote vLLM")
    return url if parsed.path.endswith("/v1") else f"{url}/v1"


def server_request(path, *, base_url, payload=None, key_env="VLLM_API_KEY"):
    endpoint = api_base_url(base_url) + path
    token = os.getenv(key_env)
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    with requests.Session() as session:
        session.trust_env = False
        method = "GET" if payload is None else "POST"
        try:
            response = session.request(
                method, endpoint, headers=headers,
                json=payload, timeout=5 if payload is None else 120, allow_redirects=False,
                verify=os.getenv("VLLM_CA_BUNDLE") or True,
            )
        except requests.exceptions.SSLError:
            raise ConnectionError("vLLM TLS verification failed; check VLLM_CA_BUNDLE or use an SSH tunnel") from None
        except requests.RequestException as exc:
            raise ConnectionError("Cannot reach vLLM; check the server URL and SSH tunnel") from exc
    if response.status_code != 200:
        hint = f"; check {key_env}" if response.status_code in {401, 403} else ""
        raise RuntimeError(f"vLLM /v1{path} returned HTTP {response.status_code}{hint}")
    return response.json()


class VLLMClient:
    def __init__(self, model: str, *, base_url: str = "http://127.0.0.1:8000", think: bool = False,
                 supports_thinking: bool = False):
        self.model = model
        self.base_url = api_base_url(base_url)
        self.think = think and supports_thinking
        self.supports_thinking = supports_thinking

    def check_model(self, *, key_env="VLLM_API_KEY"):
        response = server_request("/models", base_url=self.base_url, key_env=key_env)
        models = [entry["id"] for entry in response["data"]]
        if self.model not in models:
            raise RuntimeError(
                f"vLLM serves {models}; expected {self.model!r}. "
                "Reconfigure the server or match the model ID and URL in section 4."
            )

    def generate(self, prompt: str, *, timeout: float = 120, format_schema: dict | None = None,
                 max_tokens: int | None = None) -> str:
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "max_tokens": max_tokens if max_tokens is not None else (1024 if self.think else 256),
        }
        if self.supports_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": self.think}
        if format_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": format_schema},
            }
        try:
            result = subprocess.run(
                [sys.executable, "-m", "mtq.vllm_worker"],
                input=json.dumps({"base_url": self.base_url, "payload": payload}),
                text=True, capture_output=True, timeout=timeout, check=True,
            )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(f"vLLM exceeded the {timeout:g}s generation budget") from exc
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"vLLM request failed: {exc.stderr.strip()}") from exc
        return json.loads(result.stdout)
