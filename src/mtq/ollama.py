"""Ollama client with a wall-clock deadline on generation."""

import json
import subprocess
import sys

import requests


def pull_model(model: str, base_url: str) -> None:
    """Download a model on the Ollama server and wait for it to finish."""
    try:
        with requests.post(f"{base_url.rstrip('/')}/api/pull", json={"model": model},
                           stream=True, timeout=(5, 120)) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line:
                    continue
                event = json.loads(line)
                if event.get("error"):
                    raise RuntimeError(f"Ollama could not pull {model}: {event['error']}")
                if event.get("status") == "success":
                    return
    except (requests.RequestException, ValueError) as exc:
        raise RuntimeError(f"Ollama model pull failed for {model} ({type(exc).__name__})") from None
    raise RuntimeError(f"Ollama ended the pull for {model} before reporting success")


def copy_model(source: str, destination: str, base_url: str) -> None:
    """Give an installed Ollama model another local name."""
    try:
        response = requests.post(f"{base_url.rstrip('/')}/api/copy",
                                 json={"source": source, "destination": destination}, timeout=10)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(f"Ollama could not copy {source} to {destination}: {exc}") from exc


class OllamaClient:
    def __init__(self, model: str, base_url: str = "http://127.0.0.1:11434", *,
                 think: bool = False, keep_alive: str | int | None = None,
                 allow_default_thinking: bool = False, context_length: int | None = None,
                 stream: bool = False):
        if not model.strip():
            raise ValueError("Set an Ollama model name first")
        if not isinstance(think, bool):
            raise ValueError("think must be a boolean")
        self.think = think
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.keep_alive = keep_alive
        self.allow_default_thinking = allow_default_thinking
        self.context_length = context_length
        self.stream = stream

    def _model_request(self):
        request = {"base_url": self.base_url, "model": self.model}
        if self.keep_alive is not None:
            request["keep_alive"] = self.keep_alive
        if self.context_length is not None:
            request["num_ctx"] = self.context_length
        return request

    def preload(self, *, timeout: float = 90):
        """Load model weights using Ollama's empty generate request."""
        self._run_request(self._model_request(), timeout)

    def loaded_model(self):
        try:
            response = requests.get(f"{self.base_url}/api/ps", timeout=3)
            response.raise_for_status()
            return next((model for model in response.json().get("models", [])
                         if model.get("name", "").casefold() == self.model.casefold()), None)
        except (requests.RequestException, ValueError) as exc:
            raise RuntimeError(f"Could not read Ollama residency ({type(exc).__name__})") from exc

    def generate(self, prompt: str, *, timeout: float = 120, format_schema: dict | None = None,
                 max_tokens: int | None = None, temperature: float | None = None,
                 seed: int | None = None) -> str:
        return self.generate_with_metadata(prompt, timeout=timeout, format_schema=format_schema,
                                           max_tokens=max_tokens, temperature=temperature,
                                           seed=seed)["response"]

    def generate_with_metadata(self, prompt: str, *, timeout: float = 120,
                               format_schema: dict | None = None, max_tokens: int | None = None,
                               temperature: float | None = None, seed: int | None = None) -> dict:
        request = self._model_request()
        request.update(prompt=prompt, think=self.think)
        if self.stream:
            request["stream"] = True
        if self.think and self.allow_default_thinking:
            request["allow_default_thinking"] = True
        if format_schema is not None:
            request["format"] = format_schema
        if max_tokens is not None:
            request["num_predict"] = max_tokens
        if temperature is not None:
            request["temperature"] = temperature
        if seed is not None:
            request["seed"] = seed
        return self._run_request(request, timeout)

    def _run_request(self, request, timeout):
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        try:
            process = subprocess.run(
                [sys.executable, "-m", "mtq.ollama_worker"],
                input=json.dumps(request), text=True, capture_output=True,
                timeout=timeout, check=True,
            )
        except subprocess.TimeoutExpired as exc:
            error = TimeoutError(f"Ollama exceeded the {timeout:g}s request budget")
            if request.get("stream"):
                error.progress = _last_stream_progress(exc.output)
            raise error from exc
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"Ollama request failed: {exc.stderr.strip()}") from exc
        return json.loads(process.stdout.splitlines()[-1] if request.get("stream") else process.stdout)


def _last_stream_progress(output):
    for line in reversed((output or b"").splitlines()):
        try:
            message = json.loads(line)
        except (UnicodeError, ValueError):
            continue
        if "progress" in message:
            return message["progress"]
    return {}
