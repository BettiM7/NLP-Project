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


class OllamaClient:
    def __init__(self, model: str, base_url: str = "http://127.0.0.1:11434", *, think: bool = False):
        if not model.strip():
            raise ValueError("Set an Ollama model name first")
        if not isinstance(think, bool):
            raise ValueError("think must be a boolean")
        self.think = think
        self.model = model
        self.base_url = base_url.rstrip("/")

    def generate(self, prompt: str, *, timeout: float = 120, format_schema: dict | None = None,
                 max_tokens: int | None = None) -> str:
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        request = {"base_url": self.base_url, "model": self.model, "prompt": prompt, "think": self.think}
        if format_schema is not None:
            request["format"] = format_schema
        if max_tokens is not None:
            request["num_predict"] = max_tokens
        try:
            process = subprocess.run(
                [sys.executable, "-m", "mtq.ollama_worker"],
                input=json.dumps(request), text=True, capture_output=True,
                timeout=timeout, check=True,
            )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(f"Ollama exceeded the {timeout:g}s generation budget") from exc
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"Ollama request failed: {exc.stderr.strip()}") from exc
        return json.loads(process.stdout)["response"]
