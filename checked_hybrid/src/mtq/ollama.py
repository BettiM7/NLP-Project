"""Ollama client with a wall-clock deadline on generation."""

import json
import subprocess
import sys


class OllamaClient:
    def __init__(self, model: str, base_url: str = "http://127.0.0.1:11434", *, think: bool = False, options: dict | None = None):
        if not model.strip():
            raise ValueError("Set an Ollama model name first")
        if not isinstance(think, bool):
            raise ValueError("think must be a boolean")
        self.think = think
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.options = dict(options or {})
        self.last_metadata = {}

    def generate(self, prompt: str, *, timeout: float = 120, format_schema: dict | None = None) -> str:
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.last_metadata = {}
        request = {"base_url": self.base_url, "model": self.model, "prompt": prompt, "think": self.think}
        if self.options:
            request['options'] = self.options
        if format_schema is not None:
            request["format"] = format_schema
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
        result = json.loads(process.stdout)
        self.last_metadata = result.get('metadata', {})
        return result['response']
