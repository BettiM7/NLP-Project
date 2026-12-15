"""Run one vLLM request so the parent can enforce the wall-clock deadline."""

import json
import sys

from .vllm import server_request


def main():
    request = json.load(sys.stdin)
    try:
        response = server_request(
            "/chat/completions", base_url=request["base_url"], payload=request["payload"],
        )
    except (ConnectionError, RuntimeError) as exc:
        sys.exit(str(exc))
    content = response["choices"][0]["message"].get("content")
    if not isinstance(content, str) or not content.strip():
        sys.exit("vLLM returned no answer text; check the token budget and reasoning parser")
    print(json.dumps(content))


if __name__ == "__main__":
    main()
