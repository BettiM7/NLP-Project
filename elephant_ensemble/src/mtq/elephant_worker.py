"""Send a structured decision request to a self-hosted vLLM server."""

import json
import sys

from .vllm import server_request


def main():
    payload = json.load(sys.stdin)
    base_url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
    try:
        response = server_request("/systemone", base_url=base_url, payload=payload,
                                  key_env="VLLM_API_KEY")
    except (ConnectionError, RuntimeError) as exc:
        sys.exit(f"{exc}; check the Elephant-1 server model and build")
    print(json.dumps(response))


if __name__ == "__main__":
    main()
