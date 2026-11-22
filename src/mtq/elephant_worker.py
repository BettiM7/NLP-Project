"""Send a structured decision request to vLLM on the notebook's loopback interface."""

import json
import sys

import requests


def main():
    payload = json.load(sys.stdin)
    with requests.Session() as session:
        session.trust_env = False
        try:
            response = session.post("http://127.0.0.1:8000/v1/systemone", json=payload,
                                    timeout=120, allow_redirects=False)
        except requests.RequestException:
            sys.exit("Cannot reach local vLLM at 127.0.0.1:8000")
        if response.status_code != 200:
            sys.exit(f"vLLM /v1/systemone returned HTTP {response.status_code}; check the server model and build")
        print(json.dumps(response.json()))


if __name__ == "__main__":
    main()
