"""Isolated HTTP request so the caller can enforce a total time budget."""

import json
import sys

import requests


def main():
    request = json.load(sys.stdin)
    payload = {"model": request["model"], "prompt": request["prompt"],
               "stream": False, "think": request["think"]}
    if "format" in request:
        payload["format"] = request["format"]
    if "num_predict" in request:
        payload["options"] = {"num_predict": request["num_predict"]}
    response = requests.post(
        f'{request["base_url"]}/api/generate',
        json=payload,
        timeout=120,
    )
    response.raise_for_status()
    print(json.dumps({"response": response.json()["response"]}))


if __name__ == "__main__":
    main()
