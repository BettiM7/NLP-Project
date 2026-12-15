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
    if 'options' in request:
        payload['options'] = request['options']
    response = requests.post(
        f'{request["base_url"]}/api/generate',
        json=payload,
        timeout=120,
    )
    response.raise_for_status()
    result = response.json()
    metadata_keys = ['done', 'done_reason', 'total_duration', 'load_duration',
                     'prompt_eval_count', 'prompt_eval_duration', 'eval_count', 'eval_duration']
    print(json.dumps({'response': result['response'],
                      'metadata': {key: result[key] for key in metadata_keys if key in result}}))


if __name__ == "__main__":
    main()
