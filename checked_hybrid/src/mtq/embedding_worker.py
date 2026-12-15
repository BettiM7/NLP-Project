"""Only the local embedding HTTP request; parent enforces wall-clock timeout."""

import json
import sys
import requests


def main():
    request = json.load(sys.stdin)
    response = requests.post(request['base_url'] + '/api/embed', json={
        'model': request['model'], 'input': request['input'],
        'truncate': False, 'keep_alive': '30m'}, timeout=120)
    response.raise_for_status()
    print(json.dumps({'embeddings': response.json()['embeddings']}))


if __name__ == '__main__':
    main()
