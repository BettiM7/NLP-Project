"""Fetch short Wikipedia extracts in a separately time-limited process."""
import json
import sys

import requests


def main():
    query = json.load(sys.stdin)['query']
    response = requests.get(
        'https://en.wikipedia.org/w/api.php',
        params={'action': 'query', 'generator': 'search', 'gsrsearch': query,
                'gsrlimit': 3, 'prop': 'extracts', 'exintro': 1,
                'explaintext': 1, 'format': 'json', 'formatversion': 2},
        headers={'User-Agent': 'USI-MTQ-quiz-research/1.0 (educational project; Python requests)'},
        timeout=4,
    )
    response.raise_for_status()
    data = response.json()
    if 'error' in data:
        raise RuntimeError('Wikipedia API returned an error')
    pages = data.get('query', {}).get('pages', [])
    print(json.dumps([{'title': p['title'], 'extract': p.get('extract', '')[:2000]}
                      for p in sorted(pages, key=lambda p: p.get('index', 0))]))


if __name__ == '__main__':
    main()
