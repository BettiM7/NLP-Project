"""Deterministic paragraph chunks from cached, attributed source snapshots."""

import hashlib
import json
import re


def article_chunks(article, *, category, max_chars=1200):
    """Keep source wording; stable paragraph/part IDs, no quiz labels or summaries."""
    heading = article['title']
    result = []
    for paragraph_index, paragraph in enumerate(article['text'].splitlines()):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if paragraph.startswith('=='):
            heading = paragraph.strip('= ').strip()
            continue
        if len(paragraph) < 35:
            continue
        # Pack sentences; exceptionally long sentences split at spaces without dropping words.
        pieces = re.split(r'(?<=[.!?])\s+', paragraph)
        chunks, current = [], ''
        for sentence in pieces:
            words = [part for word in sentence.split() for part in
                     ([word] if len(word) <= max_chars else
                      [word[i:i+max_chars] for i in range(0, len(word), max_chars)])]
            for word in words:
                if current and len(current) + len(word) + 1 > max_chars:
                    chunks.append(current)
                    current = ''
                current = (current + ' ' + word).strip()
        if current:
            chunks.append(current)
        for part, text in enumerate(chunks):
            result.append({'id': f"wiki-{article['page_id']}-{article['revision_id']}-p{paragraph_index}-{part}",
                           'document_id': f"wiki-{article['page_id']}-{article['revision_id']}",
                           'category': category, 'title': article['title'] + ' / ' + heading,
                           'heading': heading, 'paragraph_index': paragraph_index, 'part': part,
                           'source_url': article['source_url'] + '?oldid=' + str(article['revision_id']),
                           'license': article['license'], 'text': text})
    return result


def load_snapshot(root):
    manifest = json.loads((root / 'local_test/evaluation/rag-source-snapshot.json').read_text())
    articles = {}
    for row in manifest['articles']:
        path = root / row['cache_path']
        if hashlib.sha256(path.read_bytes()).hexdigest() != row['cache_sha256']:
            raise ValueError('Source cache changed: ' + str(path))
        article = json.loads(path.read_text())
        if hashlib.sha256(article['text'].encode()).hexdigest() != row['text_sha256']:
            raise ValueError('Source text hash mismatch')
        articles[row['requested_title']] = article
    return articles
