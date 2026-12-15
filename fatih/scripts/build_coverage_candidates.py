"""Build isolated full-source/section-balanced candidates; reuse v4 embeddings."""
import argparse
import json
from pathlib import Path
import numpy as np

from mtq.corpus import article_chunks
from mtq.coverage_candidates import section_balanced
from mtq.embeddings import EmbeddingClient
from mtq.improved_retrieval import eligible
from mtq.selective_v4 import load_index_v4
from scripts.evaluate_evidence_pilot import ROOT, digest

FOLDER = ROOT / 'local_corpus/coverage-v1'


def frozen_write(path, value):
    payload = json.dumps(value, ensure_ascii=False, indent=2)+'\n'
    if path.exists() and path.read_text() != payload:
        raise ValueError('Existing candidate changed: '+str(path))
    if not path.exists():
        path.write_text(payload)


def prepare():
    config, metadata, old = load_index_v4(ROOT)
    full = {p['id']: p for p in old.passages}
    selected, source_ids, source_hashes = [], set(), {}
    for article in metadata['articles']:
        path = ROOT / article['cache_path']
        if digest(path) != article['cache_sha256']:
            raise ValueError('Source snapshot changed')
        source_hashes[article['cache_path']] = article['cache_sha256']
        raw = json.loads(path.read_text())
        chunks = [p for p in article_chunks(raw, category=article['category']) if eligible(p)]
        source_ids.add(f"wiki-{raw['page_id']}-{raw['revision_id']}")
        for p in chunks:
            if p['id'] in full and full[p['id']]['text'] != p['text']:
                raise ValueError('Same ID has different source text')
            full.setdefault(p['id'], p)
        selected.extend(section_balanced(chunks))
    # Retain inherited documents not among the 120 reconstructed snapshots.
    balanced = [p for p in old.passages if p['document_id'] not in source_ids]+selected
    FOLDER.mkdir(parents=True, exist_ok=True)
    frozen_write(FOLDER/'full.json', list(full.values()))
    frozen_write(FOLDER/'balanced.json', balanced)
    plan = {'version': 'coverage-v1', 'selection_uses_questions': False,
            'embedding_digest': config['embedding_digest'],
            'parent_config_sha256': digest(ROOT/'knowledge/retrieval-v4-config.json'),
            'source_sha256': source_hashes,
            'code_sha256': {p: digest(ROOT/p) for p in ['src/mtq/coverage_candidates.py',
                             'scripts/build_coverage_candidates.py', 'src/mtq/corpus.py',
                             'src/mtq/improved_retrieval.py']},
            'corpus_sha256': {arm: digest(FOLDER/f'{arm}.json') for arm in ['full','balanced']},
            'passages': {'v4': len(old.passages), 'full': len(full), 'balanced': len(balanced)},
            'notes': ['Full is v4 plus all eligible chunks of its120 general-topic snapshots.',
                      'Balanced replaces these120 documents with up to64 section-distributed chunks each.',
                      'No discovery-cache documents added. No production files changed.']}
    frozen_write(FOLDER/'plan.json', plan)
    return config, metadata, old, full, balanced, plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--embed', action='store_true', help='Call localhost Ollama for missing document vectors')
    args = parser.parse_args()
    config, metadata, old, full, balanced, plan = prepare()
    print(json.dumps(plan['passages']), flush=True)
    if not args.embed:
        return
    client = EmbeddingClient()
    identity = client.validate_identity(config['embedding_digest'])
    vectors = {p['id']: v for p,v in zip(old.passages, old.vectors)}
    missing = [p for p in full.values() if p['id'] not in vectors]
    for begin in range(0, len(missing), 32):
        group = missing[begin:begin+32]
        path = FOLDER/f'fresh-{begin:05d}.npy'
        ids_path = FOLDER/f'fresh-{begin:05d}.json'
        ids = [p['id'] for p in group]
        if path.exists():
            cache = json.loads(ids_path.read_text())
            if cache['ids'] != ids or cache['sha256'] != digest(path):
                raise ValueError('Cached vector batch changed')
            matrix = np.load(path, allow_pickle=False)
        else:
            matrix = client.embed(['search_document: '+p['title']+'\n'+p['text'] for p in group], timeout=90)
            np.save(path, matrix, allow_pickle=False)
            frozen_write(ids_path, {'ids':ids, 'sha256':digest(path)})
        if matrix.shape != (len(group), old.vectors.shape[1]) or not np.isfinite(matrix).all():
            raise ValueError('Invalid embedding batch')
        for p,v in zip(group,matrix):
            vectors[p['id']] = v
        if begin % 320 == 0 or begin+32 >= len(missing):
            print('New embeddings',min(begin+32,len(missing)),'/',len(missing),flush=True)
    for arm, passages in [('full',list(full.values())),('balanced',balanced)]:
        path = FOLDER/f'{arm}.npy'
        matrix = np.asarray([vectors[p['id']] for p in passages],dtype=np.float32)
        if path.exists():
            if not np.array_equal(np.load(path,allow_pickle=False),matrix):
                raise ValueError('Existing candidate vectors changed')
        else:
            np.save(path,matrix,allow_pickle=False)
        frozen_write(FOLDER/f'{arm}.manifest.json', {
            'plan_sha256':digest(FOLDER/'plan.json'), 'corpus_sha256':plan['corpus_sha256'][arm],
            'documents_sha256':digest(path), 'embedding_identity':identity,
            'passage_ids':[p['id'] for p in passages]})
    print('Candidate vectors complete',flush=True)


if __name__=='__main__':
    main()
