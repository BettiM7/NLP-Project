"""Evidence-stage diagnostics, separate from quiz play and reference annotation."""

from collections import Counter
from copy import deepcopy
import hashlib
import json
import statistics

from mtq.local_test import load_questions
from mtq.retrieval import PassageIndex, context_prompt
from mtq.solving import build_prompt


CONDITIONS = ['direct', 'old_rag', 'rich_rag', 'oracle', 'source_withheld_rag']


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_diagnostic(root):
    manifest = json.loads((root / 'local_test/evaluation/rag-diagnostic.json').read_text())
    checks = {
        'source_sha256': 'local_test/round2_text.jsonl',
        'plan_sha256': 'local_test/evaluation/rag-diagnostic-plan.json',
        'review_sha256': 'local_test/evaluation/rag-evidence-review.json',
        'snapshot_sha256': 'local_test/evaluation/rag-source-snapshot.json',
        'formula_transcriptions_sha256': 'knowledge/diagnostic-formulas.json',
        'corpus_sha256': manifest['corpus_path'],
        'old_corpus_sha256': 'knowledge/broad-development.json',
    }
    for key, path in checks.items():
        if sha256(root / path) != manifest[key]:
            raise ValueError('Frozen diagnostic input changed: ' + path)
    split = json.loads((root / 'local_test/evaluation/splits.json').read_text())
    blocked = {q['question_id'] for k in ['held_out', 'quarantined'] for q in split[k]}
    lookup = {q['question_id']: q for q in load_questions(root / checks['source_sha256'])}
    corpus = PassageIndex(root / manifest['corpus_path'])
    old = PassageIndex(root / 'knowledge/broad-development.json')
    by_id = {p['id']: p for p in corpus.passages}
    seen, cases = set(), []
    for ref in manifest['questions']:
        qid = ref['question_id']
        if qid in seen or qid in blocked or not ref['support_ids']:
            raise ValueError('Duplicate, protected, or unsupported diagnostic case')
        seen.add(qid)
        q = lookup[qid]
        if sum(o['text'] == ref['answer_text'] for o in q['options']) != 1:
            raise ValueError('Reference must match exactly one option text')
        support = [by_id[pid] for pid in ref['support_ids']]
        if len({p['source_url'] for p in support}) != 1:
            raise ValueError('Withheld-source diagnostic assumes one supporting source article')
        # Only these fields reach model prompt construction; references remain separate.
        public = {'question_id': qid, 'category': q['category'], 'text': q['text'],
                  'options': deepcopy(q['options'])}
        cases.append((public, ref))
    return manifest, cases, old, corpus


def prepare(question, reference, condition, old, rich):
    oracle_lookup = {p['id']: p for p in rich.passages}
    oracle = [oracle_lookup[pid] for pid in reference['support_ids']]
    support_ids = set(reference['support_ids'])
    old_ids = set(reference['old_support_ids'])
    if condition == 'direct':
        return build_prompt(question), {'context_ids': [], 'annotated_any_hit': None, 'annotated_all_hit': None}
    if condition == 'oracle':
        hits, expected = oracle, support_ids
    elif condition == 'old_rag':
        hits, expected = old.search(question, top_k=5), old_ids
    elif condition in {'rich_rag', 'source_withheld_rag'}:
        withheld = {p['source_url'] for p in oracle} if condition == 'source_withheld_rag' else set()
        hits = rich.search(question, top_k=5, excluded_source_urls=withheld)
        expected = set() if withheld else support_ids
    else:
        raise ValueError('Unknown condition')
    selected = {p['id'] for p in hits}
    metadata = {'context_ids': [p['id'] for p in hits], 'passages': hits,
                'mapped_evidence_available': bool(expected),
                'annotated_any_hit': bool(selected & expected) if expected else None,
                'annotated_all_hit': expected <= selected if expected else None,
                'source_withheld': condition == 'source_withheld_rag'}
    return context_prompt(question, hits) if hits else build_prompt(question), metadata


def summarize(rows):
    result = []
    for order, condition in sorted({(r['order'], r['condition']) for r in rows}):
        group = [r for r in rows if (r['order'], r['condition']) == (order, condition)]
        counts = Counter(r['outcome'] for r in group)
        covered = [r for r in group if r.get('mapped_evidence_available')]
        result.append({'order': order, 'condition': condition, 'attempts': len(group),
                       'outcomes': dict(counts), 'reference_match_fraction': counts['correct'] / len(group),
                       'mapped_evidence_cases': len(covered),
                       'annotated_any_hit_fraction_when_available': sum(bool(r.get('annotated_any_hit')) for r in covered) / len(covered) if covered else None,
                       'annotated_all_hit_fraction_when_available': sum(bool(r.get('annotated_all_hit')) for r in covered) / len(covered) if covered else None,
                       'median_seconds': statistics.median(r['elapsed_seconds'] for r in group),
                       'max_seconds': max(r['elapsed_seconds'] for r in group)})
    return result
