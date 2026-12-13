"""Use a verified public-document snapshot for optional local subject recovery.

The frozen dense retriever remains untouched. Extra passages are used only by
the local lexical subject-recovery arm; no network client is constructed here.
"""
import hashlib,json
from pathlib import Path
from types import SimpleNamespace
from mtq.checked_hybrid import CheckedHybridSolver
from mtq.evidence_admission import BaselineRecorder
from mtq.evidence_admission_v2 import AdmittedRecoverySolver
from mtq.evidence_recovery import EvidenceRecoverySolver
from mtq.recovery_runtime_local import LocalOnlyRecoveryRetriever


def load_snapshot(root,manifest_path):
    root=Path(root).resolve();manifest_path=Path(manifest_path).resolve()
    manifest=json.loads(manifest_path.read_text())
    relative=Path(manifest['corpus_path'])
    if relative.is_absolute():raise ValueError('Snapshot corpus path must be relative')
    path=(root/relative).resolve()
    if root not in path.parents:raise ValueError('Snapshot corpus must stay inside project')
    payload=path.read_bytes()
    if hashlib.sha256(payload).hexdigest()!=manifest['corpus_sha256']:raise ValueError('Snapshot corpus changed')
    passages=json.loads(payload);articles={a['source_url']:a for a in manifest['articles']}
    if not isinstance(passages,list) or len(passages)!=manifest['passages']:raise ValueError('Snapshot passage count changed')
    ids=set()
    for passage in passages:
        if not isinstance(passage,dict) or not isinstance(passage.get('id'),str) or passage['id'] in ids:
            raise ValueError('Snapshot needs unique passage identities')
        ids.add(passage['id']);article=articles.get(passage.get('source_url'))
        if (not article or not article['source_url'].startswith('https://en.wikipedia.org/w/index.php?oldid=')
                or passage.get('article_text_sha256')!=article['text_sha256']
                or passage.get('license')!=article['license'] or not isinstance(passage.get('text'),str)
                or not passage['text'].strip() or not isinstance(passage.get('title'),str)):
            raise ValueError('Missing source provenance in snapshot passage')
    return passages


def build_cached_local_recovery(client,local_retriever,root,manifest_path):
    extras=load_snapshot(root,manifest_path)
    combined={p['id']:p for p in local_retriever.index.passages}
    for passage in extras:
        if passage['id'] in combined and combined[passage['id']]!=passage:
            raise ValueError('Conflicting passage identities in overlay')
        combined[passage['id']]=passage
    baseline=BaselineRecorder(CheckedHybridSolver(client,local_retriever))
    index=SimpleNamespace(passages=list(combined.values()))
    candidate=EvidenceRecoverySolver(baseline,client,LocalOnlyRecoveryRetriever(index))
    return AdmittedRecoverySolver(candidate,baseline,client)
