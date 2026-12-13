"""One frozen paired retrieval comparison. No answering model or course API."""
import json
import time
from collections import Counter
import numpy as np

from mtq.embeddings import EmbeddingClient
from mtq.improved_retrieval import ImprovedIndex, query_text
from mtq.selective_v4 import HybridRetrieverV4, load_index_v4
from scripts.build_coverage_candidates import FOLDER
from scripts.evaluate_evidence_pilot import ROOT, digest


def candidate(arm):
    manifest=json.loads((FOLDER/f'{arm}.manifest.json').read_text())
    if digest(FOLDER/'plan.json')!=manifest['plan_sha256']:
        raise ValueError('Candidate plan changed')
    if digest(FOLDER/f'{arm}.json')!=manifest['corpus_sha256'] or digest(FOLDER/f'{arm}.npy')!=manifest['documents_sha256']:
        raise ValueError('Candidate corpus/vectors changed')
    passages=json.loads((FOLDER/f'{arm}.json').read_text())
    index=ImprovedIndex(passages,np.load(FOLDER/f'{arm}.npy',allow_pickle=False))
    if [p['id'] for p in index.passages]!=manifest['passage_ids']:
        raise ValueError('Candidate passage order changed')
    return index


def main():
    target=ROOT/'local_test_results/coverage-v1.retrieval.json'
    if target.exists():
        raise RuntimeError('Retain first comparison; do not rerun for a better result')
    suite_path=ROOT/'local_test/evaluation/coverage-v1.json'
    suite=json.loads(suite_path.read_text())
    if suite['source_plan_sha256']!=digest(FOLDER/'plan.json'):
        raise ValueError('Suite source plan changed')
    config,_,old=load_index_v4(ROOT)
    embed=EmbeddingClient();identity=embed.validate_identity(config['embedding_digest'])
    indexes={'v4':old,'full':candidate('full'),'balanced':candidate('balanced')}
    retrievers={arm:HybridRetrieverV4(index,embed) for arm,index in indexes.items()}
    embed.embed(['search_query: warmup'],timeout=120)
    protected_paths=[ROOT/'knowledge/retrieval-v4-config.json', ROOT/config['corpus_path'],
                     ROOT/config['cache_path']/'documents.npy',ROOT/'knowledge/typed-text-bound-v2-qualification.json']
    q=json.loads(protected_paths[-1].read_text())
    protected_paths.extend(ROOT/p for p in q['code_sha256'])
    protected={str(p.relative_to(ROOT)):digest(p) for p in protected_paths}
    report={'version':'coverage-v1','status':'running','suite_sha256':digest(suite_path),
            'protocol_sha256':digest(ROOT/'docs/coverage-v1-protocol.md'),
            'script_sha256':digest(ROOT/'scripts/evaluate_coverage_retrieval.py'),
            'embedding_identity':identity,'protected_sha256':protected,
            'reserved_queries':0,'answer_model_calls':0,'course_api_calls':0,'rows':[]}
    def save():target.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    save()
    for n,case in enumerate(suite['cases']):
        question=case['question'];start=time.monotonic()
        try:
            vector=embed.embed(['search_query: '+query_text(question)],timeout=5)[0]
            embedding_seconds=time.monotonic()-start
            arms=list(indexes);arms=arms[n%3:]+arms[:n%3]
            for arm in arms:
                index=indexes[arm];start=time.monotonic()
                hits=retrievers[arm].rank(question,vector,top_k=20)
                rank_seconds=time.monotonic()-start
                expected=set(case['support_ids']);ids=[p['id'] for p in hits]
                report['rows'].append({'id':case['id'],'category':case['category'],'stratum':case['stratum'],
                    'arm':arm,'support_available':expected<={p['id'] for p in index.passages},
                    'hit5':bool(expected & set(ids[:5])),'hit20':bool(expected & set(ids)),
                    'support_rank':next((i+1 for i,pid in enumerate(ids) if pid in expected),None),
                    'embedding_seconds':embedding_seconds,'ranking_seconds':rank_seconds,
                    'warm_retrieval_seconds':embedding_seconds+rank_seconds,'passages':hits})
        except Exception as error:
            report['error']={'id':case['id'],'error':f'{type(error).__name__}: {error}'}
            report['status']='failed';save();raise
        save();print(n+1,case['id'],[(r['arm'],r['hit5']) for r in report['rows'][-3:]],flush=True)
    summary={}
    for arm in indexes:
        rows=[r for r in report['rows'] if r['arm']==arm]
        summary[arm]={'cases':len(rows),'available':sum(r['support_available'] for r in rows),
            'hit5':sum(r['hit5'] for r in rows),'hit20':sum(r['hit20'] for r in rows),
            'max_warm_retrieval_seconds':max(r['warm_retrieval_seconds'] for r in rows),
            'by_stratum':{s:{'cases':sum(r['stratum']==s for r in rows),'hit5':sum(r['hit5'] for r in rows if r['stratum']==s)} for s in ['indexed','omitted']},
            'by_category':{cat:sum(r['hit5'] for r in rows if r['category']==cat) for cat in sorted({r['category'] for r in rows})}}
    lookup={(r['id'],r['arm']):r for r in report['rows']}
    lost=[c['id'] for c in suite['cases'] if c['stratum']=='indexed' and lookup[c['id'],'v4']['hit5'] and not lookup[c['id'],'full']['hit5']]
    gates={'full_support_available':summary['full']['available']==24,
           'omitted_hits_at_least4':summary['full']['by_stratum']['omitted']['hit5']>=4,
           'no_parent_indexed_hit_lost':not lost,
           'maximum_warm_retrieval_under2s':summary['full']['max_warm_retrieval_seconds']<2}
    report.update(summary=summary,gates=gates,screen_passed=all(gates.values()),lost_parent_indexed_hits=lost,
                  changed_protected=[p for p,h in protected.items() if digest(ROOT/p)!=h],status='complete')
    if report['changed_protected']:raise ValueError('Protected artifact changed')
    save();print(json.dumps({'summary':summary,'gates':gates},indent=2))


if __name__=='__main__':main()
