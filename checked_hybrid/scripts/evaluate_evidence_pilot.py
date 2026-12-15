"""One frozen development run. No quiz access, retry, or closed-book fallback."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import statistics
import time
import urllib.request

from mtq.evidence_sufficiency import EvidenceReader
from mtq.ollama import OllamaClient

ROOT=Path(__file__).resolve().parents[1]
DIGEST='d63f830f28d515fefea546f213fca7a75e9dd5176ef51a6deabc952d1c99a911'
CONDITIONS=['sufficient','related_insufficient','conflicting','irrelevant','retrieved']


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def bundles(suite,retrieval,corpus):
    rng=random.Random(2026120103); rows=[]
    hits={r['id']:r['passages'] for r in retrieval['rows']}
    for case in suite['cases']:
        if case['split']!='development':continue
        root='Documentary film' if case['category']=='science_nature' else 'Astronomy'
        other=next(p for p in corpus if p['title'].split(' / ')[0]==root and len(p['text'])>=80)
        for condition in CONDITIONS:
            inputs={'sufficient':[case['support'],case['unrelated']],
                    'related_insufficient':[case['partial'],case['unrelated']],
                    'conflicting':[case['support'],case['counter_statement']],
                    'irrelevant':[case['unrelated'],other],
                    'retrieved':hits[case['id']]}[condition]
            sources=[dict(p) for p in inputs];rng.shuffle(sources)
            passages=[{'id':f'P{i+1}','text':p['text']} for i,p in enumerate(sources)]
            rows.append({'id':case['id'],'condition':condition,'question':case['question'],
                         'expected_option_id':case['expected_option_id'],
                         'expected_status':condition if condition!='retrieved' else None,
                         'passages':passages,'source_mapping':{p['id']:s for p,s in zip(passages,sources)}})
    rng.shuffle(rows)
    return rows


def summarize(rows):
    controlled=[r for r in rows if r['condition']!='retrieved']
    positives=[r for r in controlled if r['condition']=='sufficient']
    negatives=[r for r in controlled if r['condition']!='sufficient']
    actual=[r for r in rows if r['condition']=='retrieved']
    accepted=lambda r:r.get('result',{}).get('answer_allowed',False)
    correct=lambda r:accepted(r) and r['result']['option_id']==r['expected_option_id']
    errors=sum('error' in r for r in rows)
    invalid=sum(r.get('result',{}).get('status')=='invalid' for r in rows)
    false=sum(accepted(r) for r in negatives)
    return {'attempts':len(rows),'distinct_questions':len({r['id'] for r in rows}),
            'reserved_queries_run':0,'confusion':dict(Counter(r['condition']+' -> '+r.get('result',{}).get('status','error') for r in controlled)),
            'controlled_status_correct':sum(r.get('result',{}).get('status')==r['expected_status'] for r in controlled),
            'controlled_total':len(controlled),'sufficient_correct':sum(correct(r) for r in positives),
            'sufficient_total':len(positives),'negative_total':len(negatives),'accepted_false_sufficiency':false,
            'raw_false_sufficiency':sum(_raw_status(r)=='sufficient' for r in negatives),
            'retrieved_total':len(actual),'retrieved_answered':sum(accepted(r) for r in actual),
            'retrieved_correct':sum(correct(r) for r in actual),
            'invalid':invalid,'runtime_errors':errors,
            'median_seconds':statistics.median(r['elapsed_seconds'] for r in rows) if rows else None,
            'max_seconds':max((r['elapsed_seconds'] for r in rows),default=None),
            'pilot_gate_passed':len(rows)==60 and sum(correct(r) for r in positives)>=10 and false<=1 and errors==0 and invalid==0}


def _raw_status(row):
    try:return json.loads(row.get('result',{}).get('raw_response','{}')).get('status')
    except (ValueError,AttributeError):return None


def main():
    folder=ROOT/'local_test_results'
    if list(folder.glob('evidence-sufficiency-dev-v1-*.json')):raise RuntimeError('Preserve the original run; do not rerun for a score')
    suite_path=ROOT/'local_test/evaluation/evidence-sufficiency-pilot-v1.json'
    retrieval_path=folder/'evidence-sufficiency-pilot-v1.retrieval.json'
    suite=json.loads(suite_path.read_text());retrieval=json.loads(retrieval_path.read_text())
    assert digest(suite_path)==retrieval['suite_sha256']
    corpus_path=ROOT/suite['corpus_path'];assert digest(corpus_path)==suite['corpus_sha256']
    schedule=bundles(suite,retrieval,json.loads(corpus_path.read_text()))
    assert len(schedule)==60 and len({r['id'] for r in schedule})==12
    bundle_path=folder/'evidence-sufficiency-dev-v1.bundles.json'
    if bundle_path.exists():raise RuntimeError('Frozen bundle schedule exists')
    bundle_path.write_text(json.dumps(schedule,ensure_ascii=False,indent=2)+'\n')
    files=[*sorted((ROOT/'src/mtq').rglob('*.py')),suite_path,retrieval_path,bundle_path,Path(__file__).resolve(),
           ROOT/'scripts/build_evidence_pilot.py',ROOT/'scripts/prepare_evidence_pilot.py',
           ROOT/'docs/evidence-sufficiency-pilot.md',ROOT/'pyproject.toml',ROOT/'uv.lock']
    protected=[*folder.glob('live*.jsonl'),*sorted((ROOT/'team_data').rglob('*')),corpus_path,
               ROOT/'knowledge/retrieval-v4-config.json',*folder.glob('math-coverage-v4-*.json')]
    config=json.loads((ROOT/'knowledge/retrieval-v4-config.json').read_text())
    protected.extend((ROOT/config['cache_path']).glob('documents.npy'))
    protected.extend((ROOT/config['cache_path']).glob('metadata.json'))
    protected=[p for p in protected if p.is_file()]
    frozen={str(p.relative_to(ROOT)):digest(p) for p in files}
    historical={str(p.relative_to(ROOT)):digest(p) for p in protected}
    options={'temperature':0,'seed':42,'num_ctx':4096,'num_predict':384}
    client=OllamaClient('qwen3.5:9b',think=False,options=options)
    with urllib.request.urlopen(client.base_url+'/api/tags',timeout=10) as response:tags=json.load(response)
    identity=next(m for m in tags['models'] if m['name']==client.model)
    assert identity['digest']==DIGEST
    path=folder/('evidence-sufficiency-dev-v1-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'.json')
    normalize=lambda s:' '.join(s.casefold().split())
    known=set()
    for line in (ROOT/'team_data/question_catalog.jsonl').read_text().splitlines():
        record=json.loads(line); text=record.get('text',record.get('question',{}).get('text',''))
        if text:known.add(normalize(text))
    overlaps=[r['id'] for r in suite['cases'] if normalize(r['question']['text']) in known]
    report={'exact_archive_overlap_ids':overlaps,'status':'running','model_identity':identity,'options':options,'think':False,'deadline_seconds':28.5,
            'frozen_sha256':frozen,'protected_sha256':historical,'rows':[]}
    save=lambda:path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    save();client.generate('Return the word ready.',timeout=120)
    reader=EvidenceReader(client)
    for item in schedule:
        row={k:v for k,v in item.items() if k not in {'passages','source_mapping','question'}}
        start=time.monotonic()
        try:
            row['result']=reader.assess(item['question'],item['passages'],timeout=28.5)
            row['metadata']=dict(client.last_metadata)
        except Exception as error:row['error']=f'{type(error).__name__}: {error}'
        row['elapsed_seconds']=time.monotonic()-start
        report['rows'].append(row);report['summary']=summarize(report['rows']);save()
        print(f"{len(report['rows'])}/60 {row['id']} {row['condition']} {row.get('result',{}).get('status',row.get('error'))}",flush=True)
    report['changed_frozen']=[p for p,h in frozen.items() if digest(ROOT/p)!=h]
    report['changed_protected']=[p for p,h in historical.items() if digest(ROOT/p)!=h]
    report['status']='complete';save()
    print(json.dumps(report['summary']));print(path)


if __name__=='__main__':main()
