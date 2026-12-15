"""Frozen compact contract checks and matched-prompt exposed-data ablation."""
import argparse
import json
import random
import time
import urllib.request
from mtq.compact_hybrid_v2 import CompactReader,should_retrieve,combine_decisions
from mtq.ollama import OllamaClient
from scripts.evaluate_evidence_pilot import ROOT,digest,DIGEST

OPTIONS={'temperature':0,'seed':42,'num_ctx':4096,'num_predict':1024}


def summary(rows):
    accepted=lambda r:r.get('result',{}).get('answer_allowed',False)
    correct=sum(accepted(r) and r['result']['option_id']==r['expected_option_id'] for r in rows)
    wrong=sum(accepted(r) and r['result']['option_id']!=r['expected_option_id'] for r in rows)
    return {'cases':len(rows),'correct':correct,'wrong':wrong,
        'abstained':sum(not accepted(r) and r.get('result',{}).get('status')!='invalid' and 'error' not in r for r in rows),
        'invalid':sum(r.get('result',{}).get('status')=='invalid' for r in rows),
        'errors':sum('error' in r for r in rows),'conservative_net':correct-wrong,
        'maximum_seconds':max((r['elapsed_seconds'] for r in rows),default=0)}


def contract_cases():
    targets=['cobalt','Thursday','cedar','median','queue','autumn','A "quoted" label',
             r'\theta = \pi / 7','温度 °C','Line one\nLine two','Long label: '+('stable '*200),'α ≤ β / true']
    cases=[]
    for i,target in enumerate(targets):
        for order in range(2):
            texts=[target,'A different entry','An unrelated entry','No label was stored']
            random.Random(f'compact-control-{i}-{order}').shuffle(texts)
            q={'text':f'According to the supplied fictional registry, what is the stored label for entry R{i+1}?',
               'category':'high_school_science','options':[{'id':j,'text':s} for j,s in enumerate(texts)]}
            cases.append({'id':f'contract-{i+1:02d}-{order}','question':q,'expected_option_id':texts.index(target),
                          'passages':[{'id':'P1','text':f'Registry entry R{i+1} has stored label '+json.dumps(target,ensure_ascii=False)+'.'}]})
    return cases


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',choices=['contracts','ablation'],required=True);args=parser.parse_args()
    folder=ROOT/'local_test_results';target=folder/f'compact-hybrid-v2.{args.stage}.json'
    if target.exists():raise RuntimeError('Retain the first run; no retries/replacement')
    contract_path=folder/'compact-hybrid-v2.contracts.json'
    if args.stage=='ablation':
        c=json.loads(contract_path.read_text())
        if c['status']!='complete' or not c['passed']:raise ValueError('Contract checks not passed')
        for p,h in c['frozen_sha256'].items():
            if digest(ROOT/p)!=h:raise ValueError('Contract code changed: '+p)
    paths=['src/mtq/compact_hybrid_v2.py','tests/test_compact_hybrid_v2.py','scripts/evaluate_compact_hybrid_v2.py',
           'docs/compact-hybrid-v2-protocol.md']
    if args.stage=='ablation':paths+=['scripts/live_compact_hybrid_v2.py']
    protected={}
    for sp in ['development','validation']:
        old=json.loads((folder/f'answer-policy-v1.{sp}.run.json').read_text())
        protected.update(old['protected_sha256'])
        protected[f'local_test_results/answer-policy-v1.{sp}.run.json']=digest(folder/f'answer-policy-v1.{sp}.run.json')
    for old_stage in ['contracts','ablation']:
        p=folder/f'compact-hybrid-v1.{old_stage}.json';protected[str(p.relative_to(ROOT))]=digest(p)
    for p,h in protected.items():
        if digest(ROOT/p)!=h:raise ValueError('Protected artifact changed: '+p)
    client=OllamaClient('qwen3.5:9b',think=False,options=OPTIONS)
    with urllib.request.urlopen(client.base_url+'/api/tags',timeout=10) as response:
        identity=next(m for m in json.load(response)['models'] if m['name']==client.model)
    if identity['digest']!=DIGEST:raise ValueError('Model changed')
    report={'status':'running','stage':args.stage,'model_identity':identity,'options':OPTIONS,
            'frozen_sha256':{p:digest(ROOT/p) for p in paths},'protected_sha256':protected,
            'course_api_calls':0,'external_queries':0,'original_reserved_inference':0,'rows':[]}
    save=lambda:target.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    save();client.generate('Return ready.',timeout=120);reader=CompactReader(client)
    if args.stage=='contracts':cases=contract_cases()
    else:
        suite_path=ROOT/'local_test/evaluation/answer-policy-v1.json';suite=json.loads(suite_path.read_text())
        report['input_sha256']={'local_test/evaluation/answer-policy-v1.json':digest(suite_path)}
        contexts={}
        for split in ['development','validation']:
            p=folder/f'answer-policy-v1.{split}.contexts.json'
            report['input_sha256'][str(p.relative_to(ROOT))]=digest(p)
            contexts.update({r['id']:r for r in json.loads(p.read_text())['rows']})
        cases=[{**c,'context':contexts[c['id']]} for c in suite['cases']]
    for i,case in enumerate(cases):
        arms=['contract'] if args.stage=='contracts' else (['knowledge','evidence'] if i%2==0 else ['evidence','knowledge'])
        for arm in arms:
            hits=case.get('context',{}).get('passages',[])
            passages=case['passages'] if arm=='contract' else [] if arm=='knowledge' else [{'id':f'P{j+1}','text':p['text']} for j,p in enumerate(hits)]
            row={'id':case['id'],'arm':arm,'question':case['question'],'expected_option_id':case['expected_option_id'],
                 'passages':passages,'status':'pending'}
            report['rows'].append(row);save();start=time.monotonic()
            try:row['result']=reader.assess(case['question'],passages,timeout=28.5);row['status']='complete'
            except Exception as error:row['status']='error';row['error']=f'{type(error).__name__}: {error}'
            row['elapsed_seconds']=time.monotonic()-start;save()
            print(args.stage,i+1,arm,row.get('result',{}).get('status','error'),flush=True)
            if 'error' in row:
                report['status']='stopped_model_error';save();return
    if args.stage=='contracts':
        s=summary(report['rows']);report['summary']=s
        report['passed']=s['correct']==24 and s['invalid']+s['errors']==0 and s['maximum_seconds']<28.5
    else:
        lookup={(r['id'],r['arm']):r for r in report['rows']};derived=[]
        for case in cases:
            draft=lookup[case['id'],'knowledge'];evidence=lookup[case['id'],'evidence']
            routed=should_retrieve(case['question'],draft['result'])
            result=combine_decisions(draft['result'],evidence['result']) if routed else draft['result']
            elapsed=case['context']['math_seconds']+draft['elapsed_seconds']
            if routed:elapsed+=case['context']['retrieval_seconds']+evidence['elapsed_seconds']
            derived.append({'id':case['id'],'expected_option_id':case['expected_option_id'],'result':result,
                            'lookup_requested':routed,'elapsed_seconds':elapsed})
        report['derived_conditional']=derived
        sums={a:summary([r for r in report['rows'] if r['arm']==a]) for a in ['knowledge','evidence']}
        sums['conditional']=summary(derived);report['summary']=sums
        gates={'both_arms_valid':sum(sums[a]['invalid']+sums[a]['errors'] for a in ['knowledge','evidence'])==0,
               'deadline':max(s['maximum_seconds'] for s in sums.values())<=28.5,
               'net_above_old_strict':sums['conditional']['conservative_net']>12,
               'competitive_net':sums['conditional']['conservative_net']>=sums['knowledge']['conservative_net']-4}
        report.update(gates=gates,passed=all(gates.values()),conditional_lookups=sum(r['lookup_requested'] for r in derived))
    changed=[p for group in ['frozen_sha256','protected_sha256'] for p,h in report[group].items() if digest(ROOT/p)!=h]
    report.update(status='complete',changed_inputs=changed,passed=report['passed'] and not changed)
    save();print(json.dumps({k:report[k] for k in ['stage','summary','passed','changed_inputs']},indent=2))


if __name__=='__main__':main()
