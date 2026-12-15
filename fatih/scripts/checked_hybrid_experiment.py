"""One frozen offline check and user-authorized60-question conditional practice batch."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import statistics
import time
import urllib.request
from dotenv import load_dotenv
from mtq.challenge import ChallengeClient
from mtq.checked_hybrid import CheckedHybridSolver, VERSION, CHECK
from mtq.compact_hybrid_v2 import CompactHybridSolver, CompactReader, validate, prompt, number_sentences
from mtq.embeddings import EmbeddingClient
from mtq.ollama import OllamaClient
from mtq.selective_v4 import HybridRetrieverV4
from mtq.sixty_text_batch import SixtyTextBatch, metrics
from scripts.evaluate_compact_hybrid_v2 import OPTIONS, summary
from scripts.evaluate_evidence_pilot import ROOT, DIGEST, digest
from scripts.evaluate_coverage_retrieval import candidate
from scripts.build_coverage_candidates import FOLDER
from scripts.live_compact_hybrid_v2 import qualify as parent_qualify

FOLDER_OUT = ROOT/'local_test_results'
PREFIX = 'checked-hybrid-v1'
OFFLINE = FOLDER_OUT/f'{PREFIX}.offline.json'
PATHS = ['src/mtq/checked_hybrid.py','src/mtq/sixty_text_batch.py',
         'tests/test_checked_hybrid.py','tests/test_sixty_text_batch.py',
         'scripts/checked_hybrid_experiment.py','docs/checked-hybrid-v1-protocol.md',
         'local_test/evaluation/checked-hybrid-v1.json',
         'src/mtq/compact_hybrid_v2.py','src/mtq/typed_practice.py']


def save(path, obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


def setup():
    model=OllamaClient('qwen3.5:9b',think=False,options=dict(OPTIONS))
    with urllib.request.urlopen(model.base_url+'/api/tags',timeout=10) as response:
        identity=next(m for m in json.load(response)['models'] if m['name']==model.model)
    if identity['digest']!=DIGEST:raise ValueError('Qwen model changed')
    plan=json.loads((FOLDER/'plan.json').read_text());embed=EmbeddingClient()
    embed.validate_identity(plan['embedding_digest'])
    index=candidate('full')
    embed.embed(['search_query: warmup'],timeout=120)
    model.generate('Return ready.',timeout=120)
    return model,HybridRetrieverV4(index,embed)


def qualify():
    parent_qualify()
    r=json.loads(OFFLINE.read_text())
    if r['status']!='complete':raise ValueError('Offline check incomplete')
    for p,h in r['frozen_sha256'].items():
        if digest(ROOT/p)!=h:raise ValueError('Frozen input changed: '+p)
    return r


def offline():
    if OFFLINE.exists():raise RuntimeError('Retain first offline attempt')
    parent=parent_qualify()
    report={'status':'initializing','parent_qualification':parent,'options':OPTIONS,'model_digest':DIGEST,
        'frozen_sha256':{p:digest(ROOT/p) for p in PATHS},'rows':[], 'course_api_calls':0}
    save(OFFLINE,report)
    model,retriever=setup();reader=CompactReader(model);solver=CheckedHybridSolver(model,retriever)
    report['status']='running'
    # Reuse the identical candidate draft as its paired control: no redundant model call.
    for i,case in enumerate(json.loads((ROOT/PATHS[6]).read_text())['cases']):
        row={'id':case['id'],'kind':case['kind'],'question':case['question'],
             'expected_option_id':case['expected_option_id']}
        report['rows'].append(row);save(OFFLINE,report)
        start=time.monotonic()
        try:
            result=solver.solve(case['question'],28.5)
            row.update(result=result,elapsed_seconds=time.monotonic()-start)
            draft=next((p['result'] for p in result['trace'] if p['phase']=='draft'),result)
            row['control']={'result':draft,'expected_option_id':case['expected_option_id'],
                'elapsed_seconds':next((p['elapsed_seconds'] for p in result['trace'] if p['phase']=='draft'),row['elapsed_seconds'])}
        except Exception as error:
            row.update(error=f'{type(error).__name__}: {error}',elapsed_seconds=time.monotonic()-start,
                trace=solver.last_trace)
        save(OFFLINE,report)
        print(f'offline {i+1}/24 '+('error' if 'error' in row else row['result']['status']),flush=True)
        if 'error' in row:break
    valid=[r for r in report['rows'] if 'control' in r]
    control=summary([r['control'] for r in valid]);checked=summary(report['rows'])
    fresh=[r for r in valid if r['kind']=='authored_control']
    fresh_control=summary([r['control'] for r in fresh]);fresh_checked=summary(fresh)
    gates={'all24_complete':len(valid)==24,'zero_invalid_or_error':checked['invalid']+checked['errors']==0,
           'deadline':checked['maximum_seconds']<=28.5,
           'fresh_controls_no_regression':len(fresh)==12 and fresh_checked['correct']>=fresh_control['correct'],
           'overall_net_no_regression':checked['conservative_net']>=control['conservative_net'],
           'max_one_abstention':checked['abstained']<=1}
    report.update(status='complete',gates=gates,passed=all(gates.values()),control=control,checked=checked,
        fresh_control=fresh_control,fresh_checked=fresh_checked)
    report['selected_profile']=VERSION if report['passed'] else 'compact-hybrid-v2'
    save(OFFLINE,report);qualify()
    print(json.dumps({k:report[k] for k in ['passed','gates','control','checked','selected_profile']},indent=2))


def live():
    qualified=qualify()
    with (FOLDER_OUT/'quiz.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        with (FOLDER_OUT/f'{PREFIX}.live.guard').open('x') as guard:guard.write(stamp+'\n')
        path=FOLDER_OUT/f'{PREFIX}-live-run-{stamp}.json'
        trace=FOLDER_OUT/f'{PREFIX}-live-events-{stamp}.jsonl'
        delta=ROOT/f'team_data/{PREFIX}-live-{stamp}.jsonl'
        meta={'qualification_sha256':digest(OFFLINE),'profile':qualified['selected_profile'],
              'options':OPTIONS,'trace':str(trace),'team_delta':str(delta),'model_digest':DIGEST}
        def checkpoint(report):save(path,{**meta,**report})
        checkpoint({'status':'initializing'})
        load_dotenv(ROOT/'.env');client=ChallengeClient()
        try:
            client.login(os.getenv('MTQ_USERNAME'),os.getenv('MTQ_PASSWORD'))
            runner=SixtyTextBatch(client,None,trace_path=trace,team_delta_path=delta)
            status,_=runner.call('GET','/api/challenge/status');runner.check_status(status)
            catalog,_=runner.call('GET','/api/challenge/categories')
            available=[c for c in catalog['categories'] if c.get('remaining',0)>0]
            if len(available)!=4 or any(c['remaining']<15 for c in available):
                raise ValueError('Need four available categories with at least15 each for60 total')
            model,retriever=setup()
            runner.solver=(CheckedHybridSolver(model,retriever) if qualified['passed']
                           else CompactHybridSolver(model,retriever))
            runner.log({'event':'configuration',**meta,'frozen_sha256':qualified['frozen_sha256']})
            report=runner.run(15,checkpoint=checkpoint)
            qualify();checkpoint(report)
            print(json.dumps({'summary':report['summary'],'stop_reason':report['stop_reason'],
                'profile':meta['profile'],'report':str(path)},indent=2))
        except Exception as error:
            prev=json.loads(path.read_text());prev.update(status='failed',error=f'{type(error).__name__}: {error}')
            checkpoint(prev);raise
        finally:client.close()


def audit():
    qualified=qualify();paths=list(FOLDER_OUT.glob(f'{PREFIX}-live-run-*.json'))
    assert len(paths)==1
    path=paths[0];r=json.loads(path.read_text())
    assert r['status']=='complete' and r['qualification_sha256']==digest(OFFLINE)
    assert r['profile']==qualified['selected_profile'] and r['options']==OPTIONS
    events=[json.loads(x) for x in Path(r['trace']).read_text().splitlines()]
    questions={e['question']['id']:e['question'] for e in events if e['event']=='served'}
    rows=r['results'];assert len(questions)==len(rows)==r['question_posts_attempted']
    assert r['summary']==metrics(rows)
    if r['stop_reason']=='schedule_complete':
        assert len(rows)==60 and all(m['served'] in {0,15} for m in r['by_category'].values())
    def verify(result,q,passages,checked=False):
        numbered,lookup=number_sentences(passages)
        assert result['prompt']==(CHECK if checked else '')+prompt(q,numbered)
        if result.get('status')=='invalid':
            try:validate(result['raw_response'],q,lookup)
            except (ValueError,TypeError,KeyError):return
            raise AssertionError('Invalid classification differs')
        decoded=validate(result['raw_response'],q,lookup)
        for k,v in decoded.items():assert result[k]==v,k
        for c in result['citations']:
            p=next(x for x in passages if x['id']==c['passage_id'])
            assert p['text'][c['start']:c['end']]==c['quote']
    lookup_count=changes=citations=review_changes=math_count=0
    for row in rows:
        q=questions[row['question_id']];pred=row.get('prediction',{});mapping={};draft=check=None
        for ph in pred.get('trace',[]):
            name=ph['phase']
            if name=='math' and ph['result'].get('answer_allowed'):math_count+=1
            if name=='draft':draft=ph['result'];verify(draft,q,[])
            if name=='option_check':check=ph['result'];verify(check,q,[],True)
            if name=='retrieval':mapping=ph['source_mapping'];lookup_count+=1
            if name=='evidence_decision':
                result=ph['result'];verify(result,q,[{'id':pid,'text':p['text']} for pid,p in mapping.items()],r['profile']==VERSION)
                citations+=len(result['citations'])
        if draft and check:review_changes+=draft['option_id']!=check['option_id']
        if mapping and (check or draft):changes+=pred['option_id']!=(check or draft)['option_id']
        if row['submitted']:
            assert pred['answer_allowed'] and pred['option_id']==row['option_id']
            assert row['server_correct']==SixtyTextBatch.feedback_correct(row['server_outcome'])
    delta=[json.loads(x) for x in Path(r['team_delta']).read_text().splitlines()]
    assert sum(e['event']=='served' for e in delta)==len(rows)
    assert sum(e['event']=='result' for e in delta)==len(rows)
    points=sum(x.get('server_outcome',{}).get('points',0) for x in rows)
    before=r['initial_status']['score']['total'];after=r['final_status']['score']['total']
    times=[x['solver_seconds'] for x in rows if 'solver_seconds' in x]
    out={'accounting_passed':True,'profile':r['profile'],'summary':r['summary'],
        'by_category':r['by_category'],'review_changed_option':review_changes,'lookups':lookup_count,
        'lookup_changed_option':changes,'citations':citations,'verified_math_answers':math_count,
        'feedback_points':points,'score_before':before,'score_after':after,
        'score_delta_matches':after-before==points,'pending_after':r['final_status'].get('pending'),
        'median_solver_seconds':statistics.median(times) if times else None,'max_solver_seconds':max(times,default=None),
        'unique_question_texts':len({' '.join(q['text'].lower().split()) for q in questions.values()}),
        'report_sha256':digest(path)}
    save(FOLDER_OUT/f'{PREFIX}.live.audit.json',out);print(json.dumps(out,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['offline','live','audit'],required=True)
    {'offline':offline,'live':live,'audit':audit}[parser.parse_args().stage]()
