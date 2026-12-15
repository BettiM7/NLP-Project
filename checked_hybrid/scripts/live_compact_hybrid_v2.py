"""User-authorized balanced matched-reader live comparison; no tuning or retries."""
import argparse
from datetime import datetime,timezone
import fcntl
import json
import os
import random
import urllib.request
from dotenv import load_dotenv
from mtq.challenge import ChallengeClient
from mtq.compact_hybrid_v2 import CompactHybridSolver,VERSION
from mtq.embeddings import EmbeddingClient
from mtq.ollama import OllamaClient
from mtq.selective_v4 import HybridRetrieverV4
from mtq.text_baseline_batch import TextBaselineBatch,CATEGORIES
from scripts.build_coverage_candidates import FOLDER
from scripts.evaluate_compact_hybrid_v2 import OPTIONS
from scripts.evaluate_coverage_retrieval import candidate
from scripts.evaluate_evidence_pilot import ROOT,digest,DIGEST


def qualify():
    folder=ROOT/'local_test_results';proof={}
    for stage in ['contracts','ablation']:
        path=folder/f'compact-hybrid-v2.{stage}.json';report=json.loads(path.read_text())
        if report['status']!='complete' or not report['passed']:raise ValueError('Offline gates not passed: '+stage)
        if report['options']!=OPTIONS or report['model_identity']['digest']!=DIGEST:raise ValueError('Offline model/settings changed')
        for group in ['frozen_sha256','protected_sha256']:
            for p,h in report[group].items():
                if digest(ROOT/p)!=h:raise ValueError('Qualified artifact changed: '+p)
        proof[stage]=digest(path)
    return proof


class ScheduledSolver:
    def __init__(self,model,retriever,log):
        self.solvers={a:CompactHybridSolver(model,retriever,use_retrieval=a=='conditional') for a in ['knowledge','conditional']}
        self.schedule={};self.counts={cat:0 for cat in CATEGORIES};self.log=log;self.last_trace=[]
        for cat in CATEGORIES:
            arms=['knowledge']*5+['conditional']*5
            random.Random('compact-live-v1-'+cat).shuffle(arms);self.schedule[cat]=arms
    def solve(self,question,timeout):
        cat=question['category'];slot=self.counts[cat]
        if slot>=10:raise ValueError('Per-category arm schedule exhausted')
        arm=self.schedule[cat][slot];self.counts[cat]+=1
        self.log({'event':'arm_assignment','question_id':question['id'],'category':cat,'slot':slot,'arm':arm})
        solver=self.solvers[arm]
        try:
            result=solver.solve(question,timeout)
            return {**result,'evaluation_arm':arm}
        finally:self.last_trace=list(solver.last_trace)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true',required=True);parser.parse_args()
    proof=qualify();folder=ROOT/'local_test_results'
    with (folder/'quiz.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        with (folder/'compact-hybrid-v2.live.guard').open('x') as guard:guard.write(stamp+'\n')
        target=folder/f'compact-hybrid-v2-live-run-{stamp}.json';trace=folder/f'compact-hybrid-v2-live-events-{stamp}.jsonl'
        delta=ROOT/f'team_data/compact-hybrid-v2-live-{stamp}.jsonl'
        meta={'qualification':proof,'trace':str(trace),'team_delta':str(delta),
              'runner_sha256':digest(ROOT/'scripts/live_compact_hybrid_v2.py'),
              'controller_sha256':digest(ROOT/'src/mtq/text_baseline_batch.py')}
        def save(report):
            temp=target.with_suffix('.tmp');temp.write_text(json.dumps({**meta,**report},ensure_ascii=False,indent=2)+'\n');temp.replace(target)
        save({'status':'initializing'});load_dotenv(ROOT/'.env');client=ChallengeClient()
        try:
            client.login(os.getenv('MTQ_USERNAME'),os.getenv('MTQ_PASSWORD'))
            probe=TextBaselineBatch(client,None,trace_path=trace,team_delta_path=delta)
            status,_=probe.call('GET','/api/challenge/status');probe.check_status(status)
            probe.log({'event':'preflight','status':status,'question_posts':0})
            index=candidate('full');plan=json.loads((FOLDER/'plan.json').read_text())
            embed=EmbeddingClient();embed.validate_identity(plan['embedding_digest']);embed.embed(['search_query: warmup'],timeout=120)
            model=OllamaClient('qwen3.5:9b',think=False,options=dict(OPTIONS))
            with urllib.request.urlopen(model.base_url+'/api/tags',timeout=10) as response:
                identity=next(m for m in json.load(response)['models'] if m['name']==model.model)
            if identity['digest']!=DIGEST:raise ValueError('Model identity changed')
            model.generate('Return ready.',timeout=120)
            retriever=HybridRetrieverV4(index,embed)
            runner=TextBaselineBatch(client,None,trace_path=trace,team_delta_path=delta)
            solver=ScheduledSolver(model,retriever,runner.log);runner.solver=solver
            meta['profile']={'version':VERSION,'model':model.model,'model_digest':DIGEST,'options':dict(OPTIONS),
                             'think':False,'arm_schedule':solver.schedule,'index_manifest_sha256':digest(FOLDER/'full.manifest.json')}
            runner.log({'event':'configuration',**meta,'protocol_sha256':digest(ROOT/'docs/compact-hybrid-v2-protocol.md')})
            report=runner.run(10,checkpoint=save)
            report['qualification_after']=qualify();save(report)
            print(json.dumps({'summary':report['summary'],'stop_reason':report['stop_reason'],'report':str(target)},indent=2))
        except Exception as error:
            previous=json.loads(target.read_text());previous.update(status='failed',error=f'{type(error).__name__}: {error}');save(previous);raise
        finally:client.close()


if __name__=='__main__':main()
