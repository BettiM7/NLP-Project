"""Subject-anchored recovery candidate; unchanged frozen solver stays the control."""
from copy import deepcopy
import json
from pathlib import Path
import re
import time
from mtq.checked_hybrid import CheckedReader, CheckingClient
from mtq.source_discovery import plan_queries, rank_passages, chunks, SourceDiscovery

VERSION='entity-evidence-recovery-v1'


def anchors(question):
    plan=plan_queries(question['text'])
    # Possessive suffixes are linguistic form, not part of an entity's identity.
    entity=[re.sub(r"[’']s$",'',a).strip() for a in plan['entities']]
    names=[a for a in entity if len(a.split())>=2]
    quoted=[a for a in plan['quoted_works'] if len(a.strip())>=3]
    return list(dict.fromkeys(names+quoted))


def anchored(text, names):
    text=' '.join(text.casefold().split())
    return any(re.search(r'(?<!\w)'+re.escape(' '.join(a.casefold().split()))+r'(?!\w)',text) for a in names)


def rank_recovery(question, passages):
    plan=plan_queries(question['text'])
    plan['entities']=anchors(question)
    # Options are used only in local ranking, never sent in public search queries.
    plan['question_text']+=' '+' '.join(o['text'] for o in question['options'])
    return rank_passages(plan,passages,top_k=5)


class RecoveryRetriever:
    def __init__(self,index,cache_dir,*,discovery=None,clock=time.monotonic):
        self.index=index;self.cache=Path(cache_dir);self.discovery=discovery or SourceDiscovery(cache_dir)
        self.clock=clock;self.last_metadata={}

    def search(self,question,*,timeout):
        start=self.clock();names=anchors(question)
        pool=[p for p in self.index.passages if anchored(p.get('title','')+' '+p['text'],names)] if names else []
        hits=rank_recovery(question,pool) if pool else []
        self.last_metadata={'version':VERSION,'anchors':names,'local_anchored_candidates':len(pool),
                            'source':'local_anchor' if hits else 'none','public_queries':0}
        if hits:return hits
        left=timeout-(self.clock()-start)
        if left<=.3:return []
        discovered=self.discovery.discover(question,timeout=min(8.,left))
        pool=[]
        for d in discovered['documents']:
            article=json.loads(Path(d['cache_path']).read_text());pool.extend(chunks(article))
        # Keep only documents/passages mentioning the subject when anchors exist.
        relevant=[p for p in pool if anchored(p.get('title','')+' '+p['text'],names)] if names else pool
        hits=rank_recovery(question,relevant)
        self.last_metadata.update(source='wikimedia_raw',public_queries=len(discovered['requests']),
                                  discovery=discovered,ranked_passage_ids=[p['id'] for p in hits])
        if self.clock()-start>=timeout:raise TimeoutError('Recovery retrieval deadline')
        return hits


class EvidenceRecoverySolver:
    def __init__(self,baseline,client,retriever,*,clock=time.monotonic):
        self.baseline=baseline;self.reader=CheckedReader(CheckingClient(client));self.retriever=retriever
        self.clock=clock;self.last_trace=[]

    def solve(self,question,timeout=28.5):
        if not 0<timeout<=28.5:raise ValueError('Budget must be positive and at most28.5s')
        start=self.clock();deadline=start+timeout;self.last_trace=[]
        try:base=self.baseline.solve(question,timeout=timeout)
        finally:self.last_trace=deepcopy(self.baseline.last_trace)
        result={**base,'recovery_version':VERSION}
        # Literal question subjects trigger verification even when the model labels
        # factual recall as reasoning. This is not a topic/question-ID rule.
        if base.get('status')=='invalid' or base.get('answer_source')=='verified_math' or not anchors(question):return result
        remaining=deadline-self.clock()
        if remaining<4.5:return {**result,'recovery_status':'insufficient_budget'}
        try:
            hits=self.retriever.search(question,timeout=min(8.,remaining-4.))
        except (TimeoutError,RuntimeError,ValueError) as error:
            self.last_trace.append({'phase':'recovery_unavailable','error':str(error),'metadata':deepcopy(self.retriever.last_metadata)})
            return {**result,'trace':list(self.last_trace),'recovery_status':'unavailable'}
        mapping={f'P{i+1}':p for i,p in enumerate(hits)}
        self.last_trace.append({'phase':'recovery_retrieval','source_mapping':mapping,
                                'metadata':deepcopy(self.retriever.last_metadata),'elapsed_seconds':self.clock()-start})
        if not hits:return {**result,'trace':list(self.last_trace),'recovery_status':'no_subject_evidence'}
        remaining=deadline-self.clock()
        if remaining<=0:raise TimeoutError('Recovery shared deadline exhausted')
        evidence=self.reader.assess(question,[{'id':k,'text':p['text']} for k,p in mapping.items()],timeout=remaining)
        self.last_trace.append({'phase':'recovery_decision','result':evidence,'elapsed_seconds':self.clock()-start})
        if self.clock()>=deadline:raise TimeoutError('Late recovery result rejected')
        if evidence['status']=='invalid':return {**evidence,'trace':list(self.last_trace),'recovery_version':VERSION}
        # An uncited re-guess is not evidence recovery. Preserve a usable prior.
        if evidence.get('answer_allowed') and evidence.get('support'):
            return {**evidence,'trace':list(self.last_trace),'recovery_version':VERSION,
                    'recovery_status':'source_backed_candidate','baseline_option_id':base.get('option_id')}
        return {**result,'trace':list(self.last_trace),'recovery_status':'no_supported_replacement'}
