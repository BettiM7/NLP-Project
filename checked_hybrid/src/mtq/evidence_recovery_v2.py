"""Reader-driven raw-source escalation after local subject evidence is insufficient."""
from copy import deepcopy
import time
from types import SimpleNamespace
from mtq.checked_hybrid import CheckedReader,CheckingClient
from mtq.evidence_recovery import RecoveryRetriever,anchors

VERSION='entity-evidence-recovery-v2'


class EscalatingEvidenceSolver:
 def __init__(self,first_stage,client,cache_dir,*,raw_retriever=None,clock=time.monotonic):
  self.first=first_stage;self.reader=CheckedReader(CheckingClient(client));self.clock=clock
  self.raw=raw_retriever or RecoveryRetriever(SimpleNamespace(passages=[]),cache_dir)
  self.last_trace=[]
 def solve(self,question,timeout=28.5):
  if not 0<timeout<=28.5:raise ValueError('Shared deadline at most28.5s')
  start=self.clock();deadline=start+timeout
  try:prior=self.first.solve(question,timeout=timeout)
  finally:self.last_trace=deepcopy(self.first.last_trace)
  result={**prior,'recovery_version':VERSION}
  if prior.get('status')=='invalid' or not anchors(question) or prior.get('recovery_status')!='no_supported_replacement':return result
  searches=[p for p in self.last_trace if p['phase']=='recovery_retrieval']
  if not searches or searches[-1]['metadata'].get('source')!='local_anchor':return result
  remaining=deadline-self.clock()
  if remaining<5.:return {**result,'escalation_status':'insufficient_budget'}
  try:hits=self.raw.search(question,timeout=min(8.,remaining-4.))
  except (TimeoutError,RuntimeError,ValueError) as error:
   self.last_trace.append({'phase':'raw_escalation_unavailable','error':str(error)})
   return {**result,'trace':list(self.last_trace),'escalation_status':'unavailable'}
  mapping={f'P{i+1}':p for i,p in enumerate(hits)}
  self.last_trace.append({'phase':'raw_escalation_retrieval','source_mapping':mapping,
                         'metadata':deepcopy(self.raw.last_metadata),'elapsed_seconds':self.clock()-start})
  remaining=deadline-self.clock()
  if not hits or remaining<=0:return {**result,'trace':list(self.last_trace),'escalation_status':'no_passages'}
  evidence=self.reader.assess(question,[{'id':k,'text':p['text']} for k,p in mapping.items()],timeout=remaining)
  self.last_trace.append({'phase':'raw_escalation_decision','result':evidence,'elapsed_seconds':self.clock()-start})
  if self.clock()>=deadline:raise TimeoutError('Late escalated decision rejected')
  if evidence['status']=='invalid':return {**evidence,'trace':list(self.last_trace),'recovery_version':VERSION}
  if evidence.get('answer_allowed') and evidence.get('support'):
   return {**evidence,'trace':list(self.last_trace),'recovery_version':VERSION,
           'escalation_status':'source_backed_candidate','baseline_option_id':prior.get('baseline_option_id',prior.get('option_id'))}
  return {**result,'trace':list(self.last_trace),'escalation_status':'no_supported_replacement'}
