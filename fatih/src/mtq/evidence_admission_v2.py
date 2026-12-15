"""Experimental semantic admission, without v1's literal-phrase veto.

The shared source verifier still must support the entire option, with original
answer identity checked before admission. This remains local/offline research.
Completed v1 code and reports are unchanged.
"""
from copy import deepcopy
import time
from mtq.evidence_admission import verify_support, BaselineRecorder


class AdmittedRecoverySolver:
 def __init__(self,candidate,baseline_recorder,client,*,clock=time.monotonic):
  self.candidate=candidate;self.baseline=baseline_recorder;self.client=client;self.clock=clock;self.last_trace=[]
 def solve(self,question,timeout=28.5):
  if not 0<timeout<=28.5:raise ValueError('Shared deadline at most28.5s')
  start=self.clock();deadline=start+timeout;self.last_trace=[]
  if timeout<=4.5:
   result=self.baseline.solve(question,timeout);self.last_trace=deepcopy(self.baseline.last_trace);return result
  try:proposal=self.candidate.solve(question,timeout-3.5)
  finally:self.last_trace=deepcopy(self.candidate.last_trace)
  original=self.baseline.last_result
  if original is None:raise ValueError('Recovery did not record the initial answer')
  if proposal.get('status')=='invalid':return proposal
  phase='raw_escalation_retrieval' if proposal.get('escalation_status')=='source_backed_candidate' else 'recovery_retrieval'
  fresh=(proposal.get('recovery_status')=='source_backed_candidate' or proposal.get('escalation_status')=='source_backed_candidate')
  if not fresh:return proposal
  maps=[p['source_mapping'] for p in self.last_trace if p['phase']==phase]
  mapping=maps[-1] if maps else {}
  cited={c['passage_id'] for c in proposal.get('citations',[])}
  passages=[p for pid,p in mapping.items() if pid in cited]
  def reject(reason,verification=None):
   self.last_trace.append({'phase':'evidence_admission','admitted':False,'reason':reason,'verification':verification,
                           'proposal_option_id':proposal.get('option_id'),'elapsed_seconds':self.clock()-start})
   if self.clock()>=deadline:raise TimeoutError('Evidence admission deadline')
   return {**original,'trace':list(self.last_trace),'evidence_admission':reason,'recovery_version':'evidence-admission-v2'}
  matches=[o for o in question.get('options',[]) if type(o.get('id')) is int and o['id']==proposal.get('option_id')]
  if (proposal.get('answer_allowed') is not True or type(proposal.get('option_id')) is not int
      or len(matches)!=1 or matches[0].get('text')!=proposal.get('choice')):
   return reject('inconsistent_candidate_identity')
  left=deadline-self.clock()
  if not passages or left<=.2:return reject('no_verifiable_passage_or_budget')
  try:verdict=verify_support(self.client,question,proposal['choice'],passages,timeout=min(3.,left-.1))
  except (ValueError,TypeError,KeyError,RuntimeError,TimeoutError) as error:
   return reject('optional_verifier_failed',{'error':str(error)})
  if verdict['verdict']!='supported':return reject('source_does_not_entail_whole_answer',verdict)
  self.last_trace.append({'phase':'evidence_admission','admitted':True,'verification':verdict,'elapsed_seconds':self.clock()-start})
  if self.clock()>=deadline:raise TimeoutError('Late admitted recovery')
  return {**proposal,'trace':list(self.last_trace),'evidence_admission':'source_verified','recovery_version':'evidence-admission-v2'}
