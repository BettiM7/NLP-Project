"""Optional whole-context conflict guard around semantic source admission.

Citation support is necessary but may omit a contradicting retrieved paragraph.
Reserve two extra seconds; if verification fails, keep the recorded baseline.
"""
from copy import deepcopy
import time
from mtq.evidence_admission import verify_support


class ContextGuardedAdmission:
    def __init__(self,semantic,client,*,clock=time.monotonic):
        self.semantic=semantic;self.baseline=semantic.baseline;self.client=client
        self.clock=clock;self.last_trace=[]

    def solve(self,question,timeout=28.5):
        if not 0<timeout<=28.5:raise ValueError('Shared deadline at most28.5s')
        start=self.clock();deadline=start+timeout;self.last_trace=[]
        if timeout<=6.5:
            try:return self.baseline.solve(question,timeout)
            finally:self.last_trace=deepcopy(self.baseline.last_trace)
        try:proposal=self.semantic.solve(question,timeout-2.)
        finally:self.last_trace=deepcopy(self.semantic.last_trace)
        if proposal.get('status')=='invalid' or proposal.get('evidence_admission')!='source_verified':return proposal
        original=self.baseline.last_result
        if original is None:raise ValueError('Context admission requires recorded baseline')
        phase='raw_escalation_retrieval' if proposal.get('escalation_status')=='source_backed_candidate' else 'recovery_retrieval'
        maps=[t['source_mapping'] for t in self.last_trace if t['phase']==phase]
        mapping=maps[-1] if maps else {}
        cited={c['passage_id'] for c in proposal.get('citations',[])}
        def finish(admitted,reason,verification=None):
            self.last_trace.append({'phase':'context_admission','admitted':admitted,'reason':reason,
                'verification':verification,'context_passage_ids':list(mapping),'elapsed_seconds':self.clock()-start})
            if self.clock()>=deadline:raise TimeoutError('Context admission deadline')
            return {**(proposal if admitted else original),'trace':list(self.last_trace),
                    'context_admission':reason,'recovery_version':'evidence-context-admission-v1'}
        if not mapping or not cited or not cited<=mapping.keys():return finish(False,'missing_source_context')
        if set(mapping)==cited:return finish(True,'same_context_already_verified')
        left=deadline-self.clock()
        if left<=.2:return finish(False,'no_context_verification_budget')
        try:
            verdict=verify_support(self.client,question,proposal['choice'],list(mapping.values()),timeout=min(1.8,left-.1))
        except (ValueError,TypeError,KeyError,RuntimeError,TimeoutError) as error:
            return finish(False,'optional_context_verifier_failed',{'error':str(error)})
        return finish(verdict['verdict']=='supported',
            'whole_context_verified' if verdict['verdict']=='supported' else 'whole_context_not_supportive',verdict)


def build_context_guarded_cached_recovery(client,local_retriever,root,manifest_path):
    from mtq.cached_source_overlay import build_cached_local_recovery
    return ContextGuardedAdmission(build_cached_local_recovery(client,local_retriever,root,manifest_path),client)
