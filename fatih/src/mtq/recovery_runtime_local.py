"""Optional semantic source admission with a structurally local-only retriever.

No SourceDiscovery object or raw-source escalation is constructed. There is no
public-search switch; a future network experiment requires a separate runner.
"""
import time
from mtq.checked_hybrid import CheckedHybridSolver
from mtq.evidence_recovery import EvidenceRecoverySolver,anchors,anchored,rank_recovery
from mtq.evidence_admission import BaselineRecorder
from mtq.evidence_admission_v2 import AdmittedRecoverySolver


class LocalOnlyRecoveryRetriever:
    def __init__(self,index,*,clock=time.monotonic):
        self.index=index;self.clock=clock;self.last_metadata={}

    def search(self,question,*,timeout):
        if timeout<=0:raise TimeoutError('No local recovery budget')
        start=self.clock();names=anchors(question)
        pool=[p for p in self.index.passages if anchored(p.get('title','')+' '+p['text'],names)] if names else []
        hits=rank_recovery(question,pool) if pool else []
        self.last_metadata={'version':'local-semantic-recovery-v1','anchors':names,
            'local_anchored_candidates':len(pool),'source':'local_anchor' if hits else 'none',
            'public_queries':0,'public_search_enabled':False}
        if self.clock()-start>=timeout:raise TimeoutError('Local recovery deadline')
        return hits


def build_local_guarded_recovery(client,local_retriever):
    baseline=BaselineRecorder(CheckedHybridSolver(client,local_retriever))
    recovery=LocalOnlyRecoveryRetriever(local_retriever.index)
    candidate=EvidenceRecoverySolver(baseline,client,recovery)
    return AdmittedRecoverySolver(candidate,baseline,client)
