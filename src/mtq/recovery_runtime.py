"""Optional source-admitted composition; the frozen solver remains the default."""
from mtq.checked_hybrid import CheckedHybridSolver
from mtq.evidence_recovery import EvidenceRecoverySolver,RecoveryRetriever
from mtq.evidence_recovery_v2 import EscalatingEvidenceSolver
from mtq.evidence_admission import BaselineRecorder,AdmittedRecoverySolver


def build_guarded_recovery(client,local_retriever,cache_dir):
    baseline=BaselineRecorder(CheckedHybridSolver(client,local_retriever))
    recovery=RecoveryRetriever(local_retriever.index,cache_dir)
    first=EvidenceRecoverySolver(baseline,client,recovery)
    candidate=EscalatingEvidenceSolver(first,client,cache_dir)
    return AdmittedRecoverySolver(candidate,baseline,client)
