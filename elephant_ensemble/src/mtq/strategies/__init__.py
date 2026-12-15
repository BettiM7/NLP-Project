"""Answering architectures available to notebook experiments."""
from .single import SingleCall, SingleCallConfidence
from .wikipedia import WikipediaRAG
from .verification import BoundedVerification
from .elephant import ElephantDecision
from .evidence import EvidenceGatedRetrieval
from .tools import ElephantTools, ElephantTools7b
from .reasoning import ElephantTools7c
from .ensemble import ElephantEnsemble

ARCHITECTURES = {1: ('single_call_confidence', SingleCallConfidence),
                 2: ('single_call', SingleCall),
                 3: ('wikipedia_rag', WikipediaRAG),
                 4: ('bounded_verification', BoundedVerification),
                 5: ('elephant_decision', ElephantDecision),
                 6: ('evidence_gated_retrieval', EvidenceGatedRetrieval),
                 7: ('elephant_tools', ElephantTools),
                 '7b': ('elephant_tools_7b', ElephantTools7b),
                 '7c': ('elephant_tools_7c', ElephantTools7c),
                 8: ('elephant_ensemble', ElephantEnsemble)}


def create_strategy(architecture_id, llm, **options):
    """Construct an architecture by its stable notebook ID."""
    if type(architecture_id) not in (int, str) or architecture_id not in ARCHITECTURES:
        raise ValueError('Select an available architecture ID')
    return ARCHITECTURES[architecture_id][1](llm, **options)
