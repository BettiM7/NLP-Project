"""Independent whole-option check, then one bounded conditional local lookup."""
import time
from mtq.compact_hybrid_v2 import (CompactReader, option_map, should_retrieve,
                                  combine_decisions)
from mtq.math_tools.verified import MathOnlyRouter

VERSION = 'checked-hybrid-v1'
CHECK = (
    'Independently compare ALL supplied options before selecting one. Internally '
    'check every clause against the exact requested criterion. A set of items must '
    'cover every required function, not just contain individually useful items. '
    'For a transition or historical comparison verify both endpoints and their '
    'order. Do not replace a technical distinction with a related but different '
    'concept. Distinguish what the premises imply from what is merely possible. '
    'Use the best supported whole option; do not invent missing facts to make a '
    'distractor fit. Ambiguous wording does not itself establish another option. '
    'Keep these checks internal and return the same four JSON fields only.\n\n'
)


class CheckingClient:
    def __init__(self, client):
        self.client = client

    @property
    def last_metadata(self):
        return getattr(self.client, 'last_metadata', {})

    def generate(self, prompt, **kwargs):
        return self.client.generate(CHECK + prompt, **kwargs)


class CheckedReader(CompactReader):
    def assess(self, *args, **kwargs):
        result = super().assess(*args, **kwargs)
        return {**result, 'prompt': CHECK + result['prompt']}


def request_lookup(question, draft, checked):
    # Do not mistake agreement between calls to one model for calibrated certainty.
    return (should_retrieve(question, checked) or should_retrieve(question, draft)
            or draft['candidate_option_id'] != checked['candidate_option_id'])


class CheckedHybridSolver:
    def __init__(self, client, retriever, *, clock=time.monotonic, math_router=None):
        self.draft = CompactReader(client)
        self.check = CheckedReader(CheckingClient(client))
        self.retriever = retriever
        self.math = math_router or MathOnlyRouter()
        self.clock = clock
        self.last_trace = []

    def solve(self, question, timeout=28.5):
        option_map(question)
        if not 0 < timeout <= 28.5:
            raise ValueError('Shared deadline must be at most28.5s')
        start = self.clock()
        self.last_trace = []

        def remaining():
            left = start + timeout - self.clock()
            if left <= 0:
                raise TimeoutError('Checked hybrid shared deadline exhausted')
            return left

        def record(phase, result):
            self.last_trace.append({'phase': phase, 'result': result,
                                    'elapsed_seconds': self.clock() - start})

        def finish(result):
            remaining()
            if result.get('answer_allowed') and (type(result.get('option_id')) is not int
                    or result['option_id'] not in option_map(question).values()):
                raise ValueError('Invalid mapped option')
            return {**result, 'strategy': VERSION, 'trace': list(self.last_trace)}

        math = self.math.try_answer(question, timeout=min(6., remaining()))
        record('math', math)
        if math['answer_allowed']:
            return finish({**math, 'answer_source': 'verified_math'})
        draft = self.draft.assess(question, [], timeout=min(7., remaining()))
        record('draft', draft)
        if draft['status'] == 'invalid':
            return finish(draft)
        # The checking prompt receives no prior answer, reason, or hidden key.
        checked = self.check.assess(question, [], timeout=min(7., remaining()))
        record('option_check', checked)
        if checked['status'] == 'invalid':
            return finish(checked)
        if not request_lookup(question, draft, checked):
            return finish(checked)
        hits = self.retriever.search(question, timeout=min(5., remaining()), top_k=5)
        mapping = {f'P{i+1}': p for i, p in enumerate(hits)}
        self.last_trace.append({'phase': 'retrieval', 'source_mapping': mapping,
                                'elapsed_seconds': self.clock() - start})
        evidence = self.check.assess(question,
            [{'id': pid, 'text': p['text']} for pid, p in mapping.items()],
            timeout=remaining())
        record('evidence_decision', evidence)
        return finish(combine_decisions(checked, evidence))
