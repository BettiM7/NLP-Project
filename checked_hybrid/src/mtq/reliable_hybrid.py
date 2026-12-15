"""Retain agreed answers if optional evidence processing fails."""
import time

from mtq.compact_hybrid_v2 import option_map


class ReliableHybridSolver:
    def __init__(self, solver, *, clock=time.monotonic):
        self.solver = solver
        self.clock = clock
        self.last_trace = []

    def solve(self, question, timeout=28.5):
        deadline = self.clock() + timeout
        self.last_trace = []
        try:
            return self.solver.solve(question, timeout)
        except (TimeoutError, RuntimeError) as error:
            trace = self.solver.last_trace
            if not trace or trace[-1]['phase'] not in {'option_check', 'retrieval'}:
                raise
            decisions = {entry['phase']: entry.get('result', {}) for entry in trace}
            draft = decisions.get('draft', {})
            checked = decisions.get('option_check', {})
            choice = checked.get('option_id')
            if (
                draft.get('answer_allowed') is not True
                or checked.get('answer_allowed') is not True
                or type(choice) is not int
                or draft.get('option_id') != choice
                or choice not in option_map(question).values()
                or self.clock() >= deadline
            ):
                raise
            self.last_trace = [
                *trace,
                {'phase': 'optional_evidence_failed', 'error_type': type(error).__name__},
            ]
            return {**checked, 'strategy': 'reliable-hybrid-v1', 'trace': self.last_trace}
        finally:
            if not self.last_trace:
                self.last_trace = list(self.solver.last_trace)
