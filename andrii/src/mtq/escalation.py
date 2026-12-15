"""Escalation: answer fast with the base solver, spend retrieval only on questions it is unsure about.

Why (artifacts/failures/2026-11-29_error_analysis.json): when the three ensemble members agree, they are
wrong on ~4% of questions; when they disagree, on ~50%, and no single member is better there. Retrieval adds
the information they lack. On the 62 disputed Wikipedia-category questions, replacing the ensemble answer
by the RAG answer fixed 8 and broke 6; averaging the two probability vectors 50/50 cut known errors from
33 to 20. So: run the ensemble; if it is not unanimous (or, for a single model, its confidence is below
`conf_trigger`) and the budget allows, run the RAG expert and blend

    p(option) = (1 - rag_weight) * p_base(option) + rag_weight * p_rag(option)

Unanimous questions (~88%) cost nothing extra; escalated ones about +2 s (p95 3 s).
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout

from mtq.llm import Answer


class EscalatingSolver:
    def __init__(self, base, rag, rag_weight: float = 0.5, conf_trigger: float = 0.8, reserve_s: float = 1.0):
        self.base, self.rag = base, rag
        self.rag_weight, self.conf_trigger, self.reserve_s = rag_weight, conf_trigger, reserve_s
        self.model, self.system = base.model, base.system
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="escalate")
        self.name = f"escalate[{getattr(base, 'name', base.model)} -> {rag.name}, w={rag_weight}]"

    def disputed(self, answer: Answer) -> bool:
        """Ensemble: members disagree. Single model: confidence below the trigger."""
        if "unanimous" in answer.raw:
            return not answer.raw["unanimous"]
        return answer.confidence < self.conf_trigger

    def solve(self, question: dict, budget_s: float | None = None) -> Answer:
        start = time.monotonic()
        budget_s = 28.0 if budget_s is None else budget_s
        base = self.base.solve(question, budget_s)
        info = {"triggered": False, "base_option_id": base.option_id, "base_confidence": round(base.confidence, 4)}
        base.raw["escalation"] = info
        if base.option_id is None or not self.disputed(base):
            return base
        left = budget_s - (time.monotonic() - start) - self.reserve_s
        if left < self.rag.min_budget_s:
            info["skipped"] = "no_time"
            return base
        info["triggered"] = True
        # Hard bound: the RAG call runs in a worker thread; if it is not back in time (network hang,
        # tunnel reconnect), the base answer is returned and the worker finishes in the background.
        future = self.pool.submit(self.rag.solve, question, left)
        try:
            rag = future.result(timeout=left)
        except FutureTimeout:
            info["skipped"] = "rag_timeout"
            return base
        except Exception as e:  # retrieval/model trouble: keep the base answer
            info["skipped"] = f"rag_error:{type(e).__name__}"
            return base
        w = self.rag_weight if rag.probs else 0.0
        probs = {oid: (1 - w) * base.probs.get(oid, 0.0) + w * rag.probs.get(oid, 0.0)
                 for oid in set(base.probs) | set(rag.probs)}
        best = max(probs, key=probs.get)
        info.update({"rag_option_id": rag.option_id, "rag_confidence": round(rag.confidence, 4),
                     "changed": best != base.option_id, "rag_fallback": rag.raw.get("fallback")})
        raw = {**base.raw, "calls": base.raw.get("calls", []) + rag.raw.get("calls", []),
               "retrievals": rag.raw.get("retrievals", []), "n_passages": rag.raw.get("n_passages"),
               "steps": base.raw.get("steps", 1) + rag.raw.get("steps", 0), "escalation": info}
        return Answer(option_id=best, probs=probs, latency_s=time.monotonic() - start, raw=raw)

    def warm_up(self) -> float:
        return self.base.warm_up()
