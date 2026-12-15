"""Ensemble of one-letter solvers: several models (each with its own prompt) answer in parallel; the
per-option probabilities are averaged and the best option wins.

    EnsembleSolver([("qwen3.5:9b", "v2"), ("ministral-3:14b", "v3"), ("gemma4:12b", "v3")])

Offline (data/eval/all.jsonl, 360 q) this ensemble had the lowest estimated error of all configurations
(artifacts/benchmarks/2026-11-24_newer_models_structured.json). All members must fit in VRAM together:
the 3-model set above uses ~23.8 GB at num_ctx 8192 on an RTX 3090 (tight for an L4).
Per-model picks and probabilities are logged (Answer.raw["members"]) for later analysis.
"""

from __future__ import annotations

import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from mtq.llm import SYSTEM_PROMPTS, Answer, OllamaLetterSolver

DEFAULT_MEMBERS = [("qwen3.5:9b", "v2"), ("ministral-3:14b", "v3"), ("gemma4:12b", "v3")]


def parse_members(spec: str | None) -> list[tuple[str, str]]:
    """'qwen3.5:9b:v2,gemma4:12b:v3' -> [("qwen3.5:9b", "v2"), ("gemma4:12b", "v3")]."""
    if not spec:
        return DEFAULT_MEMBERS
    out = []
    for item in spec.split(","):
        model, prompt = item.strip().rsplit(":", 1)
        out.append((model, prompt))
    return out


class EnsembleSolver:
    def __init__(self, members: list[tuple[str, str]] | None = None, base_url: str = "http://localhost:11434",
                 num_ctx: int = 8192):
        self.members = members or DEFAULT_MEMBERS
        self.solvers = [OllamaLetterSolver(m, base_url=base_url, system=SYSTEM_PROMPTS[p], num_ctx=num_ctx)
                        for m, p in self.members]
        self.name = "ensemble[" + "+".join(f"{m}:{p}" for m, p in self.members) + "]"
        self.model = self.members[0][0]
        self.system = {f"{m}:{p}": SYSTEM_PROMPTS[p] for m, p in self.members}
        self.pool = ThreadPoolExecutor(max_workers=len(self.solvers))

    def warm_up(self) -> float:
        start = time.monotonic()
        list(self.pool.map(lambda s: s.warm_up(), self.solvers))
        return time.monotonic() - start

    def solve(self, question: dict, budget_s: float | None = None) -> Answer:
        start = time.monotonic()
        futures = [self.pool.submit(s.solve, question, budget_s) for s in self.solvers]
        answers, members, calls = [], [], []
        for (model, prompt), f in zip(self.members, futures):
            try:
                a = f.result()
            except Exception as e:  # one member failing must not sink the question
                members.append({"model": model, "prompt": prompt, "error": f"{type(e).__name__}"})
                continue
            answers.append(a)
            calls += a.raw.get("calls", [])
            members.append({"model": model, "prompt": prompt, "option_id": a.option_id,
                            "confidence": round(a.confidence, 4), "latency_s": round(a.latency_s, 3)})
        score: dict[int, float] = defaultdict(float)
        for a in answers:
            for oid, p in a.probs.items():
                score[oid] += p / len(answers)
        best = max(score, key=score.get) if score else None
        picks = {m["option_id"] for m in members if "option_id" in m}
        return Answer(option_id=best, probs=dict(score), latency_s=time.monotonic() - start,
                      raw={"calls": calls, "members": members, "unanimous": len(picks) == 1 and len(answers) == len(self.members),
                           "steps": len(calls)})
