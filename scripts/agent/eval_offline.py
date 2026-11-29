"""Offline evaluation: run a solver over stored questions, log full traces, print metrics.

No quiz-server calls. Needs Ollama on localhost:11434 (e.g. vast.ai through the SSH tunnel).

    python scripts/agent/eval_offline.py --model qwen3:8b
    python scripts/agent/eval_offline.py --model qwen3:8b --limit 20 --categories university_knowledge

Writes data/runs/<run_id>/{config.json,events.jsonl} and artifacts/runs/<run_id>/metrics.json.
Correctness comes from the label store (data/labels/labels.jsonl, rebuilt from all logs each run).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from mtq.config import ARTIFACTS_DIR, DATA_DIR  # noqa: E402
from mtq.labels import build_labels, coverage, save_labels  # noqa: E402
from mtq.system import System  # noqa: E402
from mtq.metrics import format_table, stage_timings, summarize, threshold_curve  # noqa: E402
from mtq.tracing import RunLogger  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen3:8b")
    p.add_argument("--math-think", action="store_true", help="math expert uses thinking mode (slower)")
    p.add_argument("--no-rag", action="store_true", help="answer the Wikipedia categories without retrieval")
    p.add_argument("--escalate", action="store_true",
                   help="Wikipedia categories: letter/ensemble answer first, RAG only when disputed, probabilities blended")
    p.add_argument("--rag-weight", type=float, default=0.5, help="weight of the RAG probabilities in --escalate")
    p.add_argument("--rag-reader", help="Ollama model that answers from the retrieved passages (default: --model)")
    p.add_argument("--math-model", help="maths specialist model replacing the tool-calling math expert")
    p.add_argument("--letter-mode", choices=["logprob", "structured", "ensemble"], default="logprob",
                   help="baseline answer: one token + logprobs, or JSON {justification, answer, confidence}")
    p.add_argument("--letter-prompt", choices=["v1", "v2", "v3"], default="v1", help="system prompt of the one-letter answer")
    p.add_argument("--ensemble", help='members for --letter-mode ensemble, e.g. "qwen3.5:9b:v2,ministral-3:14b:v3,gemma4:12b:v3"')
    p.add_argument("--system", choices=["router", "letter", "blind"], default="router")
    p.add_argument("--budget", type=float, default=28.0, help="seconds per question (like the live deadline minus margin)")
    p.add_argument("--limit", type=int, default=None, help="max questions (after category filter)")
    p.add_argument("--categories", nargs="*")
    p.add_argument("--questions", default=None,
                   help="eval set JSONL (data/eval/*.jsonl); default: all questions in the question store")
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    labels = build_labels()
    save_labels(labels)
    print("label store:", coverage(labels))

    # one item per question (qkey), regardless of how often it was served
    items = {}
    from mtq import questions as qstore
    lines = ([json.dumps(r) for r in qstore.as_rows()] if a.questions is None
             else Path(a.questions).read_text(encoding="utf-8").splitlines())
    for line in lines:
        r = json.loads(line) if line.strip() else None
        if r and r.get("text") and (not a.categories or r["category"] in a.categories):
            q = {"id": r["question_id"], "category": r["category"], "mode": r["mode"], "text": r["text"], "options": r["options"]}
            items.setdefault((r["text"], tuple(o["text"] for o in sorted(r["options"], key=lambda o: o["text"]))), q)
    questions = list(items.values())[: a.limit]

    solver = System(a.model, mode=a.system, math_think=a.math_think, use_rag=not a.no_rag,
                    rag_reader=a.rag_reader, math_model=a.math_model,
                    letter_mode=a.letter_mode, letter_prompt=a.letter_prompt,
                    ensemble=a.ensemble, escalate=a.escalate, rag_weight=a.rag_weight)
    config = {**solver.config(), "budget_s": a.budget, "questions_file": Path(a.questions).name if a.questions else "questions.jsonl",
              "categories": a.categories, "n_questions": len(questions)}
    logger = RunLogger("offline", config)
    print(f"run {logger.run_id}: {len(questions)} questions, warm-up {solver.warm_up():.1f}s")

    for i, q in enumerate(questions):
        trace = logger.new_trace(q, source="offline")
        try:
            expert, why = solver.choose(q)
            trace.rec["route"] = {"expert": expert, "reason": why}
            with trace.span("solve", solver=expert):
                answer = solver.experts[expert].solve(q, budget_s=a.budget)
            trace.add_answer(answer)
            trace.decide(answer, solver=expert)
        except Exception as e:  # keep going; the error is in the trace
            trace.fail(e)
        logger.write(trace)
        info = trace.rec.get("solver_info") or {}
        print(f"  {i + 1}/{len(questions)} {q['category'][:14]:<14} {trace.rec.get('route', {}).get('expert', '?'):<6} "
              f"{trace.to_dict()['total_s']:6.2f}s steps={info.get('steps', 1)} py={info.get('tool_runs', 0)} "
              f"fb={info.get('fallback')}") if (trace.rec.get('route', {}).get('expert') in ('math', 'escalate') or i % 25 == 0) else None

    from mtq.metrics import load_events
    events = load_events([logger.dir])
    by_cat = summarize(events, labels)
    stages = stage_timings(events)
    curve = threshold_curve(events, labels)
    print("\n" + format_table(by_cat))
    print("\n" + format_table(stages))
    print("\nscore if answering only when confidence >= t (judged questions):\n" + format_table(curve))

    out = ARTIFACTS_DIR / "runs" / logger.run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps({"config": config, "by_category": by_cat, "stages": stages,
                                                  "threshold_curve": curve, "labels": coverage(labels)},
                                                 indent=2), encoding="utf-8")
    print(f"\nlogs: {logger.dir.relative_to(ROOT).as_posix()}  metrics: {out.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
