"""Play the quiz with the current system and log every question (RunLogger traces).

    python scripts/play.py --dry-run                                  # login + status + categories, no questions
    python scripts/play.py --per-category 10                          # 10 answered text questions per category
    python scripts/play.py --per-category 5 --categories university_knowledge --threshold 0.5

The model runs on Ollama at OLLAMA_URL (default http://localhost:11434, e.g. the vast.ai tunnel).
Credentials come from MTQ_USERNAME / MTQ_PASSWORD (.env). Logs: data/runs/<run_id>/; metrics printed at the end.

Safety:
- Refuses the Competition round unless --competition is given AND the round really is the competition.
- Run ONE process per team account (this, the harvester, or a teammate's bot: never two at once).
- Models are loaded and warmed up before the first question is requested.
Voice mode (--mode voice): the 5 recordings are transcribed by the Whisper server on the GPU host
(scripts/asr_server.py, started with `scripts/vast.py asr`, tunnelled to --asr-url) and the transcripts
go through the same system (mtq.asr). Recordings are kept in data/audio/<question id>/.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mtq.client import ApiError, QuizClient, Served  # noqa: E402
from mtq.config import CATEGORIES, SAFE_RATE_TIME, credentials  # noqa: E402
from mtq.labels import build_labels, save_labels  # noqa: E402
from mtq.asr import RemoteWhisper, voice_to_text  # noqa: E402
from mtq.asr_fix import llm_fix, tidy  # noqa: E402
from mtq.llm import Answer  # noqa: E402
from mtq.metrics import format_table, load_events, stage_timings, summarize  # noqa: E402
from mtq import questions  # noqa: E402
from mtq.system import System  # noqa: E402
from mtq.tracing import RunLogger, Trace  # noqa: E402

EXPIRY_BUFFER = 0.5  # s to wait after a deadline before requesting the next question


def main() -> None:
    a = parse_args()
    sys.stdout.reconfigure(errors="replace")
    client = QuizClient(*credentials())
    user = client.login()
    status = client.status()
    rnd = status.get("round") or {}
    print(f"logged in as {user.get('username')}; round {rnd.get('name')} (id {rnd.get('id')}) "
          f"open={status.get('open')} practice={rnd.get('practice')}; score {status['score']['total']}")
    categories = {c["id"]: c for c in client.categories()}
    for c in categories.values():
        print(f"  {c['id']:<24} {c['remaining']:>5} of {c['questionCount']:>5} left")
    if a.dry_run:
        return
    if not status.get("open"):
        sys.exit("No round is open.")
    if not rnd.get("practice") and not a.competition:
        sys.exit("This is NOT the Rehearsal round. Refusing to play without --competition.")
    if rnd.get("practice") and a.competition:
        sys.exit("--competition given but the open round is the Rehearsal round. Drop the flag.")

    solver = System(a.model, base_url=a.ollama_url, mode=a.system, math_think=a.math_think, use_rag=not a.no_rag,
                    rag_reader=a.rag_reader, math_model=a.math_model,
                    letter_mode=a.letter_mode, letter_prompt=a.letter_prompt,
                    ensemble=a.ensemble, escalate=a.escalate, rag_weight=a.rag_weight)
    try:
        print(f"warming up {a.model} ... {solver.warm_up():.1f}s")
    except Exception as e:  # never request a question without a working model
        sys.exit(f"model not reachable at {a.ollama_url} ({type(e).__name__}). Is the SSH tunnel open? No question was requested.")
    a.asr = None
    if a.mode == "voice":
        a.asr = RemoteWhisper(a.asr_url, beam_size=a.asr_beam, evict=None if a.asr_evict == "none" else a.asr_evict,
                              option_context=a.asr_option_context)
        try:
            print(f"ASR: {a.asr.config()}")
        except Exception as e:
            sys.exit(f"ASR server not reachable at {a.asr_url} ({type(e).__name__}). Run `scripts/vast.py asr` and the tunnel. "
                     "No question was requested.")
    config = {**solver.config(), "mode": a.mode, "asr": a.asr.config() if a.asr else None,
              "asr_fix": a.asr_fix if a.asr else None,
              "threshold": a.threshold, "margin_s": a.margin, "round": rnd, "categories": a.categories or CATEGORIES,
              "per_category": a.per_category, "ollama_url": a.ollama_url, "base_url": client.base}
    logger = RunLogger("live", config)
    a.round_id = rnd.get("id")
    print(f"run {logger.run_id}")

    wanted = [c for c in (a.categories or CATEGORIES) if c in categories]
    done = dict.fromkeys(wanted, 0)
    next_request = 0.0

    pending = client.pending()  # a question left open by an earlier process blocks new requests
    if pending:
        print(f"answering pending question {pending.question['id']} first")
        play_one(client, solver, logger, pending, a, request_s=None)

    try:
        while True:
            todo = [c for c in wanted if a.per_category is None or done[c] < a.per_category]
            if not todo:
                break
            category = min(todo, key=lambda c: done[c])  # round-robin
            time.sleep(max(0.0, next_request - time.monotonic()))
            next_request = time.monotonic() + SAFE_RATE_TIME
            t = time.monotonic()
            try:
                served = client.request_question(category, a.mode)
            except ApiError as e:
                if e.code == "category_exhausted":
                    print(f"[{category}] exhausted"); wanted.remove(category); continue
                if e.code == "rate_limited":
                    time.sleep(e.retry_after or 5); continue
                if e.code == "challenge_closed":
                    print("round closed"); break
                raise
            except Exception as e:  # timeout etc.: the question may have been served anyway
                print(f"request failed ({e!r}); checking pending")
                served = client.pending()
                if served is None:
                    continue
            play_one(client, solver, logger, served, a, request_s=time.monotonic() - t)
            done[served.question["category"]] = done.get(served.question["category"], 0) + 1
    except KeyboardInterrupt:
        print("\ninterrupted; an open question just expires")

    events = load_events([logger.dir])
    labels = build_labels()
    save_labels(labels)
    if events:
        print("\n" + format_table(summarize(events, labels)))
        print("\n" + format_table(stage_timings(events)))
    shown = logger.dir.relative_to(ROOT).as_posix() if logger.dir.is_relative_to(ROOT) else logger.dir
    print(f"\nlogs: {shown}")


def logger_is_official(logger: RunLogger) -> bool:
    """Only servings from the real quiz server enter the question store (not the mock server)."""
    from mtq.labels import OFFICIAL_BASE
    cfg = json.loads((logger.dir / "config.json").read_text(encoding="utf-8"))["config"]
    return (cfg.get("base_url") or "").rstrip("/") == OFFICIAL_BASE


def play_one(client: QuizClient, solver: System, logger: RunLogger, served: Served,
             a: argparse.Namespace, request_s: float | None) -> None:
    """Solve, decide, submit (or abstain and wait for expiry); always write the trace."""
    q = served.question
    trace: Trace = logger.new_trace(q, served=served.payload, source="live")
    trace.rec["request_s"] = None if request_s is None else round(request_s, 4)
    submitted = False
    try:
        if q.get("mode") == "voice":
            if a.asr is None:
                raise RuntimeError("voice question but no ASR (run with --mode voice)")
            with trace.span("asr") as sp:
                q, info = voice_to_text(client, q, a.asr, budget_s=(trace.remaining() or 0) - a.margin - 5.0)
                sp.update(download_s=info["download_s"], asr_s=info["asr_wall_s"])
            trace.rec["asr"] = info
            if a.asr_fix:  # LLM rewrite of the transcript (mtq.asr_fix); on failure/timeout q stays as heard
                with trace.span("asr_fix") as sp:
                    fix_timeout = min(15.0, (trace.remaining() or 0) - a.margin - 20.0)
                    if fix_timeout >= 2.0:
                        fixed, fix_info = llm_fix(q, model=a.asr_fix, base_url=a.ollama_url, timeout=fix_timeout)
                        q = tidy(fixed) if "error" not in fix_info else q
                    else:
                        fix_info = {"skipped": "no time"}
                    sp.update(fix_s=fix_info.get("fix_s"), error=fix_info.get("error"))
                trace.rec["asr_fix"] = fix_info
            trace.rec["text"] = q["text"]  # the trace now shows what the system answered
            trace.rec["options"] = [{"id": o["id"], "text": o["text"]} for o in q["options"]]
        expert, why = solver.choose(q)
        trace.rec["route"] = {"expert": expert, "reason": why}
        budget = (trace.remaining() or 0) - a.margin
        answer = None
        with trace.span("solve", solver=expert, budget_s=round(budget, 3)) as sp:
            try:
                answer = solver.experts[expert].solve(q, budget_s=budget)
            except Exception as e:  # model timeout/error: abstain, keep the error in the span
                sp["error"] = f"{type(e).__name__}: {str(e)[:200]}"
        if answer is not None:
            trace.add_answer(answer)
        reason = None
        if answer is None or answer.option_id is None:
            reason = "solver_failed"
        elif answer.confidence < a.threshold:
            reason = f"confidence<{a.threshold}"
        elif (trace.remaining() or 0) < a.margin:
            reason = "out_of_time"
        if answer is None:
            answer = Answer(option_id=None)
        trace.decide(answer, solver=expert, abstain_reason=reason)
        if reason is None:
            with trace.span("submit"):
                result = client.answer(q["id"], int(answer.option_id))
            trace.submitted(result)
            submitted = True
    except Exception as e:
        trace.fail(e)
    rec = logger.write(trace)
    if logger_is_official(logger):  # the single question store (data/questions/questions.jsonl)
        d, r = rec.get("decision") or {}, rec.get("result") or {}
        voice = q.get("mode") == "voice"  # voice: keyed by served id; options = transcripts (what we chose from)
        audio = {"dir": (rec.get("asr") or {}).get("audio_dir"), "transcript": q.get("text")} if voice else None
        if voice and a.asr_fix:  # options/transcript are the LLM-rewritten text; raw Whisper text is in the run log
            audio["rewritten_by"] = a.asr_fix
        questions.record(text=None if voice else q.get("text"), options=[o.get("text") for o in q["options"]],
                         category=q["category"], audio=audio,
                         mode=q.get("mode", "text"), ts=served.payload.get("servedAt"), source="live",
                         run_id=logger.run_id, served_id=q["id"], round_id=a.round_id,
                         chosen_text=d.get("option_text"),
                         outcome=r.get("outcome") or ("skipped" if d.get("abstained") else None),
                         points=r.get("points"))

    d, r = rec.get("decision") or {}, rec.get("result") or {}
    outcome = r.get("outcome") or (f"skip({d.get('abstain_reason')})" if d else f"error({rec['error']['type']})")
    pts = r.get("points")
    info = rec.get("solver_info") or {}
    extra = f" steps={info.get('steps')} py={info.get('tool_runs')}" + (f" fb={info['fallback']}" if info.get("fallback") else "") + (
        (" esc=" + ("changed" if info["escalation"].get("changed") else "kept")) if (info.get("escalation") or {}).get("triggered") else "") if info else ""
    print(f"[{q['category']:<22}] #{q['id']:<6} {(rec.get('route') or {}).get('expert', '?'):<6} {outcome:<20} {'' if pts is None else f'{pts:+d}':>3}  "
          f"conf={d.get('confidence', 0):.2f}  solve={sum(s['dur_s'] for s in rec['spans'] if s['name'] == 'solve'):.2f}s  "
          f"margin={rec.get('deadline_margin_s')}  total={r.get('score_total')}{extra}")
    if not submitted:  # one question at a time: wait for it to expire before the next request
        time.sleep(max(0.0, served.remaining()) + EXPIRY_BUFFER)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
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
    p.add_argument("--system", choices=["router", "letter", "blind"], default="router",
                   help="router: math expert for quantitative questions, baseline otherwise; letter: baseline only")
    p.add_argument("--ollama-url", default=os.environ.get("OLLAMA_URL", "http://localhost:11434"))
    p.add_argument("--categories", nargs="*", choices=CATEGORIES)
    p.add_argument("--per-category", type=int, default=5, help="questions per category (default 5)")
    p.add_argument("--threshold", type=float, default=0.0, help="abstain below this confidence (default: always answer)")
    p.add_argument("--margin", type=float, default=1.5, help="seconds kept for the answer to reach the server")
    p.add_argument("--competition", action="store_true", help="allow playing the Competition round")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--mode", choices=["text", "voice"], default="text", help="question mode to request")
    p.add_argument("--asr-url", default=os.environ.get("ASR_URL", "http://localhost:11500"))
    p.add_argument("--asr-beam", type=int, default=5, help="Whisper beam size (5: lower WER than greedy 1 at ~+0.03 s)")
    p.add_argument("--asr-evict", default="gemma4:12b",
                   help="Ollama model unloaded while Whisper uses the GPU, reloaded right after ('none' = no swap)")
    p.add_argument("--asr-option-context", action="store_true",
                   help="give the question transcript to Whisper as context for the option clips")
    p.add_argument("--asr-fix", nargs="?", const="qwen3.5:9b", default=None, metavar="MODEL",
                   help="voice: an LLM rewrites the transcript before answering (mtq.asr_fix; default model qwen3.5:9b)")
    return p.parse_args()


if __name__ == "__main__":
    main()
