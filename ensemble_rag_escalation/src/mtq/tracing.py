"""Per-question traces and run logs: one JSON line per question, the raw material for all metrics.

    logger = RunLogger("offline", config={"model": "qwen3:8b", "solver": "letter"})
    trace = logger.new_trace(question, served=payload)          # payload = 201 response (live) or None
    with trace.span("solve"):
        answer = solver.solve(question)
    trace.add_llm_call(answer.raw.get("call", {}))
    trace.decide(answer, solver="letter")
    trace.submitted(result)                                      # live runs only: server response
    logger.write(trace)

Layout: data/runs/<run_id>/config.json (what ran) + events.jsonl (one trace per line).
Times are seconds; `start_s` of a span is relative to the trace start (question received).
"""

from __future__ import annotations

import hashlib
import json
import platform
import re
import subprocess
import time
import traceback
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from mtq.config import DATA_DIR, ROOT

RUNS_DIR = DATA_DIR / "runs"


def norm_text(text: str | None) -> str:
    """Case/whitespace-insensitive form used for identity. Deliberately no Unicode folding:
    some options differ only by look-alike characters (e.g. Greek vs Latin 'o')."""
    return re.sub(r"\s+", " ", (text or "").strip()).casefold()


def question_key(text: str | None, option_texts: list[str | None]) -> str:
    """Stable id of a question across servings: served ids and option order change, content doesn't."""
    parts = [norm_text(text)] + sorted(norm_text(o) for o in option_texts)
    return hashlib.sha1("\x1f".join(parts).encode("utf-8")).hexdigest()[:16]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class Trace:
    """Everything that happened to one question, from receipt to the server's verdict."""

    def __init__(self, run_id: str, question: dict, served: dict | None = None, source: str = "live"):
        self.t0 = time.monotonic()
        served = served or {}
        options = question.get("options", [])
        self.deadline = self.t0 + served["remainingMs"] / 1000 if "remainingMs" in served else None
        self.rec: dict[str, Any] = {
            "run_id": run_id,
            "ts": utc_now(),
            "source": source,  # "live" (quiz server) or "offline" (stored questions)
            "question_id": question.get("id", question.get("question_id")),
            "qkey": question_key(question.get("text"), [o.get("text") for o in options]) if question.get("text") else None,
            "category": question.get("category"),
            "mode": question.get("mode", "text"),
            "text": question.get("text"),
            "options": [{"id": o["id"], "text": o.get("text")} for o in options],
            "served_at": served.get("servedAt"),
            "time_limit_ms": served.get("timeLimitMs"),
            "remaining_ms_at_receive": served.get("remainingMs"),
            "spans": [],
            "llm_calls": [],
            "decision": None,
            "result": None,
            "error": None,
        }

    # -- timing ---------------------------------------------------------------------------
    @contextmanager
    def span(self, name: str, **meta: Any) -> Iterator[dict]:
        """Time a pipeline step. Yields a dict the caller may fill with extra fields."""
        start = time.monotonic()
        extra: dict[str, Any] = dict(meta)
        try:
            yield extra
        finally:
            self.rec["spans"].append({"name": name, "start_s": round(start - self.t0, 4),
                                      "dur_s": round(time.monotonic() - start, 4), **extra})

    def remaining(self) -> float | None:
        """Seconds left before the server deadline (None offline)."""
        return None if self.deadline is None else self.deadline - time.monotonic()

    # -- content --------------------------------------------------------------------------
    def add_llm_call(self, call: dict) -> None:
        """One model request: prompt, output, reasoning trace, token counts, Ollama-side timings."""
        if call:
            self.rec["llm_calls"].append(call)

    def add_retrieval(self, query: str, docs: list[dict], source: str, dur_s: float, **meta: Any) -> None:
        """Log what a retriever returned (RAG / Wikipedia tool), so wrong answers can be traced to evidence.

        docs: [{"title", "url" or "id", "score", "text" (the passage given to the model)}], in rank order.
        Passages are stored in full up to 2000 chars each: we need to see exactly what the model read.
        """
        self.rec.setdefault("retrievals", []).append({
            "source": source,  # e.g. "wikipedia_api", "local_bm25", "dense"
            "query": query,
            "start_s": round(time.monotonic() - self.t0 - dur_s, 4),
            "dur_s": round(dur_s, 4),
            "n_docs": len(docs),
            "docs": [{"rank": i, "title": d.get("title"), "url": d.get("url") or d.get("id"), "score": d.get("score"),
                      "chars": len(d.get("text") or ""), "text": (d.get("text") or "")[:2000]}
                     for i, d in enumerate(docs)],
            **meta,  # e.g. used_in_prompt=[0, 1], k=5, reranked=True
        })
        self.rec["spans"].append({"name": f"retrieve:{source}", "start_s": round(time.monotonic() - self.t0 - dur_s, 4),
                                  "dur_s": round(dur_s, 4), "n_docs": len(docs)})

    def add_answer(self, answer: Any) -> None:
        """Copy a solver's model calls and inner steps (e.g. tool runs) into the trace."""
        for call in answer.raw.get("calls", []):
            self.add_llm_call(call)
        base = self.rec["spans"][-1]["start_s"] if self.rec["spans"] else 0.0  # spans are relative to solve start
        for sp in answer.raw.get("spans", []):
            self.rec["spans"].append({**sp, "start_s": round(base + sp["start_s"], 4)})
        for log in answer.raw.get("retrievals", []):
            docs = log.get("docs", [])
            self.add_retrieval(log.get("query", ""), docs, source=log.get("source", "?"), dur_s=log.get("dur_s", 0.0),
                               **{k: v for k, v in log.items() if k not in ("query", "docs", "source", "dur_s")})
        for k in ("fallback", "steps", "tool_runs", "tool_errors", "stated_letter", "picked_letter", "stated_vs_picked",
                  "n_passages", "boxed", "boxed_matched", "decided_by", "reasoning_chars",
                  "verbal_confidence", "token_confidence", "justification", "parse_error", "blind",
                  "members", "unanimous", "escalation"):
            if k in answer.raw:
                self.rec.setdefault("solver_info", {})[k] = answer.raw[k]

    def decide(self, answer: Any, solver: str, abstain_reason: str | None = None) -> None:
        option_id = None if abstain_reason else answer.option_id
        texts = {o["id"]: o["text"] for o in self.rec["options"]}
        self.rec["decision"] = {
            "solver": solver,
            "option_id": option_id,
            "option_text": texts.get(option_id),
            "confidence": round(answer.confidence, 6),
            "probs": {str(k): round(v, 6) for k, v in answer.probs.items()},
            "abstained": option_id is None,
            "abstain_reason": abstain_reason or (None if option_id is not None else "no_answer"),
            # what the solver would have answered (kept for threshold analysis when we abstain)
            "candidate_option_id": answer.option_id,
            "candidate_option_text": texts.get(answer.option_id),
        }

    def submitted(self, result: dict) -> None:
        """Server verdict (live runs)."""
        self.rec["result"] = {k: result.get(k) for k in ("outcome", "points", "elapsedMs", "counted")}
        self.rec["result"]["score_total"] = (result.get("score") or {}).get("total")
        margin = self.remaining()
        self.rec["deadline_margin_s"] = None if margin is None else round(margin, 3)

    def fail(self, exc: BaseException) -> None:
        self.rec["error"] = {"type": type(exc).__name__, "message": str(exc)[:500],
                             "traceback": traceback.format_exc(limit=5)}

    def to_dict(self) -> dict:
        self.rec["total_s"] = round(time.monotonic() - self.t0, 4)
        return self.rec


class RunLogger:
    """Creates data/runs/<run_id>/ with config.json and appends traces to events.jsonl."""

    def __init__(self, kind: str, config: dict, root: Path = RUNS_DIR):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        self.run_id = f"{stamp}_{kind}_{uuid.uuid4().hex[:6]}"
        self.dir = root / self.run_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.events_path = self.dir / "events.jsonl"
        meta = {"run_id": self.run_id, "kind": kind, "started_at": utc_now(), "config": config,
                "env": {"python": platform.python_version(), "platform": platform.platform(), "git": _git_rev()}}
        (self.dir / "config.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    def new_trace(self, question: dict, served: dict | None = None, source: str = "live") -> Trace:
        return Trace(self.run_id, question, served, source)

    def write(self, trace: Trace) -> dict:
        rec = trace.to_dict()
        with self.events_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec


def langchain_handler(trace: Trace):
    """LangChain callback handler that writes LLM, tool and retriever events into `trace`.

        chain.invoke(inputs, config={"callbacks": [langchain_handler(trace)]})

    Local only: nothing is sent to LangSmith or any hosted tracing service.
    """
    from langchain_core.callbacks import BaseCallbackHandler  # imported lazily: optional dependency

    def clip(x: Any, n: int = 2000) -> str:
        s = x if isinstance(x, str) else repr(x)
        return s if len(s) <= n else s[:n] + f"... [{len(s) - n} chars]"

    class TraceHandler(BaseCallbackHandler):
        def __init__(self) -> None:
            self.open: dict[Any, tuple[float, dict]] = {}

        def _start(self, run_id: Any, info: dict) -> None:
            self.open[run_id] = (time.monotonic(), info)

        def _end(self, run_id: Any) -> tuple[float, float, dict]:
            t, info = self.open.pop(run_id, (time.monotonic(), {}))
            return t - trace.t0, time.monotonic() - t, info

        @staticmethod
        def _model(serialized: dict | None, kw: dict) -> str | None:
            params = kw.get("invocation_params") or {}
            return params.get("model") or params.get("model_name") or ((serialized or {}).get("kwargs") or {}).get("model")

        def on_chat_model_start(self, serialized, messages, *, run_id, **kw):
            self._start(run_id, {"model": self._model(serialized, kw),
                                 "messages": [{"role": m.type, "content": clip(m.content)} for m in messages[0]]})

        def on_llm_start(self, serialized, prompts, *, run_id, **kw):
            self._start(run_id, {"model": self._model(serialized, kw), "prompts": [clip(p) for p in prompts]})

        def on_llm_end(self, response, *, run_id, **kw):
            start, dur, info = self._end(run_id)
            gens = [g for batch in response.generations for g in batch]
            msg = getattr(gens[0], "message", None) if gens else None
            extra = getattr(msg, "additional_kwargs", {}) if msg is not None else {}
            trace.add_llm_call({"backend": "langchain", **info, "start_s": round(start, 4), "wall_s": round(dur, 4),
                                "content": gens[0].text if gens else None,
                                "thinking": extra.get("reasoning_content"),
                                "generation_info": gens[0].generation_info if gens else None,
                                "tool_calls": getattr(msg, "tool_calls", None)})

        def on_llm_error(self, error, *, run_id, **kw):
            start, dur, info = self._end(run_id)
            trace.add_llm_call({"backend": "langchain", **info, "start_s": round(start, 4), "wall_s": round(dur, 4),
                                "error": clip(str(error), 500)})

        def on_tool_start(self, serialized, input_str, *, run_id, **kw):
            self._start(run_id, {"tool": (serialized or {}).get("name"), "input": clip(input_str, 500)})

        def on_tool_end(self, output, *, run_id, **kw):
            start, dur, info = self._end(run_id)
            trace.rec["spans"].append({"name": f"tool:{info.get('tool')}", "start_s": round(start, 4),
                                       "dur_s": round(dur, 4), "input": info.get("input"), "output": clip(output)})

        def on_tool_error(self, error, *, run_id, **kw):
            start, dur, info = self._end(run_id)
            trace.rec["spans"].append({"name": f"tool:{info.get('tool')}", "start_s": round(start, 4),
                                       "dur_s": round(dur, 4), "input": info.get("input"), "error": clip(str(error), 500)})

        def on_retriever_start(self, serialized, query, *, run_id, **kw):
            self._start(run_id, {"query": clip(query, 500)})

        def on_retriever_end(self, documents, *, run_id, **kw):
            _, dur, info = self._end(run_id)
            trace.add_retrieval(info.get("query", ""), [
                {"title": d.metadata.get("title"), "url": d.metadata.get("source") or d.metadata.get("url"),
                 "score": d.metadata.get("score") or d.metadata.get("relevance_score"), "text": d.page_content}
                for d in documents], source="langchain", dur_s=dur)

    return TraceHandler()


def _git_rev() -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, timeout=5)
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True,
                               text=True, timeout=5).stdout.strip()
        return (out.stdout.strip() + ("+dirty" if dirty else "")) if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None
