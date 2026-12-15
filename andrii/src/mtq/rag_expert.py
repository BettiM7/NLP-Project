"""RAG expert: retrieve Wikipedia passages, then answer with letter scoring over the context.

Pipeline (time-aware, every step traced):
1. queries, in parallel:
   a. the model proposes up to 3 Wikipedia article titles (short structured-output call),
   b. full-text search on the question keywords (backup when titles are wrong),
2. fetch the candidate articles (parallel, disk-cached),
3. chunk into passages, rank by BM25 against question + options, keep the top k,
4. one-token letter scoring with the passages as context -> probabilities over A-D.
Falls back to the plain letter baseline when retrieval fails or time is short.
Retrievals go to Answer.raw["retrievals"] (the trace stores query, ranked docs and passages).
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor

import requests

from mtq import wiki
from mtq.llm import Answer, OllamaLetterSolver, call_record

RAG_SYSTEM = (
    "You are an expert quiz player. Wikipedia excerpts are given as context. Use them when they are relevant; "
    "otherwise rely on your own knowledge. The questions were written from Wikipedia articles, so prefer the option "
    "that matches what the article says. Reply with exactly one letter: A, B, C or D."
)
TITLES_PROMPT = (
    "Which English Wikipedia articles most likely contain the answer to this quiz question? "
    "Give up to 3 exact article titles, most specific first (the main entity of the question, then related topics).\n\n"
    "Question: {question}\nOptions: {options}"
)
TITLES_SCHEMA = {"type": "object", "properties": {"titles": {"type": "array", "items": {"type": "string"}}},
                 "required": ["titles"]}


class RagExpert:

    def __init__(self, model: str = "qwen3:8b", base_url: str = "http://localhost:11434", k: int = 4,
                 full_pages: int = 2, num_ctx: int = 8192, min_budget_s: float = 4.0, reader_model: str | None = None):
        """`model` proposes article titles; `reader_model` (default: same) answers from the passages."""
        self.model, self.base_url = model, base_url.rstrip("/")
        self.reader_model = reader_model or model
        self.name = "rag_wiki" if self.reader_model == model else f"rag_wiki[{self.reader_model}]"
        self.k, self.full_pages, self.num_ctx, self.min_budget_s = k, full_pages, num_ctx, min_budget_s
        self.scorer = OllamaLetterSolver(self.reader_model, base_url=base_url, num_ctx=num_ctx)
        self.system = RAG_SYSTEM
        self.session = requests.Session()

    def propose_titles(self, question: dict, timeout: float) -> tuple[list[str], dict]:
        body = {"model": self.model, "stream": False, "think": False, "keep_alive": "2h", "format": TITLES_SCHEMA,
                "messages": [{"role": "user", "content": TITLES_PROMPT.format(
                    question=question["text"], options=" | ".join(o["text"] for o in question["options"]))}],
                "options": {"temperature": 0, "seed": 0, "num_predict": 80, "num_ctx": self.num_ctx}}
        t = time.monotonic()
        r = self.session.post(f"{self.base_url}/api/chat", json=body, timeout=timeout)
        r.raise_for_status()
        out = r.json()
        rec = call_record(body, out, time.monotonic() - t)
        rec["role"] = "propose_titles"
        try:
            titles = [x.strip() for x in json.loads(out["message"]["content"]).get("titles", []) if x.strip()][:3]
        except (ValueError, AttributeError):
            titles = []
        return titles, rec

    def retrieve(self, question: dict, budget_s: float) -> tuple[list[dict], dict, list[dict]]:
        """Returns (passages, retrieval log, model calls). 3-4 Wikipedia requests per question.

        1. in parallel: model proposes titles | full-text search with lead sections (1 request)
        2. lead sections of the proposed titles (1 batched request)
        3. full text of the best `full_pages` candidates (1 request each), ranked by BM25 of their lead
        Rate limiting never raises: we keep what we have and mark the log.
        """
        start = time.monotonic()
        deadline = start + budget_s
        kw = wiki.keyword_query(question["text"])
        ranking_query = question["text"] + " " + " ".join(o["text"] for o in question["options"])
        problems, calls = [], []
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_titles = pool.submit(self.propose_titles, question, min(6.0, budget_s / 3))
            f_search = pool.submit(wiki.search_intros, kw, 3, deadline)
            try:
                titles, title_call = f_titles.result()
                calls.append(title_call)
            except requests.RequestException as e:
                titles = []
                problems.append(f"titles:{type(e).__name__}")
            try:
                hits = f_search.result()
            except (wiki.RateLimited, requests.RequestException) as e:
                hits = []
                problems.append(f"search:{type(e).__name__}")
        try:
            proposed = wiki.intros_for_titles(titles, deadline=deadline)
        except (wiki.RateLimited, requests.RequestException) as e:
            proposed = []
            problems.append(f"intros:{type(e).__name__}")
        leads = list({p["title"]: p for p in proposed + hits}.values())  # proposed first, deduplicated
        best = [r["title"] for r in wiki.bm25_rank([{**p, "pos": 1} for p in leads], ranking_query)][: self.full_pages]
        fulls = []
        for title in best:
            try:
                page = wiki.full_text(title, deadline=deadline)
                if page:
                    fulls.append(page)
            except (wiki.RateLimited, requests.RequestException) as e:
                problems.append(f"full:{type(e).__name__}")
                break
        full_titles = {p["title"] for p in fulls}
        pages = fulls + [p for p in leads if p["title"] not in full_titles]
        passages = wiki.top_passages(pages, ranking_query, k=self.k)
        log = {"source": "wikipedia_api", "query": kw, "proposed_titles": titles,
               "found_titles": [p["title"] for p in proposed], "search_hits": [p["title"] for p in hits],
               "full_text_pages": [p["title"] for p in fulls], "problems": problems,
               "dur_s": time.monotonic() - start, "docs": passages}
        return passages, log, calls

    def solve(self, question: dict, budget_s: float | None = None) -> Answer:
        start = time.monotonic()
        budget_s = 28.0 if budget_s is None else budget_s
        calls, retrievals, fallback, passages = [], [], None, []
        if budget_s >= self.min_budget_s:
            try:
                passages, log, calls = self.retrieve(question, budget_s - 2.0)
                retrievals.append(log)
            except Exception as e:  # network trouble etc.: answer without context
                fallback = f"retrieval_error:{type(e).__name__}"
        else:
            fallback = "no_time_for_retrieval"
        if not passages and fallback is None:
            fallback = "no_passages"
        if retrievals and retrievals[0].get("problems") and fallback is None:
            fallback = "partial_retrieval:" + ",".join(retrievals[0]["problems"])

        context = "\n\n".join(f"[{i + 1}] {p['title']}: {p['text']}" for i, p in enumerate(passages)) or None
        left = budget_s - (time.monotonic() - start)
        body = self.scorer.request_body(question, context=context, system=self.system if context else None)
        t = time.monotonic()
        r = self.scorer.session.post(f"{self.base_url}/api/chat", json=body, timeout=max(0.5, left))
        r.raise_for_status()
        out = r.json()
        answer = self.scorer.parse(question, out, time.monotonic() - t)
        rec = call_record(body, out, time.monotonic() - t)
        rec["role"] = "answer_with_context" if context else "answer_no_context"
        calls.append(rec)
        for log in retrievals:
            log["used_in_prompt"] = list(range(len(passages)))
        answer.latency_s = time.monotonic() - start
        answer.raw.update({"calls": calls, "retrievals": retrievals, "fallback": fallback, "steps": len(calls),
                           "n_passages": len(passages)})
        return answer
