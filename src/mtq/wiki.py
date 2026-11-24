"""Wikipedia retrieval: MediaWiki Action API (free, raw article text, no generated answers), polite request
handling, disk cache, passage chunking and BM25 ranking. No third-party dependencies beyond requests.

Wikimedia rate limits (2026, see docs.mediawiki.org Wikimedia_APIs/Rate_limits):
- a User-Agent WITH contact info (email or URL) -> 200 req/min; without -> "unidentified", 10 req/min;
- at most 3 concurrent requests; on 429/503 respect Retry-After (else wait >= 5 s); batch titles with "|".
Set MTQ_WIKI_CONTACT in .env (an email or project URL) to get the 200 req/min tier.

Requests per question: 2 batched intro lookups (proposed titles + search) + full text of 1-2 best pages.
Successful responses are cached on disk (data/cache/wiki/); errors are never cached.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import time
from collections import Counter
from pathlib import Path
from urllib.parse import quote

import requests

from mtq.config import DATA_DIR, load_env

API = "https://en.wikipedia.org/w/api.php"
CACHE_DIR = DATA_DIR / "cache" / "wiki"

load_env()
CONTACT = os.environ.get("MTQ_WIKI_CONTACT", "").strip()
USER_AGENT = f"mtq-course-bot/0.2 ({CONTACT or 'university NLP course project'}) python-requests"
RATE_PER_MIN = 150 if CONTACT else 8  # stay below the published tiers (200 / 10 per minute)

_session = requests.Session()
_session.headers.update({"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"})


class RateLimited(Exception):
    """Wikipedia asked us to slow down; `retry_after` seconds until requests are allowed again."""

    def __init__(self, retry_after: float):
        super().__init__(f"rate limited, retry after {retry_after:.0f}s")
        self.retry_after = retry_after


class _Throttle:
    """Global politeness: <= RATE_PER_MIN requests per minute, <= 2 concurrent, shared cooldown after 429."""

    def __init__(self, per_min: int, concurrency: int = 2):
        self.interval = 60.0 / per_min
        self.lock = threading.Lock()
        self.slots = threading.Semaphore(concurrency)
        self.next_at = 0.0
        self.cooldown_until = 0.0

    def wait(self, deadline: float) -> None:
        with self.lock:
            now = time.monotonic()
            if now < self.cooldown_until:
                raise RateLimited(self.cooldown_until - now)
            start = max(now, self.next_at)
            if start > deadline:
                raise RateLimited(start - now)
            self.next_at = start + self.interval
        time.sleep(max(0.0, start - time.monotonic()))

    def penalize(self, seconds: float) -> None:
        with self.lock:
            self.cooldown_until = max(self.cooldown_until, time.monotonic() + seconds)


THROTTLE = _Throttle(RATE_PER_MIN)


def api_get(params: dict, timeout: float = 5.0, deadline: float | None = None) -> dict:
    """One polite GET to the Action API, cached on success. Raises RateLimited or requests exceptions."""
    params = {**params, "format": "json", "formatversion": 2}
    key = json.dumps(params, sort_keys=True)
    path = CACHE_DIR / (hashlib.sha1(key.encode("utf-8")).hexdigest()[:24] + ".json")
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    deadline = deadline if deadline is not None else time.monotonic() + 30
    THROTTLE.wait(deadline)
    with THROTTLE.slots:
        r = _session.get(API, params=params, timeout=min(timeout, max(0.5, deadline - time.monotonic())))
    if r.status_code in (429, 503):
        retry = float(r.headers.get("Retry-After") or 5)
        THROTTLE.penalize(retry)
        raise RateLimited(retry)
    r.raise_for_status()
    body = r.json()
    if (body.get("error") or {}).get("code") in ("ratelimited", "maxlag"):
        THROTTLE.penalize(10)
        raise RateLimited(10)
    if "error" in body:
        raise requests.HTTPError(f"wikipedia api error: {body['error']}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
    return body


def _page_record(p: dict) -> dict:
    t = p["title"]
    return {"title": t, "url": "https://en.wikipedia.org/wiki/" + quote(t.replace(" ", "_")),
            "text": p.get("extract") or ""}


def intros_for_titles(titles: list[str], deadline: float | None = None) -> list[dict]:
    """Lead sections of the given titles in ONE request (redirects followed; missing pages dropped)."""
    if not titles:
        return []
    body = api_get({"action": "query", "prop": "extracts", "exintro": 1, "explaintext": 1, "redirects": 1,
                    "exlimit": "max", "titles": "|".join(titles[:20])}, deadline=deadline)
    pages = [p for p in body.get("query", {}).get("pages", []) if not p.get("missing") and p.get("extract")]
    order = {t.lower(): i for i, t in enumerate(titles)}
    for r in body.get("query", {}).get("redirects", []) + body.get("query", {}).get("normalized", []):
        order.setdefault(r["to"].lower(), order.get(r["from"].lower(), 99))
    return [_page_record(p) for p in sorted(pages, key=lambda p: order.get(p["title"].lower(), 99))]


def search_intros(query: str, limit: int = 3, deadline: float | None = None) -> list[dict]:
    """Full-text search + lead sections of the hits, in ONE request (generator=search)."""
    body = api_get({"action": "query", "generator": "search", "gsrsearch": query, "gsrlimit": limit,
                    "prop": "extracts", "exintro": 1, "explaintext": 1, "exlimit": "max"}, deadline=deadline)
    pages = body.get("query", {}).get("pages", [])
    return [_page_record(p) for p in sorted(pages, key=lambda p: p.get("index", 99)) if p.get("extract")]


def full_text(title: str, deadline: float | None = None) -> dict | None:
    """Whole article as plain text (one page per request: an API restriction for full extracts)."""
    body = api_get({"action": "query", "prop": "extracts", "explaintext": 1, "redirects": 1, "titles": title},
                   deadline=deadline)
    pages = [p for p in body.get("query", {}).get("pages", []) if not p.get("missing") and p.get("extract")]
    return _page_record(pages[0]) if pages else None


# -- passages ----------------------------------------------------------------------------------
STOP = set("""a an the of in on at to for from by with and or but not is are was were be been being this that these
those which what who whom whose when where why how does do did can could would should may might must will shall it its
as into than then there their they them he she his her we our you your i me my following best describes primary main
reason according article passage text term concept fundamental principle relationship between statement statements
most likely true false following one two about also other such only some any all each more less very describe""".split())


def tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"\w+", text.lower()) if t not in STOP and len(t) > 1]


def keyword_query(text: str, max_terms: int = 10) -> str:
    """Question text without question words and boilerplate, for full-text search."""
    words = [w for w in re.findall(r"[\w'’-]+", text) if w.lower() not in STOP]
    return " ".join(words[:max_terms])


def chunks(page: dict, size: int = 700, overlap: int = 150) -> list[dict]:
    """Split an article into overlapping passages, preferring paragraph boundaries."""
    text = re.sub(r"\n{2,}", "\n", page["text"])
    paras = [p.strip() for p in text.split("\n") if len(p.strip()) > 40 and not p.strip().startswith("==")]
    out, buf = [], ""
    for p in paras:
        if len(buf) + len(p) + 1 <= size:
            buf = f"{buf} {p}".strip()
            continue
        if buf:
            out.append(buf)
        while len(p) > size:  # long paragraph: window it
            out.append(p[:size])
            p = p[size - overlap:]
        buf = p
    if buf:
        out.append(buf)
    return [{"title": page["title"], "url": page["url"], "text": c, "pos": i} for i, c in enumerate(out)]


def bm25_rank(passages: list[dict], query: str, k1: float = 1.4, b: float = 0.75) -> list[dict]:
    """Score passages against the query with BM25 (IDF over this passage set); best first."""
    docs = [tokens(p["text"]) for p in passages]
    if not docs:
        return []
    avg = sum(map(len, docs)) / len(docs)
    df = Counter(t for d in docs for t in set(d))
    n = len(docs)
    q = tokens(query)
    scored = []
    for p, d in zip(passages, docs):
        tf = Counter(d)
        s = 0.0
        for t in q:
            if tf[t]:
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(d) / (avg or 1)))
        if p.get("pos") == 0:  # article lead: usually the definition, small prior
            s *= 1.15
        scored.append({**p, "score": round(s, 3)})
    return sorted(scored, key=lambda x: -x["score"])


def top_passages(pages: list[dict], query: str, k: int = 4, per_page: int = 2) -> list[dict]:
    ranked = bm25_rank([c for p in pages for c in chunks(p)], query)
    out, per = [], Counter()
    for r in ranked:
        if per[r["title"]] < per_page:
            out.append(r)
            per[r["title"]] += 1
        if len(out) == k:
            break
    return out
