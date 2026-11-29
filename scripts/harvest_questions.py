"""Harvest Rehearsal-round questions from the quiz server and store them locally.

Usage (from the project root, with MTQ_USERNAME / MTQ_PASSWORD in .env):

    python scripts/harvest_questions.py --dry-run              # login + status + categories only
    python scripts/harvest_questions.py --per-category 20      # 20 text questions per category
    python scripts/harvest_questions.py --mode voice --per-category 5
    python scripts/harvest_questions.py --policy probe         # answer instantly instead of skipping

Output: every serving is added to THE question store data/questions/questions.jsonl (mtq.questions);
the script resumes from it (counts unique questions per category already stored).
    data/audio/<question_id>/question.wav, option_<k>.wav     (voice mode)

Policies:
    skip  (default) never answer: each question expires at its deadline (0 points), so every
          question costs ~31 s of waiting. Score is untouched.
    probe answer option 0 at once: ~1.1 s per question, and the outcome tells you a little:
          "correct" reveals the right option and the difficulty (points 1/3/5), "wrong" rules
          option 0 out. Costs -1 rehearsal point per wrong answer.

The script refuses to run unless the open round is the Rehearsal round (status.round.practice).
Run only ONE process per team account at a time. Stop with Ctrl+C: the open question just expires.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mtq.client import ApiError, QuizClient, Served  # noqa: E402
from mtq.config import CATEGORIES, DATA_DIR, ROOT, SAFE_RATE_TIME, credentials  # noqa: E402
from mtq import questions  # noqa: E402
from mtq.tracing import question_key  # noqa: E402

EXPIRY_BUFFER = 0.5
MAX_DUP_STREAK = 20  # consecutive repeats after which a category is considered fully harvested  # seconds to wait after a deadline before requesting the next question


def main() -> None:
    args = parse_args()
    sys.stdout.reconfigure(errors="replace")  # Windows consoles (cp1251…) can't print every character in questions
    client = QuizClient(*credentials())
    user = client.login()
    print(f"logged in as {user.get('username')} (role={user.get('role')})")

    status = client.status()
    rnd = status.get("round") or {}
    print(f"round: {rnd.get('name')} id={rnd.get('id')} open={status.get('open')} practice={rnd.get('practice')}")
    print(f"score: {status['score']['total']}  by category: {status['score']['byCategory']}")
    categories = {c["id"]: c for c in client.categories()}
    for c in categories.values():
        print(f"  {c['id']:<24} {c['remaining']:>5} of {c['questionCount']:>5} left")

    if args.dry_run:
        return
    if not status.get("open"):
        sys.exit("No round is open right now.")
    if not rnd.get("practice"):
        sys.exit("The open round is NOT the Rehearsal round. Refusing to harvest (competition questions are served once).")

    out_path = questions.FILE
    seen = load_seen(out_path)
    counts = Counter(cat for cat, _ in seen)
    print(f"output: {rel(out_path)}  (already stored: {dict(counts) or 'nothing'})")

    wanted = [c for c in (args.categories or CATEGORIES) if c in categories]
    quota = {c: args.per_category for c in wanted}
    next_request = 0.0
    dup_streak: dict[str, int] = {}

    # A question left open by an earlier run blocks new requests: store it and let it expire.
    pending = client.pending()
    if pending:
        print(f"found pending question {pending.question['id']}: storing it and waiting for it to expire")
        handle(client, pending, args, rnd, out_path, seen, counts)

    try:
        while True:
            todo = [c for c in wanted if counts[c] < quota[c]]
            if not todo:
                break
            category = min(todo, key=lambda c: counts[c])  # round-robin: least harvested first
            time.sleep(max(0.0, next_request - time.monotonic()))
            next_request = time.monotonic() + SAFE_RATE_TIME
            try:
                served = client.request_question(category, args.mode)
            except ApiError as e:
                if e.code == "category_exhausted":
                    print(f"[{category}] exhausted")
                    wanted.remove(category)
                    continue
                if e.code == "rate_limited":
                    print(f"rate limited: waiting {e.retry_after or 5} s")
                    time.sleep(e.retry_after or 5)
                    continue
                raise
            except Exception as e:  # e.g. a timeout: the question may have been served anyway
                print(f"request failed ({e!r}); checking for a pending question")
                served = client.pending()
                if served is None:
                    continue
            if handle(client, served, args, rnd, out_path, seen, counts):
                dup_streak[category] = dup_streak.get(category, 0) + 1
                if dup_streak[category] >= MAX_DUP_STREAK:  # the server is only repeating known questions
                    print(f"[{category}] {MAX_DUP_STREAK} repeats in a row: no new questions left, stopping this category")
                    wanted.remove(category)
            else:
                dup_streak[category] = 0
    except KeyboardInterrupt:
        print("\ninterrupted; any open question will simply expire")
    print(f"done. stored per category: {dict(counts)}")


def handle(client: QuizClient, served: Served, args, rnd: dict, out_path: Path,
           seen: set[tuple[str, int]], counts: Counter) -> None:
    """Store one served question, apply the answer policy and wait until the next request is allowed."""
    q = served.question
    key = (q["category"], identity(q))  # by content: repeats come with new ids and shuffled options
    duplicate = key in seen
    record = {
        "round_id": rnd.get("id"),
        "round_name": rnd.get("name"),
        "mode": q["mode"],
        "category": q["category"],
        "question_id": q["id"],
        "qkey": question_key(q.get("text"), [o.get("text") for o in q["options"]]) if q.get("text") else None,
        "text": q.get("text"),
        "options": [{"id": o["id"], "text": o.get("text")} for o in q["options"]],
        "served_at": served.payload.get("servedAt"),
        "time_limit_ms": served.payload.get("timeLimitMs"),
        "harvested_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "policy": args.policy,
        "duplicate": duplicate,
        "answer": None,
    }
    if q["mode"] == "voice":
        record["audio"] = save_audio(client, q)
        for option, path in zip(record["options"], record["audio"]["options"]):
            option["audio"] = path

    if args.policy == "probe" and served.remaining() > 1.0:
        result = client.answer(q["id"], 0)
        record["answer"] = {
            "option_id": 0,
            "option_text": record["options"][0]["text"],
            "outcome": result.get("outcome"),
            "points": result.get("points"),
            "elapsed_ms": result.get("elapsedMs"),
        }

    ans = record["answer"] or {}
    questions.record(text=record["text"], options=[o["text"] for o in record["options"]], category=record["category"],
                     mode=record["mode"], ts=record["served_at"], source=f"harvest:{args.policy}",
                     served_id=record["question_id"], round_id=record["round_id"], chosen_text=ans.get("option_text"),
                     outcome=ans.get("outcome") or "skipped", points=ans.get("points"), audio=record.get("audio"))
    seen.add(key)
    if not duplicate:
        counts[q["category"]] += 1

    outcome = record["answer"]["outcome"] if record["answer"] else "skipped"
    preview = (q.get("text") or "<voice>").replace("\n", " ")[:70]
    print(f"[{q['category']:<22}] #{q['id']:<6} {outcome:<8}{' DUP' if duplicate else ''}  {preview}")

    if record["answer"] is None:  # unanswered: the next question can only be served after expiry
        time.sleep(max(0.0, served.remaining()) + EXPIRY_BUFFER)
    return duplicate


def save_audio(client: QuizClient, q: dict) -> dict:
    """Download the question and option recordings; return their paths relative to the project root."""
    folder = DATA_DIR / "audio" / str(q["id"])
    folder.mkdir(parents=True, exist_ok=True)
    targets = [(q["audio"], folder / "question.wav")]
    targets += [(o["audio"], folder / f"option_{o['id']}.wav") for o in q["options"]]
    for url, path in targets:
        if not path.exists():
            path.write_bytes(client.download(url))
    paths = [rel(p) for _, p in targets]
    return {"question": paths[0], "options": paths[1:]}


def rel(path: Path) -> str:
    """Path relative to the project root when possible (portable between Windows and the VM)."""
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def identity(q: dict) -> str:
    """Content hash for text questions; served id for voice (no text to hash yet)."""
    if q.get("text"):
        return question_key(q["text"], [o.get("text") for o in q["options"]])
    return f"id:{q.get('id', q.get('question_id'))}"


def load_seen(path: Path) -> set[tuple[str, str]]:
    """(category, identity) of every question already in the store."""
    return {(q["category"], q["qkey"] if q.get("text") else f"id:{q['servings'][0]['served_id']}")
            for q in questions.load().values()}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["text", "voice"], default="text")
    p.add_argument("--per-category", type=int, default=20,
                   help="unique questions to store per category, counting earlier runs (default 20)")
    p.add_argument("--categories", nargs="*", choices=CATEGORIES, help="default: all six")
    p.add_argument("--policy", choices=["skip", "probe"], default="skip")
    p.add_argument("--dry-run", action="store_true", help="only log in and print status and categories")
    return p.parse_args()


if __name__ == "__main__":
    main()
