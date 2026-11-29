"""Local mock of the quiz server for testing clients without touching the real one.

Serves the stored questions (data/questions/questions.jsonl) like the Rehearsal round does: new served
ids, reshuffled option ids, deadlines, one open question at a time, repeats after a category is used
up, scores. Voice mode (60 s) serves only questions with synthetic speech in data/audio/tts/<qkey>/
(made by voice_offline.py / asr_postproc_eval.py), with the real server's audio endpoints. The "true" answer is the known one from the label store when available, else a fixed
random option per question; difficulty is the known points or random 1/3/5.

    python scripts/agent/mock_quiz_server.py --port 18765 --deadline 30
    MTQ_BASE_URL=http://127.0.0.1:18765 MTQ_USERNAME=mock MTQ_PASSWORD=x python scripts/play.py ...
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from mtq.config import DATA_DIR  # noqa: E402
from mtq.labels import build_labels  # noqa: E402
from mtq.tracing import norm_text, question_key  # noqa: E402


def iso(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class State:
    def __init__(self, deadline_s: float, practice: bool, seed: int = 0):
        self.lock = threading.Lock()
        self.deadline_s, self.practice = deadline_s, practice
        self.rng = random.Random(seed)
        labels = build_labels()
        self.bank: dict[str, list[dict]] = {}
        from mtq import questions as qstore
        for _ in [0]:
            for r in qstore.as_rows():
                if not r or not r.get("text"):
                    continue
                texts = [o["text"] for o in r["options"]]
                key = question_key(r["text"], texts)
                if any(q["qkey"] == key for q in self.bank.get(r["category"], [])):
                    continue
                lab = labels.get(key)
                gold = lab.answer() if lab else None
                candidates = [t for t in texts if not lab or norm_text(t) not in lab.wrong]
                answer = next((t for t in texts if norm_text(t) == gold), None) or self.rng.choice(candidates)
                points = (lab.points if lab and lab.points else None) or self.rng.choice([1, 3, 5])
                self.bank.setdefault(r["category"], []).append(
                    {"qkey": key, "text": r["text"], "options": texts, "answer": answer, "points": points})
        self.queue: dict[tuple[str, str], list] = {}
        self.ids = itertools.count(10_000)
        self.pending = None  # {"q":..., "options": [...], "served": t, "deadline": t}
        self.answered: dict[int, dict] = {}
        self.score = {"total": 0, "byCategory": dict.fromkeys(self.bank, 0)}

    def current(self):
        if self.pending and self.pending["deadline"] < time.time():
            self.pending = None
        return self.pending

    def payload(self, p) -> dict:
        now = time.time()
        q = p["q"]
        base = f"/api/challenge/questions/{p['id']}"
        if p["mode"] == "voice":
            question = {"id": p["id"], "category": p["category"], "mode": "voice", "audio": f"{base}/audio",
                        "options": [{"id": i, "audio": f"{base}/options/{i}/audio"} for i in range(len(p["options"]))]}
        else:
            question = {"id": p["id"], "category": p["category"], "mode": "text", "text": q["text"],
                        "options": [{"id": i, "text": t} for i, t in enumerate(p["options"])]}
        limit = p["deadline"] - p["served"]
        return {"question": question,
                "servedAt": iso(p["served"]), "deadline": iso(p["deadline"]),
                "timeLimitMs": int(limit * 1000), "remainingMs": max(0, int((p["deadline"] - now) * 1000)),
                "serverTime": iso(now)}

    def voiced(self, q: dict) -> Path | None:
        folder = DATA_DIR / "audio" / "tts" / q["qkey"]
        return folder if (folder / "option_3.wav").exists() else None

    def serve(self, category: str, mode: str = "text"):
        bank = self.bank[category] if mode == "text" else [q for q in self.bank[category] if self.voiced(q)]
        if not bank:
            return None
        queue = self.queue.setdefault((category, mode), [])
        if not queue:  # used up: start over (the real Rehearsal round repeats too)
            queue.extend(self.rng.sample(bank, len(bank)))
        q = queue.pop()
        now = time.time()
        limit = self.deadline_s if mode == "text" else 2 * self.deadline_s
        self.pending = {"id": next(self.ids), "category": category, "q": q, "served": now, "mode": mode,
                        "deadline": now + limit, "options": self.rng.sample(q["options"], len(q["options"]))}
        return self.payload(self.pending)

    def clip(self, qid: int, k: int | None) -> bytes | None:
        """WAV of the question (k None) or of served option k; the TTS files are in stored option order."""
        p = self.pending if self.pending and self.pending["id"] == qid else None
        folder = self.voiced(p["q"]) if p else None
        if folder is None:
            return None
        name = "question.wav" if k is None else f"option_{p['q']['options'].index(p['options'][k])}.wav"
        return (folder / name).read_bytes()


class Handler(BaseHTTPRequestHandler):
    state: State

    def log_message(self, *a):
        pass

    def send(self, code: int, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        if self.path == "/api/auth/login" and code == 200:
            self.send_header("Set-Cookie", "quiz_auth=mock; Path=/")
        self.end_headers()
        self.wfile.write(data)

    def err(self, code: int, name: str, extra: dict | None = None) -> None:
        self.send(code, {"code": name, "error": name, **(extra or {})})

    def authed(self) -> bool:
        return "quiz_auth=mock" in (self.headers.get("Cookie") or "")

    def do_GET(self):
        s = self.state
        if not self.authed():
            return self.err(401, "not_authenticated")
        with s.lock:
            if self.path == "/api/challenge/status":
                p = s.current()
                return self.send(200, {"team": "mock", "round": {"id": 99, "name": "Rehearsal" if s.practice else "Competition",
                                                                  "status": "open", "practice": s.practice},
                                       "open": True, "timeLimitSec": s.deadline_s, "pending": s.payload(p) if p else None,
                                       "score": {"total": s.score["total"], "byCategory": s.score["byCategory"]}})
            if self.path == "/api/challenge/categories":
                return self.send(200, {"categories": [{"id": c, "name": c, "questionCount": len(b), "remaining": len(b)}
                                                      for c, b in s.bank.items()]})
            parts = self.path.strip("/").split("/")  # api/challenge/questions/<id>/audio | .../options/<k>/audio
            if self.path.endswith("/audio") and len(parts) in (5, 7) and parts[2] == "questions":
                data = s.clip(int(parts[3]), int(parts[5]) if len(parts) == 7 else None)
                if data is None:
                    return self.err(404, "audio_not_found")
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
        self.err(404, "route_not_found")

    def do_POST(self):
        s = self.state
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.path == "/api/auth/login":
            return self.send(200, {"user": {"id": 1, "username": body.get("username"), "role": "team"}})
        if not self.authed():
            return self.err(401, "not_authenticated")
        with s.lock:
            if self.path == "/api/challenge/questions":
                p = s.current()
                if p:
                    return self.err(409, "question_pending", {"pending": s.payload(p)})
                if body.get("category") not in s.bank:
                    return self.err(404, "unknown_category")
                served = s.serve(body["category"], body.get("mode", "text"))
                if served is None:
                    return self.err(410, "category_exhausted")
                return self.send(201, served)
            if self.path.endswith("/answer"):
                qid = int(self.path.split("/")[-2])
                if qid in s.answered:
                    return self.err(409, "already_answered", s.answered[qid])
                p = s.pending if s.pending and s.pending["id"] == qid else None
                opt = body.get("optionId")
                if not isinstance(opt, int) or not 0 <= opt <= 3:
                    return self.err(400, "invalid_option")
                if p is None:
                    return self.err(404, "question_not_found")
                now = time.time()
                elapsed = int((now - p["served"]) * 1000)
                if now > p["deadline"]:
                    res = {"outcome": "late", "counted": False, "correct": None, "points": 0}
                else:
                    ok = p["options"][opt] == p["q"]["answer"]
                    res = {"outcome": "correct" if ok else "wrong", "counted": True, "correct": ok,
                           "points": p["q"]["points"] if ok else -1}
                    s.score["total"] += res["points"]
                    s.score["byCategory"][p["category"]] += res["points"]
                res.update({"questionId": qid, "category": p["category"], "elapsedMs": elapsed,
                            "timeLimitMs": int((p["deadline"] - p["served"]) * 1000), "serverTime": iso(now),
                            "score": {"total": s.score["total"], "category": s.score["byCategory"][p["category"]]}})
                s.answered[qid] = res
                s.pending = None
                return self.send(200, res)
        self.err(404, "route_not_found")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18765)
    ap.add_argument("--deadline", type=float, default=30.0)
    ap.add_argument("--competition", action="store_true", help="pretend the Competition round is open")
    a = ap.parse_args()
    Handler.state = State(a.deadline, practice=not a.competition)
    print(f"mock quiz server on http://127.0.0.1:{a.port}  ({sum(map(len, Handler.state.bank.values()))} questions)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
