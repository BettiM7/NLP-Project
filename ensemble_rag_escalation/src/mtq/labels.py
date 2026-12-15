"""Label store built from server feedback.

The server never reveals the right option, but every answered serving tells us something:
- outcome "correct": the chosen option text IS the answer, and `points` gives the difficulty (1/3/5);
- outcome "wrong": the chosen option text is NOT the answer.
Rehearsal questions are served again once a category runs out, with option ids reshuffled. So over
several servings the wrong options get eliminated, and after three distinct wrong ones the answer
is deduced. Questions are matched by `question_key` (text + option set), never by served id.

Source: the question store data/questions/questions.jsonl (mtq.questions); explicit log files only for special analyses.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

from mtq.config import DATA_DIR
from mtq.tracing import norm_text, question_key

DIFFICULTY = {1: "easy", 3: "medium", 5: "hard"}


@dataclass
class Label:
    qkey: str
    category: str
    text: str
    options: list[str]  # option texts (any order)
    correct: str | None = None  # normalised text of the right option, if known
    wrong: set[str] = field(default_factory=set)  # normalised texts known to be wrong
    points: int | None = None  # 1/3/5 when learned from a correct answer
    servings: int = 0

    @property
    def deduced(self) -> bool:
        return self.correct is None and len(self.wrong) == len(self.options) - 1

    def answer(self) -> str | None:
        """Normalised text of the right option: observed, or deduced by elimination."""
        if self.correct:
            return self.correct
        if self.deduced:
            return next(o for o in map(norm_text, self.options) if o not in self.wrong)
        return None

    def judge(self, option_text: str | None) -> bool | None:
        """True/False if we know whether this option is right, None if unknown."""
        if option_text is None:
            return None
        t = norm_text(option_text)
        gold = self.answer()
        if gold is not None:
            return t == gold
        return False if t in self.wrong else None


OFFICIAL_BASE = "https://mai-nlp-course.usi.ch"


def _from_official_server(events_path: Path) -> bool:
    """Run logs count only if they played the real quiz server (not the mock, not offline runs)."""
    cfg = events_path.parent / "config.json"
    if events_path.name != "events.jsonl" or not cfg.exists():
        return True  # harvester files
    base = (json.loads(cfg.read_text(encoding="utf-8")).get("config") or {}).get("base_url")
    return bool(base) and base.rstrip("/") == OFFICIAL_BASE  # offline runs have no base_url


def _servings(paths: Iterable[Path]) -> Iterator[dict]:
    """Normalise both log formats into {text, options, category, chosen_text, outcome, points}."""
    for path in paths:
        if not _from_official_server(path):
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if not r.get("text"):  # voice serving without transcript: cannot match yet
                continue
            item = {"text": r["text"], "options": [o["text"] for o in r["options"]], "category": r["category"]}
            if "answer" in r:  # harvester format
                a = r.get("answer") or {}
                item.update(chosen=a.get("option_text"), outcome=a.get("outcome"), points=a.get("points"))
            else:  # run-log format
                d, res = r.get("decision") or {}, r.get("result") or {}
                item.update(chosen=d.get("option_text"), outcome=res.get("outcome"), points=res.get("points"))
            yield item


def _store_servings() -> Iterator[dict]:
    """Servings from THE question store (data/questions/questions.jsonl)."""
    from mtq import questions
    for q in questions.load().values():
        if not q.get("text"):
            continue
        for s in q["servings"]:
            yield {"text": q["text"], "options": q["options"], "category": q["category"],
                   "chosen": s.get("chosen_text"), "outcome": s.get("outcome"), "points": s.get("points")}


def build_labels(paths: Iterable[Path] | None = None) -> dict[str, Label]:
    """Labels from the question store (default) or, for special analyses, from explicit log files."""
    labels: dict[str, Label] = {}
    for s in (_store_servings() if paths is None else _servings(paths)):
        key = question_key(s["text"], s["options"])
        lab = labels.setdefault(key, Label(key, s["category"], s["text"], s["options"]))
        lab.servings += 1
        if not s["chosen"] or s["outcome"] not in ("correct", "wrong"):
            continue
        chosen = norm_text(s["chosen"])
        if s["outcome"] == "correct":
            lab.correct, lab.points = chosen, s["points"]
        else:
            lab.wrong.add(chosen)
    return labels


def save_labels(labels: dict[str, Label], path: Path = DATA_DIR / "labels" / "labels.jsonl") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for lab in labels.values():
            f.write(json.dumps({"qkey": lab.qkey, "category": lab.category, "text": lab.text, "options": lab.options,
                                "answer": lab.answer(), "observed": lab.correct is not None, "deduced": lab.deduced,
                                "wrong": sorted(lab.wrong), "points": lab.points, "servings": lab.servings},
                               ensure_ascii=False) + "\n")
    return path


def coverage(labels: dict[str, Label]) -> dict:
    n = len(labels)
    known = sum(lab.answer() is not None for lab in labels.values())
    partial = sum(lab.answer() is None and bool(lab.wrong) for lab in labels.values())
    repeated = sum(lab.servings > 1 for lab in labels.values())
    return {"questions": n, "answer_known": known, "partially_known": partial, "unknown": n - known - partial,
            "served_more_than_once": repeated}
