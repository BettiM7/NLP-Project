"""One-off (idempotent) migration into the single question store data/questions/questions.jsonl.

Sources: harvester files data/questions/round*_*.jsonl and live run logs on the OFFICIAL server
(data/runs/*_live_*/events.jsonl). Offline and mock runs are not servings and are skipped.
Afterwards the harvester files are moved to data/questions/legacy/ (kept for reference, not a source).

    python scripts/agent/migrate_questions.py            # migrate + move legacy files
    python scripts/agent/migrate_questions.py --dry-run  # only print what would be stored
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from mtq import questions  # noqa: E402
from mtq.config import DATA_DIR  # noqa: E402
from mtq.labels import OFFICIAL_BASE  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    store = questions.load()
    harvest = sorted((DATA_DIR / "questions").glob("round*_*.jsonl"))
    for path in harvest:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            ans = r.get("answer") or {}
            questions.add(store, text=r.get("text"), options=[o.get("text") for o in r["options"]],
                          category=r["category"], mode=r.get("mode", "text"), ts=r.get("served_at") or r.get("harvested_at"),
                          source=f"harvest:{r.get('policy')}", served_id=r.get("question_id"), round_id=r.get("round_id"),
                          chosen_text=ans.get("option_text"), outcome=ans.get("outcome") or "skipped",
                          points=ans.get("points"), audio=r.get("audio"))
    for cfg_path in sorted((DATA_DIR / "runs").glob("*/config.json")):
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if (cfg.get("config") or {}).get("base_url", "").rstrip("/") != OFFICIAL_BASE:
            continue
        rnd = (cfg["config"].get("round") or {}).get("id")
        for line in (cfg_path.parent / "events.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ev = json.loads(line)
            d, res = ev.get("decision") or {}, ev.get("result") or {}
            questions.add(store, text=ev.get("text"), options=[o["text"] for o in ev["options"]], category=ev["category"],
                          mode=ev.get("mode", "text"), ts=ev.get("served_at") or ev.get("ts"), source="live",
                          run_id=cfg["run_id"], served_id=ev.get("question_id"), round_id=rnd,
                          chosen_text=d.get("option_text"), outcome=res.get("outcome") or ("skipped" if d.get("abstained") else None),
                          points=res.get("points"))
    print(questions.summary(store))
    if a.dry_run:
        return
    questions.save(store)
    legacy = DATA_DIR / "questions" / "legacy"
    legacy.mkdir(exist_ok=True)
    for path in harvest:
        shutil.move(str(path), legacy / path.name)
    print(f"saved {questions.FILE.relative_to(ROOT).as_posix()}; harvest files moved to {legacy.relative_to(ROOT).as_posix()}/")


if __name__ == "__main__":
    main()
