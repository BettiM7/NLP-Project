"""Merge saved question records into one validation file.

Scored labels come only from server outcomes or from labels checked by an
independent calculation (``checked``). Other labels are kept as
``proposed_answer`` for inspection and are never scored.

    python -m mtq.validation_set STORE.jsonl CHECKED.json OUT.jsonl LOCAL.jsonl [...]
"""

import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path


def normalize(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text or "")).strip().casefold()


def question_key(text, options):
    return normalize(text), tuple(sorted(normalize(option) for option in options))


def _read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _local_answers(row):
    """Split one local record into server outcomes and unscored labels."""
    options = {option["id"]: option["text"] for option in row["options"]}
    server, proposed = [], []
    for field in ("answer", "live_answer"):
        answer = row.get(field)
        if not answer or answer.get("option_id") not in options:
            continue
        text = answer.get("option_text") or options[answer["option_id"]]
        if text != options[answer["option_id"]]:
            raise ValueError(f"Question {row.get('question_id')}: answer text does not match its option")
        graded = field == "live_answer" or ("elapsed_ms" in answer and answer.get("source") is None)
        # A hand-corrected label can carry server timing without a point value.
        if graded and answer.get("outcome") == "correct" and answer.get("points") is None and "elapsed_ms" in answer:
            graded = False
        if graded and answer.get("outcome") in {"correct", "wrong"}:
            server.append({"text": text, "outcome": answer["outcome"], "points": answer.get("points")})
        elif answer.get("outcome", "correct") == "correct":
            proposed.append({"text": text, "source": answer.get("source") or "unverified"})
    return server, proposed


def build_validation(store_path, checked_path, local_paths):
    """Return merged validation rows and a summary of what was merged."""
    stats = Counter()
    merged = {}
    for row in _read_jsonl(store_path):
        if row.get("mode") != "text" or row.get("text") is None:
            stats["skipped_voice"] += 1
            continue
        served = [serving["served_id"] for serving in row["servings"] if serving.get("served_id") is not None]
        entry = merged.setdefault(question_key(row["text"], row["options"]), {
            "qkey": row["qkey"], "category": row["category"], "text": row["text"],
            "options": list(row["options"]), "question_id": min(served) if served else None,
            "server": {}, "proposed": [], "sources": set()})
        for serving in row["servings"]:
            entry["sources"].add(serving["source"])
            if serving["outcome"] in {"correct", "wrong"}:
                _add_server(entry, serving["chosen_text"], serving["outcome"], serving.get("points"))
        stats["store_questions"] += 1

    for path in local_paths:
        name = Path(path).name
        for row in _read_jsonl(path):
            if row.get("mode") != "text":
                continue
            texts = [option["text"] for option in row["options"]]
            key = question_key(row["text"], texts)
            entry = merged.get(key)
            if entry is None:
                stats["local_only_questions"] += 1
                entry = merged[key] = {
                    "qkey": None, "category": row["category"], "text": row["text"], "options": texts,
                    "question_id": row["question_id"], "server": {}, "proposed": [], "sources": set()}
            entry["sources"].add(f"local:{name}")
            server, proposed = _local_answers(row)
            for answer in server:
                _add_server(entry, answer["text"], answer["outcome"], answer["points"])
            for answer in proposed:
                entry["proposed"].append({**answer, "file": name})

    checked = json.loads(Path(checked_path).read_text(encoding="utf-8"))
    by_qkey = {entry["qkey"]: entry for entry in merged.values() if entry["qkey"]}
    for label in checked:
        entry = by_qkey.get(label["qkey"])
        if entry is None or label["option_text"] not in entry["options"]:
            raise ValueError(f"Checked label {label['qkey']} does not match a stored option")
        outcome = entry["server"].get(label["option_text"], {}).get("outcome")
        if outcome == "wrong":
            raise ValueError(f"Checked label {label['qkey']} was graded wrong by the server")
        entry["checked"] = label

    rows = []
    for entry in merged.values():
        rows.append(_row(entry, stats))
    rows.sort(key=lambda row: (row["question_id"] is None, row["question_id"]))
    return rows, dict(stats)


def _add_server(entry, text, outcome, points):
    previous = entry["server"].get(text)
    if previous and previous["outcome"] != outcome:
        raise ValueError(f"Conflicting server outcomes for {entry['qkey'] or entry['text'][:60]}")
    if outcome == "correct":
        for other, value in entry["server"].items():
            if other != text and value["outcome"] == "correct":
                raise ValueError(f"Two server-correct options for {entry['qkey'] or entry['text'][:60]}")
    if previous is None or (points is not None and previous.get("points") is None):
        entry["server"][text] = {"outcome": outcome, "points": points}


def _row(entry, stats):
    ids = {text: index for index, text in enumerate(entry["options"])}
    answers = [{"option_id": ids[text], "option_text": text, "outcome": value["outcome"],
                **({"points": value["points"]} if value["outcome"] == "correct" else {}),
                "source": "server"}
               for text, value in entry["server"].items()]
    has_correct = any(answer["outcome"] == "correct" for answer in answers)
    label = entry.get("checked")
    if label and not has_correct:
        answers.append({"option_id": ids[label["option_text"]], "option_text": label["option_text"],
                        "outcome": "correct", "source": "checked", "note": label["note"]})
        has_correct = True
        stats["checked_labels"] += 1
    row = {"round_id": 2, "round_name": "Rehearsal", "mode": "text", "category": entry["category"],
           "question_id": entry["question_id"], "qkey": entry["qkey"], "text": entry["text"],
           "options": [{"id": index, "text": text} for index, text in enumerate(entry["options"])],
           "time_limit_ms": 30000, "answers": answers, "sources": sorted(entry["sources"])}
    proposals = {}
    for proposal in entry["proposed"]:
        proposals.setdefault(proposal["text"], proposal)
    if proposals:
        reviewed = []
        for text, proposal in proposals.items():
            graded = entry["server"].get(text, {}).get("outcome")
            correct = next((a["option_text"] for a in answers if a["outcome"] == "correct"), None)
            status = ("contradicted" if graded == "wrong" or (correct and correct != text)
                      else "agrees" if correct == text else "unverified")
            stats[f"proposed_{status}"] += 1
            reviewed.append({"option_id": ids[text], "option_text": text, "status": status,
                             "source": proposal["source"], "file": proposal["file"]})
        row["proposed_answers"] = reviewed
    status = ("server_correct" if any(a["outcome"] == "correct" and a["source"] == "server" for a in answers)
              else "checked" if has_correct else "wrong_only" if answers else "unlabelled")
    row["label_status"] = status
    stats[f"label_{status}"] += 1
    return row


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 3:
        sys.exit(__doc__)
    store, checked, output, *local = argv
    rows, stats = build_validation(store, checked, local)
    Path(output).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    print(json.dumps({"questions": len(rows), **stats}, indent=2))


if __name__ == "__main__":
    main()
