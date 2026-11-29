# Question store: `questions.jsonl`

The single source of every quiz question our team has been served, with every attempt and what we
know about the correct answer. **The file isn't in git.** It's shared separately (ask Andrii).

## Where to put it

```
<repo root>/data/questions/questions.jsonl
```

The code finds it there by default: `mtq.questions.FILE`, which is `DATA_DIR / "questions" / "questions.jsonl"`.
If `MTQ_DATA_DIR` is set, the code looks in `<MTQ_DATA_DIR>/questions/questions.jsonl` instead.
The JSON Schema is in [`data/questions/questions.schema.json`](../data/questions/questions.schema.json).

## Format

JSON Lines in UTF-8: **one line per unique question**, sorted by `first_seen`.

A question is identified by **`qkey`**, not by the server's id. Served ids change every time a question
is served again, and option order is reshuffled. `qkey` is the first 16 hex characters of a SHA-1 over
the normalised text plus the sorted, normalised option texts (`mtq.tracing.question_key`). Normalisation
is case-folding and whitespace collapsing only; look-alike Unicode characters are kept distinct on purpose.

```json
{
  "qkey": "4d73c9cad8c4f929",
  "category": "high_school_science",
  "mode": "text",
  "text": "Two identical plants are planted 3 meters apart. ...",
  "options": ["too close to one another.", "receiving different amounts of sunlight.", "...", "..."],
  "first_seen": "2026-11-18T19:14:59.572Z",
  "last_seen": "2026-11-18T19:14:59.572Z",
  "servings": [
    {"ts": "2026-11-18T19:14:59.572Z", "source": "harvest:skip", "run_id": null, "served_id": 91,
     "round_id": 2, "chosen_text": null, "outcome": "skipped", "points": null}
  ],
  "answer": {"status": "unknown", "text": null, "points": null, "wrong": []}
}
```

### Question fields

| field | type | meaning |
|---|---|---|
| `qkey` | string | Stable question id: hash of the text and the option set (see above) |
| `category` | string | Server category: `high_school_science`, `university_knowledge`, `science_nature`, `ancient_history`, `entertainment`, `philosophy_psychology`. The labels are noisy: some questions sit in the wrong category |
| `mode` | `"text"` / `"voice"` | How it was served. Voice questions without a transcript use the key `voice:<served_id>` and have `text: null` |
| `text` | string | Question text exactly as served |
| `options` | list of 4 strings | Option texts **in the order of the first serving**. Later servings may reshuffle them, so always refer to options by text, never by position or id |
| `first_seen`, `last_seen` | ISO-8601 UTC | First and last serving time (server `servedAt` when known) |
| `servings` | list | Every time the question was served (below) |
| `answer` | object | What we know about the correct answer (below). **Derived** from `servings` |
| `reviews` | list, optional | Manual answer reviews that came with imported team logs (`source`, `status` curated/unresolved/claimed, `text`, `note`, `url`). Kept for reference only: they **never** change `answer`, because some contradict the server's grading |

### Serving fields (`servings[]`)

| field | meaning |
|---|---|
| `ts` | When it was served (UTC). Can be null for imported data without timestamps |
| `source` | Where the serving comes from: `harvest:skip` (harvester, not answered), `harvest:probe` (harvester, answered option 0 as a random guess), `live` (our play loop on the official server), `team:<name>:<file>` (merged from a teammate's export or live log; `scripts/agent/import_team_questions.py`, `scripts/agent/import_rehearsal_log.py`) |
| `run_id` | Our run log `data/runs/<run_id>/` with the full trace (prompts, model calls, timings), when available |
| `served_id`, `round_id` | The server's question id for that serving and the round (2 = Rehearsal) |
| `chosen_text` | Text of the option we submitted; null if skipped |
| `outcome` | `correct`, `wrong`, `late`, `skipped` or null (seen only) |
| `points` | Points the server awarded: +1/+3/+5 = easy/medium/hard when correct, −1 when wrong. Null when unknown (imported data has no points) |

### Answer field (`answer`)

| field | meaning |
|---|---|
| `status` | `server_correct`: a serving with outcome `correct` chose this option. `deduced`: the other three options were all graded `wrong`. `conflict`: servings disagree, needs review. `unknown`: not established |
| `text` | The correct option's text (for `server_correct` and `deduced`), otherwise null |
| `points` | Difficulty points from a correct serving: 1 easy, 3 medium, 5 hard |
| `wrong` | Options graded `wrong` at least once, so known to be incorrect |

Rules:
- **`answer` is recomputed from `servings` on every save** (`mtq.questions.annotate_answer`). Never edit
  it by hand; add servings instead.
- **A wrong answer reveals only that the chosen option is wrong,** not which option is right.
- **"Correct" means the game server accepts the answer.** It isn't independent proof. Example: the
  binomial question where "not enough information" is graded correct.
- Never use a model's guess or option 0 as a key.

## Status at the time of sharing (2026-11-29)

| | |
|---|---|
| questions | 441 (ancient_history 83, entertainment 83, philosophy_psychology 83, science_nature 83, high_school_science 55, university_knowledge 54) |
| servings | 442 (live 240, harvest 129, team:mike 73) |
| answer known (`server_correct`) | 292 |
| unknown | 149 (141 with at least one option known wrong) |

## Usage

```python
import sys; sys.path.insert(0, "src")
from mtq import questions
store = questions.load()                      # {qkey: question}
known = [q for q in store.values() if q["answer"]["text"]]
rows = questions.as_rows()                    # solver input: [{question_id, qkey, category, mode, text, options:[{id, text}]}]
questions.summary()                           # counts
```

- **Derived files**, rebuilt from the store: the label store `data/labels/labels.jsonl` (`mtq.labels.build_labels()`)
  and the eval sets `data/eval/*.jsonl` (`scripts/agent/build_eval_sets.py`).
- **Who writes it:** `scripts/harvest_questions.py` and `scripts/play.py` (official server only) append
  servings automatically.
- **Adding a teammate's export:** run `scripts/agent/import_team_questions.py <export.jsonl> --team <name>`.
  It's safe to rerun, and it doesn't re-import data that's already in the store.

## Intended use

These are **seen, development data**: for error analysis, prompt and model tuning, and regression
checks. They aren't an untouched test set. They must **not** be loaded into retrieval or prompts, or
used as an answer lookup while playing. The competition round serves different questions, and the
course rules expect the system to answer, not to look answers up.
