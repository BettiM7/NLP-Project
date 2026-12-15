# The Million Token Question: Attention Finds Money (team05)

Three independent systems for the USI NLP 2026 quiz challenge, one per team member. Each folder is
the complete tree of that member's branch (`mike`, `andrii/text`, `fatih`), including its own copy
of the shared `mtq` skeleton, dependencies and documentation. The merge commit keeps each branch's
history.

| Folder | Final architecture | Models | Live Rehearsal (latest) | Docs |
| --- | --- | --- | --- | --- |
| [`mike/`](mike/) | Architecture 8, Elephant ensemble: Elephant-1 option scoring, escalating to Ministral votes and sandboxed programs when unsure; Parakeet ASR for voice | Elephant-1 (vLLM), Ministral 3 14B (Ollama) | text 49/60, voice 43/60 (2026-11-30) | [README](mike/README.md), [EVALUATION](mike/EVALUATION.md), [Vast.ai](mike/VASTAI_setup.md) |
| [`andrii/`](andrii/) | Router + 3-model letter ensemble with Wikipedia RAG escalation on disputed questions; Whisper large-v3-turbo for voice | qwen3.5:9b, ministral-3:14b, gemma4:12b (Ollama) | text 53/60, voice 47/60 (2026-12-13) | [README](andrii/README.md), [AGENTS](andrii/AGENTS.md) |
| [`fatih/`](fatih/) | Reliable checked hybrid: draft + check with a frozen local retrieval index; two faster-whisper small.en transcribers for voice | qwen3.5:9b, nomic-embed-text (Ollama) | text 49/60, voice 41/60 (2026-12-13) | [SUBMISSION](fatih/SUBMISSION.md), [setup](fatih/docs/submission-dec13.md) |

## Running a system

Every folder has a `run.py` with the same commands, already set to that member's final
architecture. Run it from inside the folder, in that folder's own environment, with credentials
(`MTQ_USERNAME`, `MTQ_PASSWORD`) in that folder's `.env`.

```bash
cd mike    # or andrii, fatih
python run.py status        # log in and print the round and score; requests no question
python run.py --help        # every command and option
```

| Command | `mike` | `andrii` | `fatih` |
| --- | --- | --- | --- |
| `status` | yes | yes | yes |
| `offline` | `local_test/validation.jsonl` | question store (`data/questions/`, shared separately) | — |
| `rehearsal` | `--round-id N --mode text\|voice` | `--mode text\|voice` | text and voice in one batch |
| `competition` | needs `--play-competition` | needs `--play-competition` | needs `--play-competition` and round/count flags |

`rehearsal` and `competition` submit real answers and change the team score. Run one process per
team account at a time.

### Environment per folder

The three folders are separate projects, and all of them name their package `mtq`. Give each its
own virtual environment and don't install two of them into the same one.

- **mike:** `uv sync`, then an Elephant-1 vLLM server and Ollama (local CUDA or Vast.ai, see
  `VASTAI_setup.md`); set `VLLM_BASE_URL` and `OLLAMA_BASE_URL` in `.env`.
- **andrii:** `pip install -r requirements.txt`; GPU host with `python scripts/vast.py up` and
  `python scripts/vast.py tunnel` (see `README.md` → "Running it").
- **fatih:** `pip install -e '.[audio,math]'`, the Ollama models and Whisper weights listed in
  `docs/submission-dec13.md`.

## Layout

```
mike/       branch mike         notebook-driven system (main.ipynb), architectures 1-8
andrii/     branch andrii/text  scripts-driven system (scripts/play.py), run logs in data/runs/
fatih/      branch fatih        competition runner (scripts/run_final_quiz.py), frozen corpus
handouts/   course handouts
```
