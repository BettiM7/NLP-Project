# The Million Token Question: Attention Finds Money (team05)

Three independent systems for the USI NLP 2026 quiz challenge, one per team member, each in a
folder named after its architecture. Each folder is the complete tree of that member's branch,
including its own copy of the shared `mtq` skeleton, dependencies and documentation. The merge
commit keeps each branch's history.

**Quick start:** open [launcher.ipynb](launcher.ipynb), choose `SYSTEM` (default
`ensemble_rag_escalation`) and run it top to bottom. It builds the chosen folder's environment in the
background, lists anything missing with the fix, and runs whatever is available. Live runs stay off
until you set their flags.

| Folder (author, branch) | Final architecture | Models | Live Rehearsal (latest) | Docs |
| --- | --- | --- | --- | --- |
| [`elephant_ensemble/`](elephant_ensemble/) (Mike, `mike`) | Architecture 8, Elephant ensemble: Elephant-1 option scoring, escalating to Ministral votes and sandboxed programs when unsure; Parakeet ASR for voice | Elephant-1 (vLLM), Ministral 3 14B (Ollama) | text 49/60, voice 43/60 (2026-11-30) | [README](elephant_ensemble/README.md), [EVALUATION](elephant_ensemble/EVALUATION.md), [Vast.ai](elephant_ensemble/VASTAI_setup.md) |
| [`ensemble_rag_escalation/`](ensemble_rag_escalation/) (Andrii, `andrii/text`) | Router + 3-model letter ensemble with Wikipedia RAG escalation on disputed questions; Whisper large-v3-turbo for voice | qwen3.5:9b, ministral-3:14b, gemma4:12b (Ollama) | text 53/60, voice 47/60 (2026-12-13) | [README](ensemble_rag_escalation/README.md), [AGENTS](ensemble_rag_escalation/AGENTS.md) |
| [`checked_hybrid/`](checked_hybrid/) (Fatih, `fatih`) | Reliable checked hybrid: draft + check with a frozen local retrieval index; two faster-whisper small.en transcribers for voice | qwen3.5:9b, nomic-embed-text (Ollama) | text 49/60, voice 41/60 (2026-12-13) | [SUBMISSION](checked_hybrid/SUBMISSION.md), [setup](checked_hybrid/docs/submission-dec13.md) |

## Running a system from the command line

Every folder has a `run.py` with the same commands, already set to that member's final
architecture. Run it from inside the folder, in that folder's own environment, with credentials
(`MTQ_USERNAME`, `MTQ_PASSWORD`) in that folder's `.env`.

```bash
cd ensemble_rag_escalation    # or elephant_ensemble, checked_hybrid
python run.py status        # log in and print the round and score; requests no question
python run.py --help        # every command and option
```

| Command | `elephant_ensemble` | `ensemble_rag_escalation` | `checked_hybrid` |
| --- | --- | --- | --- |
| `status` | yes | yes | yes |
| `offline` | `local_test/validation.jsonl` | question store (`data/questions/`, shared separately) | — |
| `rehearsal` | `--round-id N --mode text\|voice` | `--mode text\|voice` | text and voice in one batch |
| `competition` | needs `--play-competition` | needs `--play-competition` | needs `--play-competition` and round/count flags |

`rehearsal` and `competition` submit real answers and change the team score. Run one process per
team account at a time.

### Environment per folder

The three folders are separate projects, and all of them name their package `mtq`. Give each its
own virtual environment and don't install two of them into the same one. The launcher
creates `<folder>/.venv` for you.

- **elephant_ensemble:** `uv sync`, then an Elephant-1 vLLM server and Ollama (local CUDA or Vast.ai, see
  `VASTAI_setup.md`); set `VLLM_BASE_URL` and `OLLAMA_BASE_URL` in `.env`.
- **ensemble_rag_escalation:** `pip install -r requirements.txt`; GPU host with `python scripts/vast.py up` and
  `python scripts/vast.py tunnel` (see `README.md` → "Running it").
- **checked_hybrid:** use Python 3.12–3.14; `pip install -e '.[audio,math]'`, the Ollama models and Whisper weights listed in
  `docs/submission-dec13.md`.

## Layout

```
launcher.ipynb             entry notebook: choose a system, set up, check, run
launcher.py                its helpers (standard library only)
elephant_ensemble/         branch mike         notebook-driven system (main.ipynb), architectures 1-8
ensemble_rag_escalation/   branch andrii/text  scripts-driven system (scripts/play.py), run logs in data/runs/
checked_hybrid/            branch fatih        competition runner (scripts/run_final_quiz.py), frozen corpus
handouts/                  course handouts
```
