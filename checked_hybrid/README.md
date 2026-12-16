# Checked hybrid · Mehmet Fatih Tekin

**Official Competition round 4: 96/120 correct (80%), +261 points.** Text scored 52/60 and voice 44/60. Start with the [final notebook](notebooks/checked_hybrid_final.ipynb) for the design, two local examples, six category totals and all 120 answer outcomes. The [result summary](results/competition_summary.json) records counts, points and timings by category and mode.

### How it answers

A math solver handles supported calculations when the result maps to a unique option. Otherwise, local Qwen3.5 9B drafts an answer and checks the options in a separate call. Disagreement or a request for evidence triggers lexical and embedding search over 12,908 frozen Wikipedia passages. Qwen sees up to five passages before the solver validates the option ID. For voice, faster-whisper small.en transcribes each clip on CPU and retries empty or repetitive speech before the same answer pipeline runs. [Rehearsal error analysis](docs/dec13-live-candidate.md)

### Local setup

From the team repository root on macOS or Linux, create an environment dedicated to this system. Use Python 3.12 with the team launcher. Start Ollama locally and install the Hugging Face CLI for the weight download.

```sh
cd checked_hybrid
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[audio,math]' jupyterlab
ollama pull qwen3.5:9b
ollama pull nomic-embed-text
hf download Systran/faster-whisper-small.en --revision d1d751a5f8271d482d14ca55d9e2deeebbae577f --local-dir local_models/whisper-small-en
python -m jupyterlab notebooks/checked_hybrid_final.ipynb
```

The frozen corpus, vectors and synthetic WAVs are bundled. Setup verifies the corpus checksums and both Ollama model digests. Turn on `RUN_LOCAL_DEMO` in the notebook to try text and voice. The results can be read without model weights.

### Team launcher and CLI

The team launcher uses `run.py`. Set `MTQ_USERNAME` and `MTQ_PASSWORD` in a private local `.env` for quiz access. Run `python run.py status` to inspect the round. See `python run.py competition --help` and `python run.py rehearsal --help` for live commands. Both consume team questions. To resume an accounted pause or pre-submission timeout, pass the original schedule, `--resume-from` checkpoint and a fresh `--output` path. The runner verifies the round, pending question and score before continuing.

Run the local checks with `python -m unittest discover -s tests`.
