# The Million Token Question: agentic MCQ bot (USI MAI · NLP 2026)

A system that plays the course quiz server: it asks for a question in one of 6 categories, answers one of
4 options within the deadline (30 s for text, 60 s for voice), and logs everything it did. It uses
open-weight models only (≤ 14B parameters, one 24 GB GPU), served by Ollama on a rented GPU and reached
through an SSH tunnel.

- **Rules, conventions and every measured number:** [AGENTS.md](AGENTS.md). Read it before changing code.
- **Latest experiment report:** [docs/reports/system_and_experiments_2026-11-29.md](docs/reports/system_and_experiments_2026-11-29.md).
- **GPU host setup:** [docs/vast_setup.md](docs/vast_setup.md). Question store: [docs/question_store.md](docs/question_store.md).

## Architecture (state on 2026-11-29)

```
            quiz server (HTTPS, one session cookie)
                 │  text question        │  voice question: 5 WAV URLs
                 ▼                       ▼
         mtq.client.QuizClient ── mtq.asr.voice_to_text ── download 5 clips in parallel
                 │                       │                 Whisper large-v3-turbo (beam 5) on the GPU host
                 │                       │                 snap_true_false ("Vals vals" -> "False, False")
                 ▼                       ▼
           mtq.system.System  (router + experts, same code offline and live)
                 │
     mtq.router.route  (rules, no model call)
       ├─ "math"      university_knowledge, LaTeX, numeric options + calculation cue
       │               mtq.math_expert: qwen3.5:9b writes Python (program of thought), mtq.pytool runs it
       │               (import whitelist, timeout), then a one-token A-D scoring call. Streams and stops at
       │               the time budget (hard cutoff timer).
       ├─ "escalate"  the 4 Wikipedia categories (ancient_history, entertainment, science_nature,
       │               philosophy_psychology)
       │               1) ensemble letter answer; 2) only if the members disagree: Wikipedia RAG
       │               (mtq.rag_expert + mtq.wiki: titles + full-text search, BM25 passages) and the two
       │               probability vectors are averaged (mtq.escalation, hard timeout).
       └─ "letter"    everything else (high_school_science): ensemble letter answer
                 │
     ensemble letter answer (mtq.ensemble): each member reads the A-D logprobs of ONE token,
     probabilities are averaged. No generation, ~0.3 s per member, calibrated confidence for free.
                 │
     decision -> answer (or abstain below --threshold) -> mtq.tracing.RunLogger -> data/runs/<run_id>/
```

| Mode | Ensemble | ASR | Why |
|---|---|---|---|
| **text** | `qwen3.5:9b:v2` + `ministral-3:14b:v3` + `gemma4:12b:v3` (~23 GB VRAM) | none | best offline accuracy (0.977) |
| **voice** | `qwen3.5:9b:v2` + `gemma4:12b:v3` (~13 GB) | Whisper large-v3-turbo, resident on the GPU | the 3 models + Whisper don't fit in 24 GB; swapping caused CUDA out-of-memory failures |

`qwen3.5:9b` also runs the math and RAG experts, so it is always loaded. All models are ≤ 14.0B real
parameters (checked with Ollama `/api/show`; `qwen3:14b` and `phi4:14b` are 14.7–14.8B and not used).

### Results of the current system

| Run | Date | n | Correct | Score | Time per question (p50 / max) | Late |
|---|---|---|---|---|---|---|
| **Live Rehearsal, text** (3 models) | 2026-12-13 | 60 | 53 (0.883) | **+146** | 0.95 s / 14.3 s | 0 |
| **Live Rehearsal, voice** (2 models + Whisper) | 2026-12-13 | 60 | 47 (0.783) | **+128** | 2.4 s / 43.9 s | 0 |
| Live Rehearsal, text | 2026-11-29 | 30 | 28 | +70 | 1.08 s / 22 s | 0 |
| Live Rehearsal, voice | 2026-11-29 | 30 | 26 | +84 | 1.8 s / 23 s | 0 |
| Offline text, whole question store (3 models) | 2026-11-29 | 801 | 0.977 of 614 with a known answer | ≈ +1770 | 1.07 s / 28 s | 0 |
| Offline voice, 120 questions spoken by Kokoro TTS | 2026-11-29 | 120 | 105 | ≈ +294 | 1.5 s / 37 s | 0 |

Per category and run ids: [docs/reports/session_2026-12-13_65641244.md](docs/reports/session_2026-12-13_65641244.md).
Offline scores are estimates (points of the known difficulty, else 3; −1 for wrong). The offline sets are
biased towards questions our own earlier systems answered correctly (that is how answers become known),
so offline accuracy is optimistic. Live samples of 60 per mode are still small.

## Repository layout

```
src/mtq/            the system (imported by scripts and notebooks)
  client.py           every HTTP call to the quiz server (one requests.Session, rate limit, 409/410/429)
  system.py           System = router + experts; router.py the rules
  llm.py              Ollama one-token letter solver (A-D logprobs), prompts v1-v3
  ensemble.py         several letter solvers in parallel, averaged probabilities
  math_expert.py      program-of-thought agent with run_python (pytool.py)
  rag_expert.py, wiki.py   Wikipedia retrieval (polite: throttled, cached, 429 backoff)
  escalation.py       letter answer first, RAG only when the ensemble disagrees
  asr.py              voice: download clips, RemoteWhisper client, True/False snapping
  tracing.py, metrics.py, labels.py, questions.py   logs, metrics, label store, question store
  structured.py, blind_expert.py, math_specialist.py   earlier alternatives, still selectable (see AGENTS.md)
  challenge.py, local_test.py, ollama*.py   the shared skeleton from master
scripts/
  play.py             LIVE play (only when the team decides to run it; refuses the Competition round
                      without --competition)
  vast.py             rent / tunnel / set up / destroy the vast.ai GPU host; `asr` starts the Whisper service
  asr_server.py       Whisper HTTP service that runs on the GPU host
  tts_kokoro.py       Kokoro TTS on the GPU host (builds the offline voice test set)
  harvest_questions.py, gcp_create_vm.sh, vm_setup.sh
  agent/
    eval_offline.py     offline text evaluation over the question store
    voice_offline.py    offline voice evaluation (Kokoro or Windows-SAPI speech -> Whisper -> system)
    kokoro_set.py       builds the Kokoro voice test set (data/audio/kokoro/)
    mock_quiz_server.py local copy of the quiz server (text and voice) for testing clients
    import_rehearsal_log.py, import_team_questions.py, build_eval_sets.py   question-store pipeline
data/runs/          one folder per run: config.json + events.jsonl (every prompt, logprob, timing, result)
artifacts/          computed results (metrics, benchmarks, ASR comparison, error analyses)
docs/               course documents, setup guides, reports
```

The one-off analysis and benchmark scripts behind the numbers in the reports (ASR benchmark, ensemble
re-scoring, error taxonomy, transcript-rewrite experiment, ...) were removed to keep the branch small; they
are in git history at commit `5002a4c` (`git show 5002a4c:scripts/asr_bench.py`).

Not in git: `.env` (credentials), `data/questions/questions.jsonl` (the question store, shared by Andrii),
`data/audio/` (recordings and synthetic speech), derived label/eval files.

## Running it

Local machine (no GPU needed): Python 3.12, `pip install -r requirements.txt`, copy `.env.example` to `.env`
and fill `MTQ_USERNAME`, `MTQ_PASSWORD`, `MTQ_WIKI_CONTACT` (an email or URL: Wikipedia allows ~200 req/min
with it, ~10 without), and `VAST_API_KEY` for the GPU host.

```bash
# 1. GPU host (costs money while it exists; destroy it when done)
python scripts/vast.py up --yes --disk 50 --models qwen3.5:9b ministral-3:14b gemma4:12b
python scripts/vast.py tunnel            # keep open: Ollama on :11434, ASR on :11500
#    Ollama runs with flash attention + 8-bit KV cache (set by vast.py): without them the 3 models don't fit and
#    Ollama silently moves qwen3.5 to the CPU. Check: all 3 listed and qwen3.5 size_vram == size
curl -s localhost:11434/api/ps

# 2a. text mode (3-model ensemble; the ASR server must NOT be running)
python scripts/play.py --mode text --model qwen3.5:9b --letter-mode ensemble \
    --ensemble "qwen3.5:9b:v2,ministral-3:14b:v3,gemma4:12b:v3" --escalate --per-category 5

# 2b. voice mode (2-model ensemble + Whisper resident on the GPU)
python scripts/vast.py ssh "curl -s localhost:11434/api/generate -d '{\"model\":\"ministral-3:14b\",\"keep_alive\":0}'"
python scripts/vast.py asr --asr-resident
python scripts/play.py --mode voice --model qwen3.5:9b --letter-mode ensemble \
    --ensemble "qwen3.5:9b:v2,gemma4:12b:v3" --escalate --per-category 5 --margin 3
#    back to text mode: stop the ASR server (it holds ~1.5 GB of VRAM):
python scripts/vast.py ssh "for p in \$(pgrep -x python); do grep -qa asr_server /proc/\$p/cmdline && kill \$p; done"

# offline evaluation (no quiz server)
python scripts/agent/eval_offline.py --model qwen3.5:9b --letter-mode ensemble --escalate      # text, question store
python scripts/agent/voice_offline.py --audio-dir data/audio/kokoro --escalate --ensemble "qwen3.5:9b:v2,gemma4:12b:v3"

python scripts/vast.py destroy           # deletes the host, its disk and models
```

Etiquette for the live server: one process per team account, never two loops at once, and never the
Competition round except for the final run the team starts on purpose (AGENTS.md §3).
