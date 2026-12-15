# The Million Token Question

Our system for the USI NLP 2026 quiz challenge: an agent that answers multiple-choice questions
in six categories, as text or speech, within the quiz's 30-second (text) and 60-second (voice)
deadlines. It uses only open-weight models: Elephant-1 served by vLLM, Ministral 3 14B served
by Ollama, and NVIDIA Parakeet for speech-to-text.

Start with [main.ipynb](main.ipynb). It imports the reusable code from `src/mtq` and runs in
local Jupyter (with inference on Vast.ai), in Colab, or in another Linux CUDA runtime. Read the
[challenge handout](handouts/README.md) before playing.

## The final system: Elephant ensemble (architecture 8)

Elephant-1 returns a probability for each answer option in one scoring call. It is fast and was
the most accurate single model we tested, so it answers every question first. Most of the time
it is confident and its answer is final. When it is not, the system collects more evidence in
parallel and only changes the answer if the combined evidence clearly favours another option.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 320, "curve": "basis"}}}%%
flowchart TD
    Q(["<b>Question</b><br/>29-second budget"])
    E["<b>Elephant-1 scores every option</b><br/>one vLLM call, about 0.7 s"]
    M{"Top-two margin<br/>≥ 0.6?"}
    A1(["<b>Answer: Elephant's choice</b><br/>about 78% of questions"])

    Q --> E --> M
    M -- yes --> A1
    M -- no --> J(( ))
    J --> R & V & G

    subgraph ENS ["Ensemble: in parallel, capped at 14 s"]
        R["<b>A. Rotated option orders</b><br/>Elephant rescores the 3 other<br/>cyclic orders of the options<br/>and averages the 4 tables<br/><br/><i>skipped for entertainment</i>"]
        V["<b>B. Ministral votes</b><br/>3 answers at temperature 0.7,<br/>at most 60 words of reasoning,<br/>each on a new option order<br/><br/><i>weight 1.0 for university, 0.5 other</i><br/><i>off for entertainment and</i><br/><i>science and nature</i>"]
        G["<b>C. Ministral programs</b><br/>2 Python programs in a sandbox,<br/>1 retry with the error message,<br/>counted only if a computed value<br/>matches exactly one option<br/><br/><i>university only, weight 1.25</i>"]
    end

    R & V & G --> P["<b>Log-linear pooling</b><br/>Elephant 1.0 + votes + programs<br/>failed or late sources drop out"]
    P --> D{"Another option<br/>wins by ≥ 0.1?"}
    D -- yes --> A2(["<b>Answer: pooled choice</b>"])
    D -- no --> A3(["<b>Answer: rotation-averaged</b><br/><b>Elephant choice</b>"])

    classDef io fill:#eef2ff,stroke:#6366f1,color:#1e1b4b
    classDef elephant fill:#e7f6ef,stroke:#16a34a,color:#052e16
    classDef ministral fill:#fff3e6,stroke:#ea7a14,color:#431407
    classDef step fill:#f1f5f9,stroke:#64748b,color:#0f172a
    class Q,A1,A2,A3 io
    class E,R elephant
    class V,G ministral
    class M,D,P step
    classDef junction fill:#64748b,stroke:#64748b
    class J junction
    style ENS fill:#fafafa,stroke:#94a3b8,stroke-dasharray:5 4,color:#334155
```

Green steps run on Elephant-1 (vLLM), orange steps on Ministral 3 14B (Ollama). The category of
the question decides which sources take part once Elephant is unsure:

| Category | A. Rotations | B. Ministral votes | C. Programs |
| --- | :---: | :---: | :---: |
| University knowledge | yes | weight 1.0 | yes |
| High-school science, ancient history, philosophy and psychology | yes | weight 0.5 | no |
| Science and nature | yes | no | no |
| Entertainment | no | no | no |

No category skips Elephant. Ministral never answers on its own: its votes and programs are
pooled with Elephant's probabilities, and they change the answer only when the pooled result
favours another option by at least 0.1. In entertainment, an unsure Elephant answer therefore
stays as it is.

**1. Elephant decides first.** The gap between the two highest option probabilities is the
routing signal. At 0.6 or more (about 78% of questions in the validation replay), the answer
is returned immediately, after about 0.7 seconds.

**2. Three sources of evidence run in parallel** within one 14-second budget:

- **Rotations.** Elephant tends to favour some positions. Scoring the three other cyclic
  orders of the options and averaging the four probability tables cancels that bias. We skip
  this for entertainment, where on the validation set it broke seven correct answers and fixed
  one.
- **Votes.** Ministral gives three sampled answers, each reasoning in at most 60 words over a
  differently ordered option list. The votes are switched off for entertainment and science and
  nature: those questions follow a source article, and there Ministral's general knowledge
  disagreed with the expected answer more often than Elephant did. For university questions the
  votes count fully (weight 1.0 instead of 0.5) because there they beat Elephant.
- **Programs.** For university questions, Ministral writes two short Python programs. A
  separate worker process (`mtq.program_worker`) runs them with an import allowlist, no file or
  `eval` access, and CPU and time limits. A program counts only if it *computes* a value that
  matches exactly one option, numerically, at the displayed precision, or as an equivalent
  expression (`5*k` matches `5k`). Programs that merely return an option's text are ignored:
  those were right about half the time, while numeric matches were right 22 times out of 24.
  A failed program gets one retry with its error message.

**3. Pooling.** The sources are combined log-linearly with weights `elephant: 1.0`,
`votes: 0.5`, `programs: 1.25`. A missing or failed source simply drops out. The answer moves
away from the rotation-averaged Elephant choice only when the pooled distribution prefers
another option by at least 0.1, so weak or conflicting evidence never overturns Elephant.

Every component's output is written to the trace, so the weights and margins can be re-tuned
offline from a single validation run without any model calls (see
[Re-tuning the ensemble](#re-tuning-the-ensemble)).

### Voice questions

A voice question arrives as five WAV recordings: the question and four options. They are turned
into an ordinary text question and passed to the same architecture.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 240}}}%%
flowchart LR
    W(["<b>5 WAV recordings</b><br/>question + 4 options"]) --> T["<b>Parakeet TDT 0.6B v2</b><br/>speech-to-text, one batch"]
    T --> S["<b>Clean</b><br/>strip laughter and fillers"]
    S --> F["<b>Repair</b><br/>Ministral fixes misheard words,<br/>word-level edits only"]
    F --> A["<b>Architecture 8</b><br/>as a text question"]
    A --> O(["<b>Answer</b>"])

    classDef io fill:#eef2ff,stroke:#6366f1,color:#1e1b4b
    classDef speech fill:#f3e8ff,stroke:#9333ea,color:#3b0764
    classDef ministral fill:#fff3e6,stroke:#ea7a14,color:#431407
    classDef elephant fill:#e7f6ef,stroke:#16a34a,color:#052e16
    class W,O io
    class T,S speech
    class F ministral
    class A elephant
```

The repair step is deliberately narrow (for example "Platinism" becomes "Platonism"): when the
model was allowed to rewrite freely, it changed answers. A failed or late repair keeps the
cleaned transcript.

### Results

| Evaluation | Architecture 8 | Elephant-1 alone |
| --- | ---: | ---: |
| Validation replay, 831 questions, against trusted labels | 615 / 707 (87.0%) | 608 / 712 (85.4%) |
| Same replay, against recorded server outcomes | 600 / 685 (87.6%) | 595 / 693 (85.9%) |
| Live rehearsal, text, 30 Nov | 49 / 60, 136 points | |
| Live rehearsal, voice, 30 Nov | 43 / 60, 98 points | |

Against server outcomes, the ensemble corrected 17 of Elephant's answers and broke 12. The
replay took 1.7 seconds per question on average. It used an earlier version of the category
settings, before rotations were turned off for entertainment and votes were raised for
university questions. Questions without a trusted label are not counted, which is why the
denominators differ.

## How we got here

We started with single-call baselines (architectures 1 and 2) on 128 recorded rehearsal
questions. Ministral 3 14B answered 108 correctly, ahead of Qwen3.5 9B (104) and Gemma 4 12B
(101), so it became our chat model. Adding Wikipedia search through the public API
(architecture 3) did not help (105 to 106 of 128) and made answers slower. Architecture 4 tried a bounded second reasoning pass on university
questions. The turning point was Elephant-1 (architecture 5): scoring the options
directly gave 111 of 128 on its own, and handing the questions where it was unsure (top-two
margin below 0.15) to Ministral raised that to 114 (89.1%). From then on Elephant made the first
decision and the work went into *when* and *how* to second-guess it. Architecture 6 checked
uncertain entity questions against a local Wikipedia passage index, accepting a change only with
an exact supporting quote. Architecture 7 gave Ministral tools (a calculator, SymPy, Pint unit
conversion and passage search) and scored 54 of 60 in a live rehearsal. Architecture 7b added
exact, hand-written solvers for recurring university question patterns (linear systems, cyclic
group orders, normal distributions, weekday offsets) and reached 54 of 60 again in its best live
run, but each new solver covered only one pattern. Architecture 7c tried native "thinking" with
Ministral Reasoning, but in smoke tests neither reasoning model finished an answer within the
time budget, so 7b stayed our live system. Architecture
8 replaced the growing set of special cases with a general ensemble: instead of trusting one
fallback, it pools several independent kinds of evidence and changes Elephant's answer only
when they agree. Its settings were tuned on a merged validation set of 831 saved questions using
the recorded traces, and the voice pipeline was added on top.

All the earlier architectures remain selectable in section 3 of the notebook for comparison.

| ID | Name | Idea |
| --- | --- | --- |
| 1 | `single_call_confidence` | Chat model answers and reports a confidence (threshold 0.8 in live runs) |
| 2 | `single_call` | Chat model answers in one call |
| 3 | `wikipedia_rag` | Search Wikipedia, answer from up to three article introductions |
| 4 | `bounded_verification` | Re-check university answers with a five-second reasoning call |
| 5 | `elephant_decision` | Elephant-1 option scoring, optional Ministral fallback below a margin |
| 6 | `evidence_gated_retrieval` | Local passage index; changes need an exact quote |
| 7 | `elephant_tools` | Elephant plus a tool-using Ministral fallback |
| 7b | `elephant_tools_7b` | 7 plus exact university solvers and a verified calculator |
| 7c | `elephant_tools_7c` | 7b plus one bounded native-thinking pass |
| 8 | `elephant_ensemble` | Final system, described above |

## Setup

### Local Jupyter

Install Python 3.10+ and [uv](https://docs.astral.sh/uv/), then from the repository root:

```sh
uv sync
```

Open `main.ipynb` and select the project's `.venv` kernel. Copy your settings into a local
`.env` file (never commit it):

| Variable | Purpose |
| --- | --- |
| `VLLM_BASE_URL`, `VLLM_SERVED_MODEL` | Elephant-1 server and model ID (default `elephant-4bit` for a remote server) |
| `VLLM_API_KEY`, `VLLM_CA_BUNDLE` | Optional HTTPS credentials for the vLLM server |
| `OLLAMA_BASE_URL` | Remote Ollama server; defaults to `http://127.0.0.1:11434` |
| `PARAKEET_BASE_URL` | Remote speech-to-text worker for voice questions |
| `MTQ_USERNAME`, `MTQ_PASSWORD` | Quiz credentials for the status and live sections |

### Inference on Vast.ai

Elephant-1 needs a CUDA GPU and a vLLM build with Elephant-1 slot-decision support. We run
Elephant-1, Ollama (Ministral) and the Parakeet worker on one Vast.ai instance and forward their
ports to the notebook machine over SSH. The [Vast.ai setup guide](VASTAI_setup.md) has the
template, start-up script and tunnel command. With the tunnel open, set `VLLM_BASE_URL`,
`OLLAMA_BASE_URL=http://127.0.0.1:11434` and `PARAKEET_BASE_URL=http://127.0.0.1:18100`. For
architecture 8, set `OLLAMA_NUM_PARALLEL=4` (or higher) on the Ollama server so that the
concurrent votes and programs do not queue.

### Colab or another Linux CUDA runtime

Clone or upload the whole checkout. The notebook searches the kernel's working directory and its
parents (and `/content/NLP_code` on Colab); otherwise set `PROJECT_DIR_OVERRIDE` in section 1 or
the `MTQ_PROJECT_DIR` environment variable. On CUDA, section 2 installs the Python dependencies
into the kernel, and section 4 installs and starts Ollama and pulls the models (about 24 GB for
the full comparison set; set `prefetch=False` in `start_chat_model` to pull only the selected
one). The voice section installs NeMo in a separate environment and starts Parakeet locally.

Without `VLLM_BASE_URL`, the Elephant architectures expect a vLLM server on
`http://127.0.0.1:8000`. `mtq.notebook_setup.setup_elephant` can install a nightly vLLM build in a
separate environment and start Elephant-1 there (an 18.8 GB download):

```sh
uv venv --python 3.12 /tmp/mtq-vllm
uv pip install --python /tmp/mtq-vllm/bin/python --prerelease allow vllm \
  --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly
```

To pull the chat models manually:

```sh
ollama pull ministral-3:14b
ollama pull qwen3.5:9b
ollama pull gemma4:12b
```

## Running

### Validation replay

Section 6 of the notebook replays `local_test/validation.jsonl` with the selected architecture
and scores it without contacting the quiz server. Live rounds are the test set. Each question
gets the live 30-second budget minus a network margin, and the trace is written incrementally to
the ignored `local_test_results/` folder. Set `LOCAL_TEST_LIMIT` for a shorter run. See
[EVALUATION.md](EVALUATION.md) for the procedure and trace format.

The validation set merges the shared question store with our own recorded questions:

```sh
unzip local_test/questions.zip -d /tmp/mtq-questions
python -m mtq.validation_set /tmp/mtq-questions/questions/questions.jsonl local_test/checked_labels.json \
  local_test/validation.jsonl local_test/round2_text.jsonl local_test/round2_text_answered.jsonl \
  local_test/rehearsal_live_20261123.jsonl local_test/rehearsal_live_20261125.jsonl
```

Only server outcomes and the labels in `checked_labels.json` (each re-derived by a calculation)
are scored; a server outcome takes precedence even when it looks doubtful. Other hand or model
labels are kept under `proposed_answers` and not scored. The report also sums quiz points
(+1/+3/+5 by difficulty, -1 for a wrong answer).

### Re-tuning the ensemble

```python
from mtq.ensemble_tuning import grid_search, load_report
from mtq.local_test import load_questions

best = grid_search(load_report(TRACE_PATH), load_questions("local_test/validation.jsonl"))[:5]
```

Prefer simple settings that hold across categories, then confirm them on live questions.

### Live questions

Section 7 reads the round ID, practice flag and pending question. Sections 8 (text) and 9
(voice) submit real answers and are off by default: set `LIVE_ROUND_ID` / `VOICE_ROUND_ID` and
`LIVE_PRACTICE` / `VOICE_PRACTICE` from the status output, then set `RUN_LIVE` or
`RUN_LIVE_VOICE` to `True`. The runner warms the models first, asks the questions one at a time
across all six categories, checks the round and pending state before each one, and stops on any
uncertain operation. If it stops, read the status and the trace before restarting: an
unanswered question must expire first. Traces go to the ignored `live_results/` folder.

The challenge allows one process per team and one pending question at a time; respect the
request rate and round boundaries.

### Local passage index (architectures 6, 7, 7b)

Prepare a UTF-8 JSONL file of Wikipedia articles or passages with `title` and `text` fields and
build the SQLite FTS5 index:

```sh
python -m mtq.passages /path/to/wikipedia.jsonl local_test/wikipedia.sqlite3
```

Or set `PASSAGE_CORPUS` in section 3 to build a missing index from the notebook.

## Development

```sh
uv run python -m unittest discover -s tests
```

The tests mock all model and quiz-server calls.

| Path | Contents |
| --- | --- |
| `main.ipynb` | Entry point: setup, evaluation and live runs |
| `src/mtq/notebook_setup.py` | Runtime setup: locating the checkout, installing and starting servers |
| `src/mtq/strategies/` | The architectures; `__init__.py` registers them by ID |
| `src/mtq/notebook.py` | Notebook helpers: building strategies, warmups, quiz login, progress |
| `src/mtq/live.py`, `local_test.py` | Live runner and offline replay |
| `src/mtq/*_worker.py` | Sandboxed workers for programs, tools, retrieval and speech |
| `tests/` | Unit tests |

To add an architecture, register a class in `src/mtq/strategies/__init__.py`. It needs a
`name`, a boolean `supports_confidence`, a JSON-serializable `configuration()` and
`predict(question, timeout=...)` returning a mapping with `option_id` (plus `confidence` when
`supports_confidence` is true, and optionally `raw_response`). It must respect the timeout
across all its work. Configuration and responses are written to traces, so never put
credentials in them.
