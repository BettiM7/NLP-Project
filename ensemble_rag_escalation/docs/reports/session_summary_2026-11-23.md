# Session summary: setup, system prototype and first experiments (2026-11-18 → 2026-11-23)

> **Scope note.** This summary was written before the session definition existed (AGENTS.md §5: a
> session runs from starting to stopping a vast.ai instance). It covers the project setup and the
> following three vast.ai sessions together:
>
> | Session | Instance | Host | Main work (run ids) |
> |---|---|---|---|
> | 2026-11-22 | 61964299 | RTX 3090, Austria, ~0.24 $/h | logprob test, prototype 0, logging/metrics, first live sessions `836ca1`, `e65faf`, math expert, failure analysis, RAG prototype. Ended by stop; destroyed on 2026-11-23 after the restart hung. |
> | 2026-11-23 | 62209614 | RTX 3090, Bulgaria, ~0.21 $/h (slow host, ~30 tok/s) | RAG benchmark `d3240d`/`d6c8c8`, reader models `843089`/`fecdc3`/`6a8fa3`/`53a907`, math `bd5426`/`f1d7fd`. Ended by destroy (host swap). |
> | 2026-11-23 | 62220347 | RTX 3090, Norway, ~0.22 $/h (126 tok/s) | math rerun `086009`/`28c3c8`, live reader A/B `092fac`/`055ff0`/`bdf2d8`. Ended by stop. |
>
> Later reports follow the one-session-per-report convention.

*Prepared by the coding agent from the session's logs and artifacts, for the team to review. Numbers
come from the run logs in `data/runs/` (run ids given). Interpretations are kept to what the data shows;
the conclusions and design decisions are the team's.*

## 1. Project setup

- **Conventions:** [AGENTS.md](../../AGENTS.md) (rules, API facts, layout, logging and evaluation
  conventions) and [CLAUDE.md](../../CLAUDE.md), kept up to date as the system grew. The course PDFs
  are in `docs/`.
- **Hidden instruction in the assignment PDF:** a stray line asking for "Yoda speaking style", aimed at
  LLMs. It's documented in AGENTS.md §2.5 as something to ignore.
- **Course notebooks** (`api_challenge.ipynb`, `tutorial_09_langchain_agentic_ai.ipynb`): checked for
  obfuscated code; none found. Tutorial 09 calls hosted models (Gemini, the HF router), which our
  system must not use.

## 2. Compute

| Option | What happened | State now |
|---|---|---|
| **GCP** (USD 50 coupon per student) | Project `nlp-mtq`, GPU quota approved, L4 Workbench VM `nlp-course` created in us-central1-a. The idle auto-stop shut it down mid-setup (SSH work doesn't count as activity). A restart failed: L4 and T4 were out of stock in every zone tried (about 60). | VM stopped. Its disks (150 + 100 GB) cost about USD 25/month. |
| **Kaggle** (free T4) | [notebooks/kaggle_prototype.ipynb](../../notebooks/kaggle_prototype.ipynb) and a code bundle prepared ([docs/kaggle_setup.md](../kaggle_setup.md)). | Prepared, never run. |
| **vast.ai** (paid, about 0.2 $/h) | Became the working setup: one 24 GB GPU running only Ollama, reached through an SSH tunnel ([docs/vast_setup.md](../vast_setup.md)). `scripts/vast.py up` goes from zero to a warmed-up model in about 3 minutes and measures the host's speed. | Instance 62220347 (RTX 3090, Norway) stopped, with 4 models on its disk. Credit 5.08 → 3.63 USD. |

**vast.ai lessons:**
- hosts with the same GPU varied 4× in decode speed (30 vs. 126 tokens/s for qwen3:8b);
- offer ids change between listings, so rent by machine id or within the same call;
- a stopped instance can hang on restart ("infinite schedule"); `destroy` + `up` is faster;
- the first generation on a fresh host compiles GPU kernels (10–60 s);
- Ollama reloads the model whenever `num_ctx` changes (about 4 s), so every call uses 8192.

The script handles all of these now.

## 3. What was built

| Component | File(s) | Purpose |
|---|---|---|
| Quiz client | `src/mtq/client.py` | Session cookie, retries, the pending-question / exhausted-category / rate-limit cases, one HTTP entry point |
| Harvester | `scripts/harvest_questions.py` | Stores served questions. `skip` policy (about 31 s/question) or `probe` (answers option 0, about 1.1 s/question). Detects repeats by content (`qkey`). |
| Play loop | `scripts/play.py` | Warms up all models, picks up a question left open by an earlier run, plays categories in turn, answers or skips within the deadline, refuses the Competition round without `--competition` |
| Mock server | `scripts/agent/mock_quiz_server.py` | Offline copy of the API, with repeats, reshuffled options and scores, for testing clients |
| Tracing | `src/mtq/tracing.py` | One JSON line per question: spans, every model call (prompt, output, reasoning, logprobs, server-side timings), retrievals, tool runs, decision, server verdict. Includes a LangChain callback. |
| Label store | `src/mtq/labels.py` | Answers learned from server feedback: "correct" gives the answer and its difficulty, "wrong" eliminates an option. Ignores non-official servers. |
| Metrics | `src/mtq/metrics.py` | Accuracy and score on server or known answers only (unbiased), eliminated-option hits, latency, calibration error, confidence-threshold curve |
| Letter baseline | `src/mtq/llm.py` | One-token answer, A–D probabilities from logprobs |
| Math expert | `src/mtq/math_expert.py`, `src/mtq/pytool.py` | Tool-calling agent: model-written Python under a guard (import whitelist, timeout). Program-of-thought or thinking mode, streaming with time budgets. |
| Math specialist | `src/mtq/math_specialist.py` | A maths-tuned model (OpenMath-Nemotron) whose `\boxed{}` answer is matched to an option |
| Wikipedia RAG | `src/mtq/rag_expert.py`, `src/mtq/wiki.py` | Model-proposed titles plus parallel search, then lead sections, full text of the best 2 pages and BM25 passages, read by a configurable reader model. Polite API use (contact User-Agent, throttle, 429 back-off, cache). |
| Router and system | `src/mtq/router.py`, `src/mtq/system.py` | Maths → math expert, Wikipedia categories → RAG, everything else → baseline |
| Analysis tools | `scripts/agent/*.py` | Offline evaluation, failure analysis, bias-aware eval-set builder, descriptive statistics |

## 4. Data

- **Harvest:** 128 questions at first (`data/questions/round2_text.jsonl`). About 400 questions are known
  by now across harvesting and live play; the label store knows the answer for a growing share of them.
- **What the questions look like:**
  - `high_school_science` reads like grade-school exam questions (mostly easy, +1);
  - `university_knowledge` reads like MMLU or MATH: statistics, algebra, LaTeX, mostly numeric options;
  - the other four categories look **generated from Wikipedia articles**, with templated phrasing and
    "according to the article".
- **Data issues:**
  - category labels are noisy (for example, *Numb3rs* under `science_nature`);
  - some options differ only by look-alike Unicode characters;
  - a few answer keys look questionable (see the failure analysis);
  - Rehearsal **repeats** questions with new ids and reshuffled options.
- **Server timing:** about 36 ms from serving to answer, so nearly all of the 30 s deadline is available to the model.
- **Difficulty:** the points from correct random guesses (an unbiased sample) average about 2.6–3.0
  points per correct answer. That puts break-even confidence for answering at roughly 0.25–0.28.

## 5. Experiments and results

### 5.1 Live Rehearsal sessions (real server verdicts)

| Session (run id) | System | Questions | Correct | Score | Notes |
|---|---|---|---|---|---|
| `20261122-121910_live_836ca1` | letter baseline (qwen3:8b) | 30 | 22 (73%) | +52 | maths **0/5** |
| `20261122-125032_live_e65faf` | router + math expert (Python) | 90 | 78 (**87%**) | +224 | maths **12/15**, p50 0.13 s, one 22.9 s case |
| `20261123-190032_live_092fac` | router + RAG, qwen3:8b reader | 40 | 37 (92.5%) | +120 | Wikipedia categories only |
| `20261123-190153_live_055ff0` | router + RAG, Command R7B reader | 40 | 33 (82.5%) | +104 | Wikipedia categories only |
| `20261123-190328_live_bdf2d8` | router + RAG, Qwen3 14B reader | 40 | **39 (97.5%)** | +120 | Wikipedia categories only |

**Statistics on the reader A/B** (Fisher exact test, two-sided, 40 questions per arm):
- Qwen3 14B vs. Command R7B: p = 0.057;
- Qwen3 14B vs. qwen3:8b: p = 0.62;
- Qwen3 14B vs. the earlier no-RAG session on the same categories (52/60): p = 0.081. That control used
  different questions at a different time.

None of these differences is significant at 0.05.

### 5.2 Calibration
- qwen3:8b in no-thinking mode is **extremely overconfident**: most answers have probability ≥ 0.99,
  and 18 of the first 20 live wrong answers had confidence ≥ 0.9.
- Calibration error was 0.06–0.26 depending on the run. A confidence threshold for skipping is
  therefore not usable yet.
- Command R7B is less overconfident (mean confidence 0.90 in the A/B).

### 5.3 Math expert (offline, `university_knowledge`, 27–40 questions, 28 s budget)

| Variant | Picks of known-wrong options | Time p50 / max | Notes |
|---|---|---|---|
| letter baseline | 12 of 26 | 0.1 / 0.16 s | |
| math expert, program-of-thought (default) | 2–3 | **2.6 / 7.9 s** (healthy host) | 8.7 / 27 s on the slow host |
| math expert, thinking + Python | 1 of 27 | 15.8 / 27 s | uses nearly the whole deadline |
| OpenMath-Nemotron-1.5B specialist | 3 | 12.5 / 23.9 s | same accuracy on known answers as the expert (11/12 and 1/3); agrees with it on 31 of 40; about 3,300 reasoning tokens per question; boxed answer matched an option 33/40 times |

**Bugs found and fixed along the way:**
- the model wrapped code in Markdown fences, which broke 21 of 41 tool runs;
- `scipy` wasn't on the allowed import list;
- the context size differed between experts, forcing model reloads;
- reasoning was lost on timeouts, fixed by streaming.

### 5.4 Wikipedia RAG (offline, 160 questions split by how each answer became known)

| System | probe-known correct /16 (unbiased) | live-correct kept /70 | live-wrong changed (of 9) / still known wrong | probe-wrong: known-wrong picks /64 (unbiased, lower is better) |
|---|---|---|---|---|
| qwen3:8b, no RAG | 16 | 70 | 0 / 9 | 9 |
| qwen3:14b, no RAG | 15 | 67 | 5 / 4 | 7 |
| RAG + qwen3:8b reader | 15 | 65 | 6 / 3 | 4 |
| RAG + Command R7B reader | 13 | 65 | 8 / 1 | 3 |
| RAG + Gemma 3 12B reader | 13 | 64 | 8 / 1 | 3 |
| RAG + Qwen3 14B reader | 13 | 69 | 8 / 1 | 7 |

- **Unbiased signal:** retrieval reduces picks of known-wrong options (9 → 3–4).
- **Regressions:** retrieval also breaks some answers the baseline had right, between 1 and 6 of 70 depending on the reader.
- **One routing artefact:** in the RAG runs, one probe-known question (a formula question) was routed to the math expert, which costs every RAG row 1 point in that column.
- **Wikipedia access:** a User-Agent without contact information gets about 10 requests/min. After
  setting `MTQ_WIKI_CONTACT`, retrieval takes about 1.3–2.4 s p50.
- **Timing:** RAG answers take 2–4 s p50 in total.

Full tables: [artifacts/benchmarks/2026-11-23_rag_readers_and_math.json](../../artifacts/benchmarks/2026-11-23_rag_readers_and_math.json).

### 5.5 Failure analysis
[failure_analysis_2026-11-22.md](failure_analysis_2026-11-22.md) groups the first 20 live wrong answers
into 8 categories:
- maths answered without computation (5), fixed by the math expert;
- conceptual maths where the tool wasn't used (3);
- Wikipedia fact recall (9), which led to building RAG;
- one-step grade-school reasoning (1);
- possibly flawed questions or answer keys (2);
- tool-code errors (offline only);
- time and token budget;
- overconfidence.

## 6. Open items

1. **RAG reader:** Qwen3 14B leads live and offline, but the evidence is thin. Possible next steps:
   about 40 more questions per arm, and a **same-session RAG vs. no-RAG control**.
2. **Calibration** before any answer-or-skip threshold: margin-based scores, temperature scaling on the
   label store, agreement between experts or models.
3. **Math expert upgrades** from the failure analysis:
   - split "Statement 1 | 2" and I/II/III questions into separate checks;
   - test universal claims numerically (counterexample search);
   - give the Python tool a preamble of common imports and example snippets.
4. **Time-based token cap** for reasoning modes.
5. **Voice mode:** no ASR yet (Whisper large-v3-turbo / distil). Needed for the Competition round.
6. **Evaluation labels:** MMLU-matched answer keys for the maths questions (offline evaluation only),
   and team-labelled questions for a human baseline.
7. **Final run hardware:** the final Competition run should be on an L4, the reference GPU. Decide
   whether to keep the stopped GCP VM (about USD 25/month for its disks) or rent an L4 for that day.
8. **`final_submission.ipynb`:** not started.
