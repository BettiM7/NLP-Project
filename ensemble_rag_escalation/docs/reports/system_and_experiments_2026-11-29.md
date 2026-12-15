# System state and experiments: escalation, voice mode, ASR models, ensemble size (2026-11-29)

*Prepared by the coding agent from the run logs and artifacts, for the team to review. Every number comes
from a run in `data/runs/` or a file in `artifacts/` (named next to it). Where a result is uncertain it says
so; the conclusions for the notebook and the design decisions are the team's.*

Covers the work since the previous report ([session_summary_2026-11-23.md](session_summary_2026-11-23.md))
up to 2026-11-29: two vast.ai hosts (RTX A5000 63152690, Hungary, destroyed because SSH dropped every
~30 s; RTX 3090 63189172, Norway, 0.21–0.22 $/h, destroyed at the end). Credit went from 4.10 USD (at the host swap) to 2.11 USD.

## 1. Current architecture in one paragraph

A rule-based router (`mtq.router`) sends each question to one expert. `university_knowledge`, LaTeX and
"numeric options + calculation cue" go to the **math expert** (qwen3.5:9b writes and runs Python, then a
one-token A–D scoring call). The four Wikipedia categories go to **escalation**: a **letter ensemble** answers
first (each member reads the A–D logprobs of one token, probabilities averaged); only when the members
disagree does **Wikipedia RAG** run, and its probabilities are averaged with the ensemble's.
`high_school_science` uses the letter ensemble alone. Voice questions are transcribed by **Whisper
large-v3-turbo** on the GPU host and then go through the same system. Text mode uses 3 ensemble members
(qwen3.5:9b, ministral-3:14b, gemma4:12b), voice mode 2 (qwen3.5:9b, gemma4:12b) so that Whisper fits on the
GPU. Details and a diagram: [README.md](../../README.md).

## 2. Results of the current system

| Run | Run id | n | Correct | Score | p50 / max time | Late |
|---|---|---|---|---|---|---|
| Live text, 3 models + escalation | `20261129-192733_live_a00521` | 30 | 28 | +70 | 1.08 / 22.2 s | 0 |
| Live voice, 2 models + escalation + Whisper | `20261129-192501_live_1b8a9b` | 30 | 26 | +84 | 1.83 / 23.0 s | 0 |
| Offline text, 3 models (store, 801 q) | `20261129-174310_offline_0ac349` | 614 judged | 0.977 | ≈ +1770 | 1.07 / 28.4 s | 0 |
| Offline text, 2 models (same 801 q) | `20261129-171513_offline_fb7ccb` | 614 judged | 0.966 | ≈ +1740 | 0.41 / 28.0 s | 0 |
| Offline voice (Kokoro TTS), 2 models | `20261129-191658_offline_voice_deb8a6` | 120 | 105 | ≈ +294 | 1.48 / 36.7 s | 0 |
| Same 120 q, original text, 2 models | `20261129-191057_offline_voice_480023` | 120 | 113 | ≈ +334 | 0.33 / 28.4 s | 0 |

- The slowest questions are always `university_knowledge` (math expert, 10–23 s live).
- **Bias warning:** offline answers are known mostly because one of our systems got them right live
  (server verdicts) or by elimination. Offline accuracy is therefore optimistic, and comparisons between
  systems tested on these sets favour systems similar to the ones that produced the labels.
- Live samples are small (30): one question is 3.3 accuracy points.
- Team score after these runs: 2436 (Rehearsal).

## 3. Experiments that worked

### 3.1 Escalation: RAG only when the ensemble disagrees (`mtq.escalation`)
- Error analysis of the full offline run `20261129-102138_offline_5a0471` (542 judged): when the 3 members
  are unanimous, 15 errors out of 412 (≈ 4 %); 2–1 splits, 30 errors out of 62; 3-way splits, 5 out of 6.
  On disputed questions each member was right only ~40 % of the time.
- Blending RAG on the 62 disputed questions (weight 0.5): 33 correct / 20 known wrong, vs 29 / 33 for the
  ensemble alone. The weight was chosen on these same questions.
- Live A/B (`artifacts/benchmarks/2026-11-29_live_escalation_ab.json`): escalation 59/60, +196 (disputed
  11/12) vs ensemble 53/59, +181 (disputed 6/11). Fisher p = 0.061: suggestive, not conclusive.
- Cost: ≈ +2 s on the ~12 % of questions that escalate.

### 3.2 Voice mode, simplest pipeline (`mtq.asr`, `scripts/asr_server.py`)
- Download the 5 WAVs in parallel → one request to Whisper on the GPU host → transcripts into the unchanged
  text system. Live: ASR 1.3 s p50 for 5 clips, total 1.8 s p50.
- First live voice test (12 q, `20261129-155915_live_7e61a6`): 10/12, +28.

### 3.3 Beam 5 for Whisper
- Windows SAPI voice: WER question 0.293 → 0.236, options 0.350 → 0.264 for +0.03 s. On the Kokoro voice
  beam 1 and 5 are equal (option WER 0.049 both). Default is beam 5 (`artifacts/asr/2026-11-29_ab_beam1_vs_beam5.json`).

### 3.4 True/False snapping (`mtq.asr.snap_true_false`)
- Whisper hears a short "False, False" as "Vals vals" (4 times in 120 Kokoro questions). For "Statement 1 /
  Statement 2" questions this made the answer unreadable. Snapping misheard words to the closer of True/False
  (only for True/False option sets; duplicate pairs resolved) fixed both affected questions: 103 → 105 / 120.

### 3.5 A test voice closer to the server's (`scripts/agent/kokoro_set.py`)
- Windows SAPI speech is far harder to recognise than the server's recordings (SAPI question WER 0.27 vs
  live questions that came out nearly clean). Kokoro-82M (open neural TTS, 24 kHz mono like the server) gives
  question WER 0.025, much closer to what we saw live. **SAPI-based voice results overstate ASR problems**;
  use the Kokoro set (`data/audio/kokoro/`, 120 questions, 4 voices) for voice experiments. Whether the server
  actually uses Kokoro is not known.

## 4. Experiments that failed or didn't help (useful to know)

| Experiment | Result | Where |
|---|---|---|
| **Thinking mode for the math expert** | fixed 1, broke 3, 4 abstains; p50 26.9 s (too close to the 30 s deadline) | `artifacts/failures/2026-11-29_error_analysis.json` |
| **Question transcript as Whisper context** for the option clips (`initial_prompt`) | SAPI option WER 0.350 → 0.462 (worse); produced a Cyrillic word and "Did you see the reasoning?" for "Deductive reasoning"; live clips unchanged | `artifacts/asr/2026-11-29_ab_beam1_vs_beam1-ctx.json` |
| **LLM rewrite of transcripts** (`mtq.asr_fix.llm_fix`, removed in the 2026-12 cleanup) | SAPI 60 q: raw 41 → 45 correct (+7 / −3, sign test p ≈ 0.34, not significant). It **invents plausible options** ("Kirlingian Word" → "Hellenistic World"). Not tested on the Kokoro voice, where WER is already low. Code in commit `5002a4c`. | `artifacts/asr/2026-11-29_postproc_eval.json` |
| Tidy options (strip "?", "!") / tell the models the text was transcribed | 39 and 39 vs 41 raw: no help | same |
| **Other ASR models** (§5) | none beat Whisper large-v3-turbo on options | `artifacts/asr/bench_summary.json` |
| Whisper on the host CPU (Threadripper, default 4 threads) | 40 s per question: unusable | `artifacts/asr/bench/res_fw_turbo_cpu.json` |
| Silence padding (0.5 s) around short clips | no gain for Whisper; Parakeet v2 short-option WER 0.249 → 0.192, still worse than Whisper | bench files `*_pad.json` |
| **3-model ensemble + swapping Whisper in and out of VRAM** | on the 3090 Whisper did not fit next to the 3 models; evicting gemma4 and reloading it (5–9 s) raced with the next question; 2 of 6 mock voice questions failed with CUDA OOM (HTTP 500) | `scripts/asr_server.py` log; replaced by the 2-model voice setup |
| **2 models instead of 3 in text mode** | 0.966 vs 0.977 on 614 judged questions (≈ −30 points over 801 questions), faster (p50 0.41 vs 1.07 s). Re-scoring the members' logged logprobs gives the same ranking: trio 0.964, best pairs 0.952 (557 q) | `artifacts/ensemble/2026-11-29_pairs.json` |

### Where the voice pipeline still loses answers
Of the 8 questions lost to ASR on the Kokoro set (113 with original text vs 105 voiced), most are not
fixable by a better ASR model:
- maths written in LaTeX and read aloud literally ("$(2^{20} + …) \div 2^{17}$" → "220 plus 220 … backslash div
  217 dollar"). The server's TTS may read LaTeX differently; we have not checked how;
- transliterations (Egyptian "sqr-ꜥnḫ", "ḥm"), rare Greek/Latin terms ("Elenchus" → "A Lenkis", "Eromenos" →
  "Your aminos"), names ("Cheo Marquetti y su Conjunto");
- 2–3 questions changed answer although the transcript was essentially right (model noise on close calls).

## 5. ASR model comparison (Kokoro set, 120 questions, RTX 3090)

WER after normalisation (lower case, number words 0–20 as digits). "Short" = options of ≤ 3 words. Time = the
5 clips of one question, model warm. Scripts `scripts/asr_bench.py` (host) + `scripts/agent/asr_bench_report.py`, removed in the cleanup (commit `5002a4c`); results in `artifacts/asr/`.

| Model | Runtime | WER question | WER options | WER short | p50 time |
|---|---|---|---|---|---|
| Whisper large-v3-turbo, beam 5 (**used**) | faster-whisper int8_float16 | 0.025 | **0.049** | 0.166 | 0.87 s |
| Whisper large-v3-turbo, beam 1 | same | 0.024 | 0.049 | 0.151 | 0.85 s |
| Whisper large-v3, beam 5 | same | 0.028 | 0.050 | 0.154 | 1.60 s |
| distil-large-v3.5, beam 5 | same | 0.027 | 0.058 | 0.201 | 0.83 s |
| Parakeet-TDT-0.6B v3 | onnx-asr, CUDA | 0.025 | 0.054 | 0.189 | **0.14 s** |
| Parakeet-TDT-0.6B v2 | onnx-asr, CUDA | 0.023 | 0.061 | 0.249 | 0.14 s |
| Canary-1B v2 | onnx-asr, CUDA | 0.027 | 0.064 | 0.251 | 0.30 s |
| Qwen3-ASR-1.7B | qwen-asr, bf16 | **0.021** | 0.077 | 0.213 | 0.80 s |

- Qwen3-ASR's option WER is inflated by writing numbers as words ("Zero point seven", "Twenty-five percent").
- Candidates came from a web search of the Open ASR Leaderboard (snapshot May 2026). Granite Speech 4.1 2B
  (best leaderboard WER, keyword biasing in the prompt) was not tested: about 4–5 GB VRAM and slower.
- Options for the team: Parakeet v3 is 6× faster with slightly worse options; it would matter only if ASR
  time became a constraint (it is ~1.3 s of a 60 s deadline now).

## 6. Infrastructure lessons (save time next session)

- **Host quality varies a lot.** The A5000 in Hungary dropped SSH every ~30 s by the end; the Norway 3090
  (machine 3448, reliability 1.000 in `vast.py offers`) had no drops. Prefer high-reliability machines.
- **First load on a fresh host compiles kernels**: gemma4 took 33 s; the 60 s warm-up timeout once failed.
  Warm each model once on the host after `vast.py up`.
- **Disk**: 50 GB fills quickly (3 Ollama models ≈ 24 GB, pip caches 5 GB, each ASR model 1–4 GB). Clear
  `~/.cache/pip` and unused HF downloads.
- **onnxruntime ≥ 1.24** refuses model weights behind Hugging Face cache symlinks ("External data path
  validation failed"): download into a real folder (`snapshot_download(local_dir=…)`). Without
  `onnxruntime.preload_dlls()` it silently falls back to the CPU (Parakeet 3.2 s instead of 0.14 s).
- **Background processes over SSH** must redirect stdin (`< /dev/null`), or the SSH call hangs after success.
- **Streaming deadline bug** (fixed): the math expert only checked the clock when a token arrived, so a stalled
  stream overran its 55 s budget by 20 s. A timer now closes the connection at the deadline.
- **Ollama**: every call must use the same `num_ctx` (8192) or the model reloads (~4 s).

## 7. Open questions for the team

- Is the 1.1-point accuracy cost of the 2-model voice ensemble acceptable, or should voice mode try 3 models
  with Whisper parked in RAM and ministral (not gemma) evicted? The OOM race would need a fix first.
- How does the server's TTS read LaTeX and symbols? A handful of live voice recordings from
  `university_knowledge` (kept in `data/audio/<id>/`) could answer it.
- The live samples (30 + 30) are small; a larger Rehearsal run per mode would tighten the numbers before the
  Competition round.
