# Team comparison · 13 December 2026

The branch review uses GitHub commit `10d67da` for Andrii and `e11c135` for
Mike. The three systems share the course API but make different tradeoffs.
Scores below come from Rehearsal and use different question sets, dates,
or hardware. The official Competition outputs are a separate deliverable.

## Andrii · GPU ensemble with category routing

The router sends university mathematics to a Qwen program-of-thought
expert with bounded Python execution. High-school science goes straight
to the ensemble. Four Wikipedia-oriented topics use the ensemble first
and search Wikipedia raw articles when its members disagree. The ensemble
scores one A–D token in each model and averages the probabilities. Text
uses Qwen3.5 9B, Ministral 3 14B and Gemma 4 12B. Voice keeps Qwen and
Gemma and runs Whisper large-v3-turbo on the GPU, with parallel audio
downloads and a narrow True/False transcription fix.

I recomputed the results from the two pushed JSONL logs. Text was 53/60
(88.3%), +146 points, median 0.95 s and maximum 14.30 s server time. Voice
was 47/60 (78.3%), +128 points, median 2.39 s and maximum 43.92 s. Neither
run recorded late answers or operational failures. The three-category
slice shared with our nonempty pools scored 26/30 in both modes. The
strongest category contrast was university knowledge at 10/10 text and
5/10 voice. Spoken formulas remain a weakness. The reports say some
zero-remaining categories served repeats. Unique IDs inside a run do not
rule out previous exposures.

The main operational dependency is the 24 GB GPU configuration. The
earlier three-model run suffered offloading and timeouts. In the tested
RTX 3090 setup, flash attention and an 8-bit KV cache brought reported
usage to about 23.8 GB. Text and voice use separate model residency
configurations. Confirm both on the actual team machine before serving
Competition questions.

Sources: [Andrii README](https://github.com/BettiM7/NLP-Project/blob/10d67da/README.md),
[13 December report](https://github.com/BettiM7/NLP-Project/blob/10d67da/docs/reports/session_2026-12-13_65641244.md).

## Mike · Elephant scoring and selective fallback

Elephant-1 scores all options in one call via vLLM. Large margins take the
direct path. Small margins trigger selected checks in parallel: rotate
option order, gather short Ministral votes, and for university questions
run bounded programs whose result must match one option. The pooled answer
changes only when the alternative wins by a margin. Some categories omit
rotations or votes based on the observed validation tradeoff. Voice uses
Parakeet v2 with filler cleanup and short, word-level transcript repair.

His pushed README reports Rehearsal text 49/60 (81.7%), +136 points, and
voice 43/60 (71.7%), +98 points, on 30 November. The notebook separately
contains a saved 22/30 voice result, +46 points, with no late or uncertain
submissions. Its trace names the same date; the relationship to the
60-question result is unverified, so the figures are kept separate.

The 831-question validation replay reports 615/707 (87.0%) for the
ensemble versus 608/712 (85.4%) for Elephant against trusted labels. Against
the available server evidence it reports 600/685 versus 595/693. On cases
where both choices could be graded, 17 answers improved and 12 regressed.
The denominators differ because the server does not disclose missed keys.
The report also says this replay used earlier category settings. These
are useful ablations and the notebook is a strong submission starting
point, although it still has Rehearsal settings and needs the team's
selected runtime and Competition outputs.

Sources: [Mike README](https://github.com/BettiM7/NLP-Project/blob/e11c135/README.md),
[Mike notebook](https://github.com/BettiM7/NLP-Project/blob/e11c135/main.ipynb).

## Fatih · Single-model portable candidate

Our candidate runs Qwen3.5 9B with a verified math path, a draft and an
independent whole-option check, and a conditional search of a pinned
local index. Voice uses CPU Whisper small.en and one bounded rescue
decode. It preserves original option IDs and records unclear audio.
This runs locally and requires less deployment coordination. Its weaker
areas are narrow source facts that both Qwen calls get wrong, and voice
recognition when a short distorted option still looks like ordinary
text. The team has our [previous 77-question analysis](dec13-live-candidate.md),
including a shared-account conflict and paired ASR/retrieval diagnostics.

## Recommendation

If the team has a working 24 GB GPU and can reproduce both configurations,
Andrii has the strongest recent evidence at six-category live scale.
Mike's notebook and baseline ablation give the clearest starting material
for the written investigation. Our reproducible local runner is a
practical backup and contributes the local RAG comparison, voice-failure
analysis and operational checks. Choose the runner based on deployment
readiness and six-category performance, then explain complementary
experiments in one notebook. Plan the official run around one operator
and decide the model and per-mode counts before the first question.

## Our final 60-question live run

The server served ten per category across all six, split into five text
and five voice. The three zero-remaining pools also served all 30
requested questions. Exposure history for those pools is uncertain.
None of the 15 text prompts matched the earlier runs checked by exact
normalized text, and those earlier logs cover only part of team history.

| Category | Text | Voice | Points |
|---|---:|---:|---:|
| High-school science | 5/5 | 5/5 | 18 |
| Science and nature | 4/5 | 4/5 | 28 |
| Philosophy and psychology | 4/5 | 5/5 | 26 |
| Entertainment (zero pool) | 2/5 | 5/5 | 20 |
| University knowledge (zero pool) | 2/5 | 2/5 | 12 |
| Ancient history (zero pool) | 4/5 | 4/5 | 28 |
| **Total** | **21/30** | **25/30** | **132** |

The nonempty-pool phase scored 27/30, and the zero-pool phase scored 19/30.
Combined correct yield was 46/60 (76.7%). The system submitted 58 answers,
with 12 wrong and two voice abstentions. There were no recorded late
answers or operational failures. Server time was 2.10 s median and 5.58 s
maximum for text, 6.60 s median and 10.02 s maximum for submitted voice
answers. The score rose 5139 → 5271, exactly matching the +132 recorded
points. All 150 WAVs passed checksum verification and no question was
pending at the final status check.

University knowledge was the lowest category at 4/10. Both abstentions
were university voice questions. Our text math path and fallback still
missed three of five in that category. Andrii's 10/10 university text
and 5/10 university voice on different questions support prioritizing his
math path for a fairer paired comparison. Our stronger
voice aggregate is also based on different questions within each
category; the mode comparison does not isolate the effect of ASR.

Audit: `local_test_results/dec13-final-ten-combined-audit.json`.
