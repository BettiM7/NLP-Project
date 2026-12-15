# Failure analysis: prototype 0–1 (2026-11-22)

*Prepared by the coding agent from the run logs, for the team to review. Category assignments for
individual questions are judgement calls. Items marked "suspected" need a human check.*

## Scope and method

- **Runs:** all 7 runs in `data/runs/`.
  - Live: `836ca1` (letter baseline, 30 questions) and `e65faf` (router + math expert, 90 questions).
  - Offline: 5 runs on the 128 harvested questions and the 27 `university_knowledge` questions:
    baseline, math expert (program-of-thought) and math expert with thinking.
- **What counts as a failure:**
  - a wrong answer, judged by the server verdict (live), or by the current label store offline:
    125 known answers, plus eliminated options;
  - an abstention, fallback, error or tool error;
  - a deadline margin under 10 s.
- **Data:** 89 failure rows in `artifacts/failures/failures.jsonl`, produced by
  `scripts/agent/analyze_failures.py`, which can be re-run at any time.
- **Caveat:** offline accuracy is still based on few known answers. The live numbers are the most reliable.

## Summary

| # | Category | Live wrong (of 20) | Where | Status / main fix |
|---|---|---|---|---|
| A | Maths answered without computation | 5 | baseline on `university_knowledge` | **Fixed** by router + math expert (0/5 → 12/15 live) |
| B | Conceptual/proof maths, tool not used | 3 | math expert | Decompose statements, search for counterexamples numerically |
| C | Factual recall on Wikipedia-generated questions | 9 | baseline, 4 categories | **RAG** (largest remaining source) |
| D | Grade-school reasoning answered in one token | 1 | baseline, `high_school_science` | Short CoT / self-check for reasoning-type questions |
| E | Suspected flawed question or answer key | 2 (+1 overlapping B) | all | Detect and down-weight; accept as noise |
| F | Tool-code errors | 0 live; 21/41 tool runs in the first offline run | math expert | Fences/scipy **fixed**; add preamble and examples |
| G | Time/token budget | 0 wrong; 1 tight margin (7.1 s) | math expert (thinking) | Cap tokens by remaining time |
| H | Overconfidence (calibration) | affects all: 18/20 wrong answers had conf ≥ 0.9 | all | Calibrate or use agreement before using thresholds |

Of the 20 live wrong answers, 5 came from category A, which is already fixed. Of the remaining 15,
**9 (60%) are factual-recall misses that retrieval should address**.

## Categories in detail

### A. Maths answered without computation (fixed)
- **What happened:** the one-token baseline answered calculation questions instantly and confidently,
  without computing anything. Examples:
  - smallest *n* with a terminating 1/n that contains the digit 9;
  - a polynomial product in Z₈[x];
  - which sets have the smallest and largest standard deviation;
  - a normal-distribution dispenser setting.
- **Fix in place:** the router sends `university_knowledge`, LaTeX and numeric questions to the math
  expert. Live: `university_knowledge` went from 0/5 to 12/15, scoring +47 (the best points per question
  of any category). The math expert also solved the "smallest n" question offline in thinking mode.

### B. Math expert skips the tool on conceptual and proof questions
- **What happened:** for "Statement 1 | Statement 2" and "Which of I/II/III are true" questions, the
  model reasoned in prose, never called Python, and was confidently wrong:
  - **trace(A²) ≥ 0 for real matrices:** false (a rotation matrix is a counterexample), but the model claimed it true.
  - **"C is true iff exactly one of A, B is true; C false ⇒ ?"** The model noted that *no option seemed
    necessary*, then picked "Both A and B are true" anyway. The analysis was wrong: C false means
    A ⇔ B, so "if A is false then B is false" holds.
  - **Ring homomorphism statements:** the model answered "True, False". Its reasoning looks right to us
    (**suspected answer-key issue**, see E).
- **Suggested fixes:**
  1. **Decompose multi-statement questions:** evaluate each statement as its own true/false sub-question,
     then pick the matching option. Mapping the parts to an option is deterministic code, not the model.
  2. **Search for counterexamples:** the prompt should say "for universal claims about numbers or
     matrices, try random or small cases in Python (numpy) before accepting the claim". For example,
     random 2×2 matrices disprove the trace claim in milliseconds.
  3. **Forbid forced picks:** when the model writes that no option fits, re-check instead of picking.
     The new `stated_vs_picked` field helps spot these cases.

### C. Factual recall on Wikipedia-generated questions (largest open category)
- **What happened:** 9 live misses, all from the baseline, mostly at confidence ≥ 0.9:
  - Mycenaean collapse, the Byzantine term, Roman slave punishment, Chinese bronze cannon casting;
  - James Cameron on set, Buster Keaton's acting style;
  - why the f-block is split, misophonia vs hyperacusis, the main component of "mother of vinegar".

  The offline elimination data shows the same pattern: Shawshank, Lawrence of Arabia, Koine Greek,
  the Theodosian dynasty, Brad Pitt.
- **Two sub-patterns:**
  - *Precise recall:* near-synonym terms (misophonia vs hyperacusis) or one specific fact (mother of
    vinegar is cellulose + bacteria, not acetic acid).
  - *Article framing:* the right answer is the option phrased the way **the source article** phrases it,
    while the model picks the most generic or "textbook" option.
- **Suggested fix: retrieval.** Each question was generated from a specific Wikipedia article, so:
  - extract the entities from the question and options;
  - search the Wikipedia API (raw text, allowed by the rules) or a local index;
  - put the best 2–3 passages in the prompt.

  Expected gain: most of the 9 live misses. Check after implementing, using the new retrieval logs:
  for each miss, was the right article retrieved, and did the passage contain the answer?
- **Logging added for this:** `Trace.add_retrieval(...)` stores the query, the ranked documents (title,
  URL, score, the exact passage text the model saw), duration and which documents went into the prompt.
  The LangChain retriever callback writes into the same field. Without it, we couldn't tell a retrieval
  miss from a reading error.

### D. Grade-school reasoning answered in one token
- **Example:** estuary = river (yellow) + ocean (blue) → the model said "orange" instead of green.
  This needs a one-step inference, not knowledge.
- **Suggested fix:** a short chain-of-thought or a self-consistency check for `high_school_science`.
  Low priority: these questions are mostly worth +1, and the baseline already gets 14/15 here.

### E. Suspected flawed questions or answer keys (need human check)
- **Fresnel, p-polarised at normal incidence:** the standard result is t = 2n₁/(n₁+n₂), and *none of
  the options* matches it.
- **Ring homomorphism ("Q is an ideal in R"):** the model's "True, False" looks correct to us; the server said wrong.
- **Soap and radish-seed experiment:** the chosen option ("number of seeds germinated and average shoot
  length") looks like the intended answer; the server said wrong.
- **Other data issues seen:**
  - options that differ only by look-alike Unicode (`Akhaϝoί` vs `Akhaϝοί`);
  - "according to the passage/article" with no passage given;
  - stray characters in question text (the dispenser question ends in " A").
- **Suggested handling:** don't tune prompts on these. Possibly lower confidence when options are
  near-duplicates. With a −1/+3 average payoff, answering is still worth it, so no abstention for these alone.

### F. Tool-code errors (math expert, offline)
- **Fixed:** Markdown code fences (21 of 41 tool runs failed in the first run) and `scipy` not being allowed.
- **Remaining, about 10 errors across later runs:**
  - unterminated strings (newline escapes inside `print` strings);
  - `NameError: x` (symbol not defined);
  - sympy API misuse (`Pow(..., mod=)`, `ZZ`, polynomial ring domains);
  - arithmetic on strings;
  - `statistics.stdev` with a single value.
- **Suggested fixes:**
  - a preamble executed before each snippet: `from sympy import *; x, y, z, n, k = symbols('x y z n k')`
    plus `math`, `numpy as np`, `fractions.Fraction`;
  - 2–3 short tool-use examples in the system prompt (modular powers with the built-in `pow(a, b, m)`,
    polynomial maths mod m with `Poly(..., modulus=m)`, normal quantiles with `scipy.stats.norm.ppf`);
  - error messages are already returned to the model, so keep `max_steps` at 4 or more.

### G. Time and token budget
- **Offline (thinking mode):** 6 of 9 failures were `token_limit` (2,048 tokens ≈ 22 s at 80 tokens/s)
  and 1 was `deadline_cut`. p50 was 16 s and the maximum 27 s.
- **Live (program-of-thought):** one question hit `token_limit` at 22.9 s, leaving a 7.1 s margin.
- **Suggested fixes:**
  - set `num_predict` from the remaining time, roughly (remaining s − 3) × 70 tokens;
  - keep program-of-thought as the default, and use thinking only for proof-type questions when
    more than about 20 s remain;
  - streaming already keeps partial reasoning, so a cut never loses everything.

### H. Overconfidence (affects every category)
- **What happened:** 18 of 20 live wrong answers had confidence ≥ 0.9. Calibration error was 0.12 in
  session 2 and 0.26 in session 1. A confidence threshold therefore can't separate right from wrong yet.
- **Suggested fixes, in order of effort:**
  1. use the logprob **margin** (top-1 minus top-2) instead of the top probability, which is less saturated;
  2. **temperature-scale** the letter logits, fitted on the 125 known answers;
  3. **agreement signals:** baseline vs math expert, or a second model, or a few samples. Disagreement
     is a strong flag.

  Abstaining only pays when p(correct) is under about 0.27, so this matters most for the hard
  Wikipedia categories.

## Logging changes made as part of this analysis
- `Trace.add_retrieval(query, docs, source, dur_s, **meta)` writes `retrievals[]` with ranked documents
  and passages, plus a `retrieve:<source>` span. The LangChain retriever callback uses it.
- The math expert now records `stated_letter` (what the model wrote after "Answer:"), `picked_letter`
  (what the scoring call chose), `stated_vs_picked` and `tool_errors` in `solver_info`.
- `scripts/agent/analyze_failures.py` rebuilds the failure table from all logs.

## Suggested order of work
1. **RAG for the four Wikipedia categories** (C), with the new retrieval logging. This is the largest gain.
2. **Math expert prompt and tool upgrades** (B, F): statement decomposition, counterexample search,
   Python preamble and examples. Cheap.
3. **Calibration** (H), using the growing label store, before any answer-or-skip threshold is used live.
4. **Token budget from remaining time** (G).
5. A short CoT for grade-school reasoning (D), only if time allows.
