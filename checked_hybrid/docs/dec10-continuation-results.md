# Dec10 reliability continuation

This extends the earlier [Dec10 results](results-20261210.md). The original
review ZIP, completed experiments, and 78-file text freeze remain preserved.
The [predeclared protocol](dec10-continuation-protocol.md) separates synthetic
screens, archival replay, and fresh live tests.

## Source admission

- Literal-guard archival replay: development23/24, validation22/24, matching
  the frozen baseline. All48 completed without errors; no measured accuracy gain.
- A new48-judgment fictional screen found the bottleneck: source verifier accepted
  23/24 valid answers, literal+verifier accepted13/24. Both rejected all24
  misleading sources. Exact phrase matching rejects legitimate paraphrases.
- Semantic admission removes that literal veto but still requires whole-answer
  source support, exact option identity, a cited paragraph and the shared deadline.
  On24 different authored judgments, semantic accepted12/12 valid and0/12
  misleading; literal accepted2/12 valid and0/12 misleading. Max0.82s.
- Semantic archival replay remained23/24 development,22/24 validation. Better
  admission of paraphrases does not fix missing evidence. The earlier Byzantine
  keyed correction remains unsupported by its actual citation and is rejected.
- `recovery_runtime_local.build_local_guarded_recovery` provides the optional
  experimental composition with **no public discovery or escalation path**.
  The frozen default is unchanged. Authored acceptance rates are not quiz accuracy.

Reports: `dec10-admission-archival-replay.json`,
`dec10-admission-semantic-controls.json`, `dec10-semantic-admission-validation.json`,
`dec10-semantic-admission-archival-replay.json`, all under `local_test_results/`.

## Speech recognition

Same60 authored recordings:24 names and6 semantic controls, each spoken by
Samantha and Daniel. Models receive WAVs only, without name hints or options.
These are exact reference-spelling counts, not independently reviewed live WER.

| Decoder | Exact name spellings /48 | Normalized errors /206 words | Max5-clip decode |
|---|---:|---:|---:|
| CPU beam1 |25|50|3.93s|
| CPU beam5 |25|48|4.60s|
| MLX turbo |31|43|2.27s|

All preserved the checked negations. Beam5 failed the predeclared name-improvement
gate. MLX passed that screen, but failed the clean/noise regression screen:
clean3vs2 errors, laughter51vs7 errors out of146 meaningful words versus the CPU
quality pipeline. Both noise arms use identical known-leading-laughter metric
normalization. **Keep CPU primary/rescue; MLX is not a blanket replacement.**

Reports: `dec10-name-asr-screen.json`, `dec10-name-asr-mlx-screen.json`,
`dec10-mlx-noise-screen.json`. Raw texts and timings are preserved.

## Voice reliability revision

New versioned components preserve the earlier v3 profile:

- `numeric_statements_v2`: strict optional conjunctions/hyphens in cardinal
  phrases. Malformed forms such as “one and hundred” delegate unchanged rather
  than becoming a verified equation. Over20,000 generated number round-trips pass.
- `speech_quality_v2`: a single “Ho”/“Ha” is ambiguous, not proof of laughter.
  Actual repeated laughter remains flagged. Malformed secondary results cannot
  partially replace transcripts or trigger repeated retries.
- `partial_speech`: genuine empty ASR reaches bounded audio re-decoding.
  Remaining unreadable clips receive unique **missing-content markers**, with
  original raw/secondary texts retained. A selected missing option or question
  is withheld; an unselected missing distractor need not block a usable answer.
- `voice_profile_v4` composes these changes around the unchanged frozen text
  solver. It passed16/16 exposed clean/noisy end-to-end controls, no errors or
  abstentions, max17.34s. Unit cases cover empty questions, duplicate unreadable
  options, selected/unselected unknowns and strict identity/budget checks.

The predeclared16-question fresh voice practice validation completed14/16 correct,
2wrong,0abstentions,0operational failures, max11.38s. Science categories each4/4;
philosophy and entertainment each3/4. All80 WAVs and decision/feedback accounting
passed audit. This equals the earlier profile's14/16 on different questions;
it does not prove a comparative accuracy gain. Points+32.
The latest recommended tested runner remains v3 until review, not an automatic
default promotion from synthetic controls.

## Fresh text check and cached collection

The fixed16-question text practice comparison completed15correct,1abstention,
0wrong,0operational errors. Control7/8 plus one abstention; local semantic8/8.
Only one proposal reached admission and was rejected; no source-driven answer
change was admitted. Different small question sets do not establish superiority.
Public search remained disabled. Points+43.

The continuation added32 observed questions and80 live WAVs. Team score4073→4148
(+75). Export: `team_data/dec10-continuation-questions.jsonl`:16text,16voice,
29positive correct IDs,3unknown keys. The earlier129-question export and ZIP are
unchanged. Across the full Dec10 work,161served observations and325 live WAVs are
preserved, but multiple profiles must not be pooled as a single accuracy estimate.

`knowledge/dec10-cached-source-snapshot.json` freezes51 previously fetched Wikipedia
articles into2810 attributed passages. Availability cutoff precedes this
continuation's live questions; no new queries were sent. Original selection came
from exposed development/archival validation/practice questions, so this is not
an independent corpus. Optional `cached_source_overlay.build_cached_local_recovery`
uses it for local subject recovery while preserving the dense baseline index.
On the32 new observations, literal subject coverage rose7→9 of10 anchored cases.
Post-hoc answering replay preserved all29 known-correct answers, changed none of
the32 decisions, and left3unknown keys ungraded. One source was verified; there
is **no demonstrated accuracy gain from this collection expansion**.

The two voice failures were traced without inventing keys: one involves Marx's
stages plus corrupted alternative names; the other a De Niro/Brando role question
where independent checking overturned the initial answer. Base local evidence
did not resolve either; cached expansion did not change them. Both need independent
audio/source adjudication. Seven new blind clips are ready in
`local_test/evaluation/dec10-continuation-audio-review.json`.

Reports: `dec10-voice-reliability-live.json`, `dec10-local-admission-live.json`,
their `.audit.json` files, `dec10-cached-sources-replay.json`, and
`dec10-voice-error-local-recovery.json`, under `local_test_results/`.

## Remaining source-consistency risk

The cited-only verifier accepted12/12 supporting fictional paragraphs even when
a different retrieved paragraph contradicted them. Given the whole context, it
rejected all12 contradictions and preserved all12 answers with unrelated extra
context. This diagnostic reuses exposed fictional facts, not a new accuracy set.
The optional `evidence_context_admission.ContextGuardedAdmission` now requires both
cited-paragraph support and whole-context support when additional passages exist.
It reserves2s for that check and preserves the baseline if verification fails.
It is not enabled in either completed live batch or in the frozen default.
The actual two-stage guard also passed all24 composed controls with fresh local
verification:0/12 conflicts admitted,12/12 supported answers retained,0errors,
max1.09s. This remains an exposed diagnostic screen, not fresh live validation.

Next ASR candidate: compare with Mike's preserved `origin/mike` Parakeet-v2 worker
on the same controls before duplicating that implementation. A different
[NVIDIA Parakeet-v3 model](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3)
extends v2 to25 languages; an
[MLX conversion](https://huggingface.co/mlx-community/parakeet-tdt-0.6b-v3)
is available for Apple Silicon. Neither was benchmarked here; no new Parakeet
weights, environment, rental or default change was introduced in this continuation.
