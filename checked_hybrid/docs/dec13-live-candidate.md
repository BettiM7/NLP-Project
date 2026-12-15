# Live Rehearsal evaluation · 13 December 2026

The final candidate used Qwen3.5 9B, the frozen local index and CPU Whisper
small.en with bounded re-decoding. The target was ten questions per mode
per available category, with a fixed configuration. Ancient history and
university knowledge both had zero remaining Rehearsal questions.

| Category | Text correct / served | Voice correct / served | Text points | Voice points |
|---|---:|---:|---:|---:|
| High-school science | 10/10 | 7/10 | 16 | 9 |
| Science and nature | 7/10 | 7/9 | 16 | 21 |
| Philosophy and psychology | 10/10 | 8/9 | 24 | 15 |
| Entertainment | 9/10 | 7/9 | 30 | 23 |
| **Total** | **36/40** | **29/37** | **86** | **68** |

Text submitted 40 answers. Voice submitted 34 answers, with five wrong,
two abstentions, and one served question interrupted by a shared-account
conflict. Voice submission accuracy was 85.3%, and correct yield over
all 37 served voice questions was 78.4%. The median and maximum server
response times were 1.99 s and 6.83 s for text, and 6.48 s and 11.53 s for
voice. There were zero recorded late answers. All 185 audio files matched
their recorded checksums and option identities.

The team scoreboard rose from 4148 to 4315. Recorded feedback accounts
for **154 points**. The remaining 13 points were unattributed. On the
37th voice question, the API returned 409 already_answered, and status
showed a different question pending. These are consistent with another
session using the shared account. The batch stopped with three planned
questions unserved. The Competition runner now checkpoints this conflict
and records a read-only status snapshot. It needs one team operator
across all machines.

## Error diagnosis

The draft and independent check selected the same option on all four
wrong text questions. None triggered retrieval. Three misses fell in science
and nature. Examples included a two-part claim about the texture and
cooking time of oats, a narrow question about the Laguerre group, and a
negated carnauba-wax question. A fourth asked for a particular reason
Nolan waited to make a film. They illustrate the limits of same-model
agreement on fine distinctions and source-specific claims.

The paired guarded-retrieval replay used the same 40 questions and the
original submitted choices. Local subject anchors, cached evidence, and
semantic and context checks preserved all 36 choices the server had
confirmed and changed none of the four misses. This result supports
holding the retrieval policy for the candidate. A broader retriever would
need a fresh test of relation-level coverage and answer quality.

Two voice misses contained conspicuous ASR problems. One option in a soil
question rendered as “PEXURE”, and an option in a question about Bruce
Friedrich was transcribed as garbled speech. The latter passed the existing
repetition and laughter checks. Other misses, including a Mendeleev
question with clear transcriptions, require reasoning or source
adjudication. One entertainment item contained an apparently inconsistent
film premise and the solver abstained. The server did not disclose the
correct options on errors, so these are failure hypotheses.

On the 36 voice cases with recorded outcomes, an offline MLX turbo replay
changed 28 of 180 transcripts after normalization. It retained 28 of the
29 known-correct choices. The remaining known-correct case was unusable
under the alternate decoder because an option degenerated into repeated
laughter. Two changed decisions on previously wrong or abstained cases
have unknown grades. The evidence supports retaining CPU Whisper with
its existing rescue policy for this candidate.

## Competition deliverable

The assignment asks for a notebook with actual system outputs for the
Competition round and every category. Include submitted option IDs, the
server's feedback and points, and a table of the six category totals.
The project must explicitly address both text and voice. The handout
does not prescribe a quota for each mode in each category. The candidate
runner offers a conservative plan that covers both modes in all six.

The rehearsal audit, saved questions and full traces are under
`local_test_results/dec13-candidate-live*`. The branch package contains
the notebook, entry points, the local retrieval assets and compact
results. It excludes live question text and credentials.
