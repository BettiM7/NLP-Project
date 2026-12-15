# Local evaluation and trace format

The local evaluation in `main.ipynb` calls `load_questions` and `run_local_test` from `src/mtq/local_test.py`. It replays the validation set `local_test/validation.jsonl` by default (see the README for how it is built). Edit `LOCAL_TEST_DATASETS` to select another saved set. It runs without contacting the quiz server.

## How a run works

1. The loader merges records with the same round and question ID and combines their answer evidence. A validation row lists its labels in `answers`: `server` outcomes count as both reference and server evidence, and `checked` labels count only as reference evidence. `proposed_answers` are ignored. A supplied answer without an `outcome` is treated as a correct reference; a recorded `wrong` outcome rules out only that particular option.
2. By default the runner uses all unique questions in file order. Set `LOCAL_TEST_LIMIT` to a positive integer to use only the first questions. Select `ARCHITECTURE_ID` in section 3. Each strategy's option ID is validated locally. The live confidence threshold is not used in this evaluation.
3. The model receives the notebook's `THINK` setting. The inference budget is `min(30 seconds, question time limit) - NETWORK_MARGIN_SECONDS`, which defaults to 29 seconds for a 30-second question. A response at or beyond that budget is recorded as a timeout.
4. The runner compares a valid option against the available evidence and records the result. A timeout or request error ends the run; an invalid response does not.
5. The returned report is also written incrementally to the timestamped JSON file under `local_test_results/`. This folder is ignored by Git. In Colab, runtime files are temporary, so download a trace if you want to keep it.

The report scores supplied references and recorded server evidence independently. The latter uses `live_answer` when present, or an `answer` carrying server timing. A recorded wrong server choice only rules out that choice. If a replay picks another option and the correct option is unknown, its server outcome is `unknown`. Local timings exclude quiz network and server latency.

## Report fields

| Field | Meaning |
| --- | --- |
| `model` | Selected model ID reported by the inference client. |
| `think` | Whether thinking was requested. Model support varies. |
| `architecture`, `architecture_config` | Selected strategy name and its configuration. |
| `architecture_sha256` | SHA-256 fingerprint of the listed architecture source files in `src/mtq/architecture_hash.py`, or `null` for an unknown strategy or unavailable files. It excludes model weights, runtime dependencies, inference clients, and passage index data. |
| `started_at`, `finished_at` | UTC timestamps for the run. `finished_at` is added when the run finishes normally. |
| `network_margin_seconds` | Time reserved from the question deadline for network and server delays. |
| `requested_questions` | Number of available questions selected for the run, capped by the limit. The run can stop early. |
| `questions` | Ordered list of per-question trace entries. |
| `summary` | Outcome counts, assessed accuracy, and total measured inference time. |

## Question fields

| Field | Meaning |
| --- | --- |
| `question_id`, `category` | Identifier and category from the dataset. |
| `option_id` | Integer option selected by the model; `null` if there was no usable selection. |
| `reference_option_id` | Option identified as correct by the available evidence, or `null` if there is no single such reference. |
| `outcome` | One of the values in the table below. |
| `correct` | Convenience value derived from `outcome`: `true` for `correct`, `false` for `wrong`, and `null` for every other outcome. |
| `error` | Explanation for a wrong, unknown, invalid, timed-out, or failed result; otherwise `null`. It describes the observed result, not the model's reasoning. |
| `elapsed_seconds` | Wall-clock time spent on the strategy, including Wikipedia retrieval when selected, rounded to milliseconds. |
| `time_limit_seconds` | Question time limit recorded in the dataset. |
| `inference_budget_seconds` | Time available for model inference after reserving the network margin. |
| `raw_response` | The model's response text when the strategy successfully parses it; otherwise `null`. |
| `retrieval_status`, `retrieval_documents` | Wikipedia retrieval result (`retrieved`, `empty`, or `failed`) and document count, or `null` for other strategies or before a prediction succeeds. |
| `query_status`, `search_query` | Whether the search query was generated or fell back to the original question, and the query sent to Wikipedia. |
| `retrieval_titles`, `retrieval_error`, `retrieval_seconds` | Retrieved article titles, a coarse failure category if any, and retrieval wall time. |
| `strategy_details` | Extra fields when available. Verification records the direct answer and check outcome. Evidence-gated retrieval records the entity and relation query, ranked passages before answer review, and the quote behind an override. Elephant records its per-option probabilities, top-two margin, and label mass when available. The cascade also records fallback status, the fallback answer, its raw response, and whether the answer changed. `elephant_outcome` and `fallback_outcome` compare each answer with the available reference evidence; the summary counts fallback statuses, changes, corrections, and regressions. |

| Outcome | Meaning | `correct` |
| --- | --- | --- |
| `correct` | The selected option is recorded as correct. | `true` |
| `wrong` | The selected option is recorded as wrong, or differs from a recorded correct option. | `false` |
| `unknown` | The evidence does not establish whether the selected option is correct. | `null` |
| `invalid_response` | The response is not valid JSON with a valid integer option ID. | `null` |
| `timeout` | Inference exceeded its budget. | `null` |
| `error` | The generation request failed for another reason. | `null` |

## Summary fields

`total` counts attempted questions. `correct`, `wrong`, `unknown`, `invalid_response`, `timeout`, and `error` count each outcome. `assessed` is `correct + wrong`, and `accuracy_on_assessed` is `correct / assessed`, or `null` when there are no assessed answers. `total_elapsed_seconds` is the sum of the recorded per-question elapsed times, not the full run duration. `points` sums quiz points: the recorded points for a correct answer, -1 for a wrong one, 0 otherwise. `correct_without_points` counts correct answers whose difficulty is unknown, which `points` leaves out. Each question row has the same `points` field, and `elephant_points` scores Elephant's first choice.

`elephant_baseline` scores Elephant's original choices and sums the time spent reaching them, before the fallback runs. Compare it with the final outcomes and elapsed time in the same report. `server_evidence` gives the same comparison against the recorded live evidence, including wrong-to-right and right-to-wrong changes where both choices can be assessed. Its denominator can change when a fallback selects an alternative the server has never graded.

For reasoning verification, `verification_attempts` records up to two
attempts. An Ollama response can include `done_reason` and `eval_count`.
Malformed JSON or invalid fields can trigger one retry within the remaining
question budget. A valid abstention keeps the original choice.

The SQLite index under `local_test_results/wikipedia_pilot/` can be used
for a retrieval smoke check by setting `PASSAGE_INDEX` to that file in
section 3. Its corpus includes articles selected to inspect known rehearsal
misses. Use a general Wikipedia export and separate saved questions to
measure retrieval accuracy on held-out questions.
