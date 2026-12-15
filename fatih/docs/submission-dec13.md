# Competition candidate and submission checklist

As of 13 December 2026, the course server reported Rehearsal open at 14:17
Zurich time. Team score was 4148 with no pending question. The official
Competition run is still required.

## Reproduce the candidate

Extract the branch package into a fresh directory. Launch Jupyter from its
root and open `notebooks/group_assignment_2026.ipynb`. Use Python 3.10 or
later on macOS or Linux.

```sh
python -m pip install -e '.[audio,math]'
ollama pull qwen3.5:9b
ollama pull nomic-embed-text
hf download Systran/faster-whisper-small.en \
  --revision d1d751a5f8271d482d14ca55d9e2deeebbae577f \
  --local-dir local_models/whisper-small-en
```

The installer expects the `hf` CLI. The package contains the frozen four-file
corpus/index under `local_corpus/coverage-v1` and the five synthetic demo WAVs.
It also contains the scores in `docs/dec13-offline-results.json`. The setup
checks the document and index checksums along with the Ollama model digests.
The answering model digest is
`d63f830f28d515fefea546f213fca7a75e9dd5176ef51a6deabc952d1c99a911`.
The embedding model digest is
`0a109f422b47e3a30ba2b10eca18548e944e8a23073ee3f3e947efcf3c45e59f`.
If an Ollama tag resolves to a different digest, restore the matching model
from the team's working installation before reproducing these results.

After the team chooses its runner and confirms the round ID, designate one
operator. Set `MTQ_USERNAME` and `MTQ_PASSWORD` through the environment or a
local `.env`. Replace the placeholders with the agreed round ID and counts.

```sh
python -m scripts.run_final_quiz --play-competition \
  --round-id ROUND_ID --text-per-category TEXT_COUNT \
  --voice-per-category VOICE_COUNT \
  --output local_test_results/competition-final.json
python -m scripts.build_submission_notebook \
  --competition-report local_test_results/competition-final.json
```

The run stores actual feedback and checkpoints partial state for each question.
A stopped run requires inspecting its saved report and server status before
deciding how to continue. Use a new output path for a new run. Notebook
generation accepts a completed report for the same Competition round with
submitted answers across all six categories and outputs from both modes. It embeds answer IDs,
grading, points, server timings, and per-category totals as notebook output.
Review the coding assistant disclosure with the whole team before uploading
the notebook through iCorsi on 16 December.

## Evidence and remaining work

- Local replay on 24 exposed text and 16 synthetic voice controls scored
  23/24 and 16/16, respectively. Both match the earlier configurations.
  Maximum times were 5.59 s and 17.66 s. The same whole-option text control
  remained wrong.
- When optional retrieval raises a timeout or runtime error, the candidate
  can retain an exact option that the draft and check both accepted, provided
  the shared deadline still permits it. Fault tests cover disagreement and
  deadline expiry. A simulated Competition run covered all six categories
  in both modes. The recorded live scores remain Rehearsal evidence.
- The branch tips checked on GitHub were Andrii `5002a4c` and Mike
  `bdf84c1`. Andrii reports 26/30 voice in Rehearsal using GPU Whisper and an
  ensemble. He also records memory problems with three models alongside ASR.
  Mike offers Parakeet and several solver strategies. These measurements
  use different questions or hardware. Choose the final system with the team.
- The main missing deliverable is the actual Competition output. The team
  still needs to settle the runner, the iCorsi cutoff time, and presentation
  roles. Deployment on Colab or an L4 was not tested here.
- The candidate was subsequently evaluated on 77 live Rehearsal questions.
  See [live results and error analysis](dec13-live-candidate.md). The most
  urgent operational dependency is a single team operator. The local lock
  cannot coordinate teammates running on other machines.
