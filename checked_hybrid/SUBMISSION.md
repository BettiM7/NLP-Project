# Attention Finds Money · Fatih's quiz candidate

Open [the candidate notebook](notebooks/group_assignment_2026.ipynb)
and follow [the reproducible setup](docs/submission-dec13.md). This branch
contains the solver, notebook, frozen public retrieval corpus and index,
and one synthetic voice demonstration. Install the local model weights
as described in the setup guide. Wikipedia passages retain source URLs
and license notes in the index.

The latest balanced live Rehearsal covered 10 text and 10 voice questions
in each of six categories. Text scored 49/60 and voice 41/60, for 245 points
with no late answers or operational errors.
[Aggregate audit](docs/dec13-full-rehearsal-audit.json)

The notebook is a candidate for team review. The selected team runner still
needs its Competition outputs. Practice reports, model weights, team
credentials, and live recordings are kept outside this branch. The
published audio files are five authored synthetic clips for the demo.

Local runner checks:

```sh
python -m unittest discover -s tests -p 'test_competition_batch.py'
python -m unittest discover -s tests -p 'test_reliable_hybrid.py'
python -m scripts.run_final_quiz --help
```
