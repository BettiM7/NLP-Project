"""Build the team notebook and optionally embed an actual completed Competition run."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from mtq.text_baseline_batch import CATEGORIES

ROOT = Path(__file__).resolve().parents[1]


def competition_outputs(path):
    if path is None:
        return None
    data = path.read_bytes()
    report = json.loads(data)
    rows = report['results']
    schedule = report['schedule']
    round_id = report['round_id']
    if report['status'] != 'complete' or len(rows) != len(schedule):
        raise ValueError('Use a completed Competition report')
    for stage in ['initial_status', 'final_status']:
        round_info = report[stage]['round']
        if round_info.get('practice') is not False or round_info['id'] != round_id:
            raise ValueError('Both round snapshots must identify the same Competition round')
    if {row['category'] for row in rows if row['submitted']} != set(CATEGORIES):
        raise ValueError('Expect a submitted answer in each of the six categories')
    if {row['mode'] for row in rows} != {'text', 'voice'}:
        raise ValueError('Expect outputs for both text and voice')
    if len({str(row['question_id']) for row in rows}) != len(rows):
        raise ValueError('Duplicate question IDs')
    for row, slot in zip(rows, schedule):
        if any(row[key] != slot[key] for key in ('category', 'mode')) or 'error' in row:
            raise ValueError('Competition outputs do not match the run schedule')
        if row['submitted']:
            feedback = row['server_outcome']
            if (str(feedback['questionId']) != str(row['question_id'])
                    or feedback['outcome'] not in ('correct', 'wrong')
                    or row.get('server_correct') is not (feedback['outcome'] == 'correct')):
                raise ValueError('Missing or inconsistent server feedback')
        elif not row.get('abstained'):
            raise ValueError('Missing Competition outcome')
    included = ('question_id', 'category', 'mode', 'selected_option_id', 'answer_source',
                'solver_seconds', 'submitted', 'abstained', 'server_correct', 'server_outcome')
    return {'round_id': round_id, 'source_sha256': sha256(data).hexdigest(),
            'summary': report['summary'], 'by_category': report['by_category'],
            'initial_score': report['initial_status'].get('score'),
            'final_score': report['final_status'].get('score'),
            'outputs': [{key: row[key] for key in included if key in row} for row in rows]}


def build(path=None):
    cells = []

    def markdown(source):
        cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': source.splitlines(True)})

    def code(source, output=None):
        outputs = [] if output is None else [{'output_type': 'stream', 'name': 'stdout',
                                              'text': output.splitlines(True)}]
        cells.append({'cell_type': 'code', 'metadata': {}, 'source': source.splitlines(True),
                      'execution_count': None if output is None else 1, 'outputs': outputs})

    markdown("""# Attention Finds Money · The Million Token Question

- Mehmet Fatih Tekin (mehmet.fatih.tekin@usi.ch)
- Michelangelo Bettini (michelangelo.bettini@usi.ch)
- Andrii Zhuravlov (andrii.zhuravlov@usi.ch)

Coding assistant disclosure: Codex assisted Fatih with implementation, experiment execution, testing, and drafting this notebook. The team should confirm this statement and add any other assistant use before submission.

The system answers multiple-choice questions through the USI course API. The six categories cover school science, university knowledge, science and nature, ancient history, entertainment, and philosophy and psychology.""")
    markdown("""## Setup and execution

Use a Python 3.10+ Jupyter kernel in the project root on macOS or Linux. Unpack the branch review package and install the project with `python -m pip install -e '.[audio,math]'`. Start Ollama on the same machine and install `qwen3.5:9b` and `nomic-embed-text`. Place the faster-whisper small.en CTranslate2 directory at `local_models/whisper-small-en`. See `docs/submission-dec13.md` for model identities and asset setup. The packaged corpus contains 12,908 attributed passages and their vectors.

Use the environment variables `MTQ_USERNAME` and `MTQ_PASSWORD` for a live run. The team operator runs `python -m scripts.run_final_quiz --help` for the round ID, per-category counts and output options. The runner checks the round before serving questions, warms both models, spaces API requests, and checkpoints every result. The notebook can be opened safely for review.""")
    markdown("""## System design

Text enters a verified math router first. Otherwise Qwen3.5 9B drafts an answer and independently checks every option. If the calls disagree or request evidence, the retriever searches the local index using Nomic embeddings and lexical matching. The reader chooses exact option text, which is validated and mapped to the original integer ID. If optional evidence processing fails, the reliability wrapper preserves an already agreed valid answer when time remains.

Voice uses five WAV recordings per question. Whisper small.en transcribes each clip. A second decode handles repeated laughter and empty speech within a fixed budget. Unreadable recordings keep their option identities in the transcript and are withheld if selected. The voice adapter normalizes statement boundaries and can verify closed numeric truth statements before handing other questions to the text solver.

Text has a 30 s server limit and voice has 60 s. The implementation reserves time for submission. Both inference models and retrieval run locally.""")
    markdown("""## Build and run the system locally

Set `RUN_LOCAL_DEMO` to `True` after installing the models. The cell warms the stack, answers a text example and transcribes a packaged synthetic voice question. It can run without a quiz login.""")
    code("""from time import monotonic

RUN_LOCAL_DEMO = False
if RUN_LOCAL_DEMO:
    from mtq.challenge import ServedQuestion
    from mtq.checked_hybrid import CheckedHybridSolver
    from mtq.reliable_hybrid import ReliableHybridSolver
    from mtq.robust_speech import RobustWhisperTranscriber
    from mtq.speech import WhisperTranscriber
    from mtq.voice_profile_v4 import build_voice_profile
    from scripts.checked_hybrid_experiment import ROOT, setup

    model, retriever = setup()
    solver = ReliableHybridSolver(CheckedHybridSolver(model, retriever))
    options = ['25 millilitres', '250 millilitres', '2500 millilitres', '100 millilitres']
    print('Text option:', solver.solve({
        'text': 'How many millilitres are in one quarter of a litre?',
        'options': [{'id': i, 'text': text} for i, text in enumerate(options)]
    })['option_id'])

    route = '/api/challenge/questions/dev03'
    question = {'id': 'dev03', 'mode': 'voice', 'category': 'high_school_science',
                'audio': route + '/audio', 'options': [
                    {'id': i, 'audio': f'{route}/options/{i}/audio'} for i in range(4)]}
    clips = {question['audio']: 'question.wav', **{
        option['audio']: f"option_{option['id']}.wav" for option in question['options']
    }}

    class LocalAudio:
        def download_audio(self, path, *, deadline):
            return (ROOT / 'local_audio/dec10-controls/dev03' / clips[path]).read_bytes()

    weights = ROOT / 'local_models/whisper-small-en'
    with WhisperTranscriber(weights) as primary, RobustWhisperTranscriber(weights) as secondary:
        voice = build_voice_profile(primary, secondary, solver, ROOT / 'local_audio/notebook-demo')
        prediction = voice.solve_served(LocalAudio(), ServedQuestion(question, monotonic() + 60, {}))
        print('Voice option:', prediction['option_id'])
else:
    print('Local demonstration is disabled until the models are installed.')
""")
    markdown("""## Rehearsal and offline investigation

| Check | Result | Interpretation |
|---|---:|---|
| Frozen text, larger Rehearsal batch | 179/200 | Four available categories |
| Latest text comparison | 15/16 | Control 7/8, local evidence arm 8/8, one abstention total, zero evidence-driven answer changes |
| Latest voice profile, Rehearsal | 14/16 | Zero operational failures, slowest solver time 11.38 s |
| 13 December candidate, live text | 36/40 | Four available categories, +86 points, max server time 6.83 s |
| 13 December candidate, live voice | 29/37 served | 29/34 submitted, two abstentions, one shared-account conflict, +68 attributable points, max server time 11.53 s |
| 13 December balanced Rehearsal, text | 49/60 | Ten per category, +139 points, maximum server time 6.51 s |
| 13 December balanced Rehearsal, voice | 41/60 | Ten per category, +106 points, maximum server time 13.21 s |
| Same voice profile, synthetic clean/noisy controls | 16/16 | Authored recordings with known answers |
| Final reliability replay | Text 23/24, voice 16/16 | Previously used controls; equal to earlier scores |
| Exact name spellings, paired synthetic samples | CPU 25/48, MLX 31/48 | CPU rescue gave 7/146 meaningful-word errors with laughter versus 51/146 for MLX |

Source recovery expanded subject coverage from 7 to 9 out of 10 anchored questions. It preserved all 29 known-correct answers in a 32-question replay and changed zero decisions. A whole-context verification prototype rejected all 12 composed contradictions and retained 12 supported controls. The final candidate uses the frozen retrieval policy; the experimental guards remain available for comparison.

The small live comparisons use different questions across arms. Transcripts saved from the live quiz do not have independent reference transcripts. Rehearsal results reflect four available categories. In the 13 December batch, both model calls agreed on each of the four text misses and none triggered retrieval. A paired offline replay of guarded local retrieval preserved all 36 known-correct choices and changed none of the misses. An alternate MLX decoder replay retained 28 of 29 known-correct voice choices. One previously correct case became unusable and two changed decisions had unknown grades. The voice run stopped early after the server reported that a served question was already answered and showed a different question pending. Server points depend on difficulty, with +1, +3 or +5 for a correct answer and −1 for a wrong answer.""")
    markdown("## Competition outputs")
    outputs = competition_outputs(path)
    if outputs is None:
        markdown("**Submission pending.** The official Competition report has not been supplied. "
                 "After the team run, rebuild with `python -m scripts.build_submission_notebook "
                 "--competition-report PATH` to embed the saved server outputs.")
    else:
        payload = json.dumps(outputs, ensure_ascii=False, indent=2, sort_keys=True)
        code('print(' + repr(payload) + ')', payload + '\n')
    for index, cell in enumerate(cells):
        cell['id'] = f'submission-{index}'
    return {'cells': cells, 'metadata': {
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--competition-report', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'notebooks/group_assignment_2026.ipynb')
    args = parser.parse_args()
    notebook = build(args.competition_report)
    temporary = args.output.with_suffix('.tmp')
    temporary.write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(args.output)
