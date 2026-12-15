"""Evaluate the Competition candidate on a balanced live Rehearsal batch."""
import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path

from dotenv import load_dotenv

from mtq.challenge import ChallengeClient
from mtq.checked_hybrid import CheckedHybridSolver
from mtq.reliable_hybrid import ReliableHybridSolver
from mtq.robust_speech import RobustWhisperTranscriber
from mtq.speech import WhisperTranscriber
from mtq.text_baseline_batch import CATEGORIES, TextBaselineBatch
from mtq.voice_practice import VoicePracticeBatch
from mtq.voice_profile_v4 import build_voice_profile
from scripts.checked_hybrid_experiment import ROOT, save, setup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--per-mode-category', type=int, default=10, choices=range(1, 11))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    result_root = ROOT / 'local_test_results'
    result_root.mkdir(exist_ok=True)

    with ExitStack() as stack:
        lock = stack.enter_context((result_root / 'quiz.lock').open('a'))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        guard = stack.enter_context(output.with_suffix('.guard').open('x'))
        if output.exists():
            raise FileExistsError(output)
        guard.write('Rehearsal only\n')
        load_dotenv(ROOT / '.env')
        client = ChallengeClient()
        stack.callback(client.close)
        client.login(os.getenv('MTQ_USERNAME'), os.getenv('MTQ_PASSWORD'))
        initial = client.status()
        round_id = TextBaselineBatch.check_status(initial)
        remaining = {item['id']: item['remaining'] for item in client.categories()}
        available = [category for category in CATEGORIES if remaining.get(category, 0) > 0]
        count = min([args.per_mode_category, *[remaining[c] // 2 for c in available]])
        report = {'status': 'running', 'profile': 'final-candidate', 'round_id': round_id,
                  'initial_status': initial, 'remaining_before': remaining,
                  'categories': available, 'per_mode_category': count}
        save(output, report)
        if not available or count < 1:
            raise RuntimeError('Insufficient Rehearsal pool for a balanced two-mode batch')
        print(json.dumps({'available': available, 'remaining': remaining,
                          'planned': 2 * len(available) * count}), flush=True)
        model, retriever = setup()
        solver = ReliableHybridSolver(CheckedHybridSolver(model, retriever))
        weights = ROOT / 'local_models/whisper-small-en'
        primary = stack.enter_context(WhisperTranscriber(weights))
        secondary = stack.enter_context(RobustWhisperTranscriber(weights))
        voice = build_voice_profile(primary, secondary, solver, output.with_suffix('.audio'))

        def checkpoint(mode, data):
            report[mode] = data
            save(output, report)

        for mode, batch_type, candidate, kwargs in [
            ('text', TextBaselineBatch, solver, {}),
            ('voice', VoicePracticeBatch, voice, {'categories': available}),
        ]:
            # Check the original round and pool immediately before each phase.
            TextBaselineBatch.check_status(client.status(), round_id)
            batch = batch_type(client, candidate, trace_path=output.with_suffix(f'.{mode}.events.jsonl'),
                               team_delta_path=output.with_suffix(f'.{mode}.team.jsonl'))
            observed = batch.run(count, checkpoint=lambda data: checkpoint(mode, data), **kwargs)
            if observed['stop_reason'] != 'schedule_complete':
                report['status'] = 'stopped'
                save(output, report)
                raise RuntimeError(f"{mode} phase stopped: {observed['stop_reason']}")
        report['final_status'] = client.status()
        TextBaselineBatch.check_status(report['final_status'], round_id)
        report['status'] = 'complete'
        save(output, report)


if __name__ == '__main__':
    main()
