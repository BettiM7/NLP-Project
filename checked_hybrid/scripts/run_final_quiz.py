"""Explicit entry point for the team's chosen Competition operator."""
import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path

from dotenv import load_dotenv

from mtq.challenge import ChallengeClient
from mtq.checked_hybrid import CheckedHybridSolver
from mtq.competition import CompetitionBatch
from mtq.reliable_hybrid import ReliableHybridSolver
from mtq.robust_speech import RobustWhisperTranscriber
from mtq.speech import WhisperTranscriber
from mtq.voice_profile_v4 import build_voice_profile
from mtq.runtime import ROOT, save, setup


class RestartableVoice:
    def __init__(self, weights, solver, archive):
        self.weights, self.solver, self.archive = weights, solver, archive
        self.workers = None
        self.profile = None

    def warm(self):
        if self.profile is not None:
            return
        with ExitStack() as stack:
            primary = stack.enter_context(WhisperTranscriber(self.weights))
            secondary = stack.enter_context(RobustWhisperTranscriber(self.weights))
            self.profile = build_voice_profile(primary, secondary, self.solver, self.archive)
            self.workers = stack.pop_all()

    def close(self):
        if self.workers is not None:
            self.workers.close()
        self.workers = self.profile = None

    def solve_served(self, client, served):
        try:
            return self.profile.solve_served(client, served)
        except TimeoutError:
            self.close()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--round-id', required=True, type=int)
    parser.add_argument('--text-per-category', required=True, type=int)
    parser.add_argument('--voice-per-category', required=True, type=int)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--play-competition', action='store_true', required=True)
    parser.add_argument('--resume-from', type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    previous = json.loads(args.resume_from.read_text()) if args.resume_from else None
    output.parent.mkdir(parents=True, exist_ok=True)
    local = ROOT / 'local_test_results'
    local.mkdir(exist_ok=True)
    with ExitStack() as stack:
        lock = stack.enter_context((local / 'quiz.lock').open('a'))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        guard = stack.enter_context(output.with_suffix('.guard').open('x'))
        if output.exists():
            raise FileExistsError(output)
        guard.write(f'Competition round {args.round_id}\n')
        guard.flush()
        load_dotenv(ROOT / '.env')
        client = ChallengeClient()
        stack.callback(client.close)
        client.login(os.getenv('MTQ_USERNAME'), os.getenv('MTQ_PASSWORD'))
        CompetitionBatch.check_status(client.status(), args.round_id)
        model, retriever = setup()
        text = ReliableHybridSolver(CheckedHybridSolver(model, retriever))
        model_dir = ROOT / 'local_models/whisper-small-en'
        archive = (Path(previous['audio_archive_root']) if previous and previous.get('audio_archive_root')
                   else args.resume_from.resolve().with_suffix('.audio') if args.resume_from
                   else output.with_suffix('.audio'))
        voice = RestartableVoice(model_dir, text, archive)
        stack.callback(voice.close)
        voice.warm()
        batch = CompetitionBatch(client, text, trace_path=output.with_suffix('.events.jsonl'),
                                 team_delta_path=output.with_suffix('.team.jsonl'))
        report = batch.run(args.round_id, args.text_per_category, args.voice_per_category,
                           voice, checkpoint=lambda data: save(output, {**data, 'audio_archive_root': str(archive)}), previous=previous,
                           continue_voice_timeouts=previous is not None)
        print(json.dumps(report['summary'], indent=2))


if __name__ == '__main__':
    main()
