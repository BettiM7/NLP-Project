"""Entry point for Fatih's final system: the reliable checked hybrid (qwen3.5:9b + frozen retrieval index).

Text questions go to ReliableHybridSolver(CheckedHybridSolver), voice questions through two
faster-whisper small.en transcribers and voice profile v4 into the same solver. Setup is in
README.md (pip install -e '.[audio,math]', Ollama models, Whisper weights).

    python run.py status                                    # login and show the round; no questions
    python run.py rehearsal [--per-mode-category 10]        # balanced live Rehearsal, text + voice
    python run.py competition --round-id N --text-per-category T --voice-per-category V \\
        --play-competition

Live commands submit real answers. Results go to local_test_results/ unless --output is given.
"""

import argparse
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run_module(module, args):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT / "src"), str(ROOT),
                                                      env.get("PYTHONPATH")]))
    command = [sys.executable, "-m", module, *args]
    print("$", " ".join(command), flush=True)
    sys.exit(subprocess.call(command, cwd=ROOT, env=env))


def default_output(prefix):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return ROOT / "local_test_results" / f"{prefix}-{stamp}.json"


def status():
    sys.path.insert(0, str(ROOT / "src"))
    from dotenv import load_dotenv

    from mtq.challenge import ChallengeClient

    load_dotenv(ROOT / ".env")
    client = ChallengeClient()
    try:
        client.login(os.getenv("MTQ_USERNAME"), os.getenv("MTQ_PASSWORD"))
        print(client.status())
    finally:
        client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="log in and print the round and score")
    rehearsal = sub.add_parser("rehearsal", help="balanced live Rehearsal batch (text and voice)")
    rehearsal.add_argument("--per-mode-category", type=int, default=10)
    rehearsal.add_argument("--output", type=Path)
    competition = sub.add_parser("competition", help="the scored Competition run")
    competition.add_argument("--round-id", type=int, required=True)
    competition.add_argument("--text-per-category", type=int, required=True)
    competition.add_argument("--voice-per-category", type=int, required=True)
    competition.add_argument("--output", type=Path)
    competition.add_argument("--play-competition", action="store_true", required=True,
                             help="required confirmation for the scored round")
    competition.add_argument("--resume-from", type=Path, help="previous checkpoint; write to a fresh output")
    args = parser.parse_args()

    if args.command == "status":
        status()
    elif args.command == "rehearsal":
        run_module("scripts.live_candidate_rehearsal",
                   ["--per-mode-category", str(args.per_mode_category),
                    "--output", str(args.output or default_output("rehearsal"))])
    else:
        run_module("scripts.run_final_quiz",
                   ["--play-competition", "--round-id", str(args.round_id),
                    "--text-per-category", str(args.text_per_category),
                    "--voice-per-category", str(args.voice_per_category),
                    "--output", str(args.output or default_output("competition")),
                    *(["--resume-from", str(args.resume_from)] if args.resume_from else [])])


if __name__ == "__main__":
    main()
