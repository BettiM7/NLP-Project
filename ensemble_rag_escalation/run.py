"""Entry point for Andrii's final system: the router with a multi-model letter ensemble and RAG escalation.

Wraps scripts/play.py and scripts/agent/eval_offline.py with the settings from the final live
runs (README.md, "Running it"). Text uses the 3-model ensemble, voice the 2-model ensemble with
Whisper resident on the GPU host. Start the GPU host and tunnel first:

    python scripts/vast.py up --yes --disk 50 --models qwen3.5:9b ministral-3:14b gemma4:12b
    python scripts/vast.py tunnel

Then, from this folder:

    python run.py status                                   # login and show the round; no questions
    python run.py offline                                  # text eval on the local question store
    python run.py rehearsal --mode text [--per-category 5] # live Rehearsal round
    python run.py competition --mode voice --play-competition

Extra arguments after `--` go to the wrapped script unchanged. Live commands submit real answers.
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = "qwen3.5:9b"
ENSEMBLE = {"text": "qwen3.5:9b:v2,ministral-3:14b:v3,gemma4:12b:v3",
            "voice": "qwen3.5:9b:v2,gemma4:12b:v3"}
MODE_FLAGS = {"text": [], "voice": ["--margin", "3"]}


def run(script, args):
    command = [sys.executable, str(ROOT / script), *args]
    print("$", " ".join(command), flush=True)
    sys.exit(subprocess.call(command, cwd=ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="log in and print the round and categories")
    sub.add_parser("offline", help="evaluate the text system on the question store")
    for name in ("rehearsal", "competition"):
        live = sub.add_parser(name, help=f"play the {name} round live (submits real answers)")
        live.add_argument("--mode", choices=("text", "voice"), default="text")
        live.add_argument("--per-category", type=int, default=5)
        if name == "competition":
            live.add_argument("--play-competition", action="store_true", required=True,
                              help="required confirmation for the scored round")
    argv = sys.argv[1:]
    passthrough = argv[argv.index("--") + 1:] if "--" in argv else []
    args = parser.parse_args(argv[:argv.index("--")] if "--" in argv else argv)

    final = ["--model", MODEL, "--letter-mode", "ensemble", "--escalate"]
    if args.command == "status":
        run("scripts/play.py", ["--dry-run", *passthrough])
    elif args.command == "offline":
        run("scripts/agent/eval_offline.py",
            [*final, "--ensemble", ENSEMBLE["text"], *passthrough])
    else:
        flags = [*final, "--mode", args.mode, "--ensemble", ENSEMBLE[args.mode],
                 "--per-category", str(args.per_category), *MODE_FLAGS[args.mode]]
        if args.command == "competition":
            flags.append("--competition")  # play.py still checks the open round is the Competition
        run("scripts/play.py", [*flags, *passthrough])


if __name__ == "__main__":
    main()
