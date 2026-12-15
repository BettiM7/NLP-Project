"""Entry point for Mike's final system: architecture 8, the Elephant ensemble.

Same settings as main.ipynb with ARCHITECTURE_ID = 8 and Ministral 3 14B as the chat model.
Run from this folder after `uv sync` and filling in `.env` (see README.md and VASTAI_setup.md).

    python run.py status                                  # login and show the round; no questions
    python run.py offline [--limit N]                     # replay local_test/validation.jsonl
    python run.py rehearsal --round-id 2 --mode text      # live Rehearsal round (practice)
    python run.py competition --round-id 3 --mode voice --play-competition

Live commands submit real answers and change the team score.
"""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

ARCHITECTURE_ID = 8
MODEL_TAG = "ministral-3:14b"
OLLAMA_KEEP_ALIVE = "10m"
CATEGORY_WEIGHTS = {"entertainment": {"votes": 0.0}, "science_nature": {"votes": 0.0},
                    "university_knowledge": {"votes": 1.0}}
ENSEMBLE_OPTIONS = {"confident_margin": 0.6, "ensemble_seconds": 14.0,
                    "weights": {"elephant": 1.0, "votes": 0.5, "programs": 1.25},
                    "category_weights": CATEGORY_WEIGHTS,
                    "no_rotation_categories": ("entertainment",), "override_margin": 0.1}
COUNT_PER_TOPIC = {"text": 10, "voice": 5}
MARGIN_SECONDS = {"text": 2.0, "voice": 5.0}


def progress(total):
    def update(completed):
        print(f"\rQuestions completed: {completed} / {total}", end="\n" if completed == total else "",
              flush=True)
    return update


def build_system(has_cuda):
    """Start the chat model and construct architecture 8 with the notebook's final settings."""
    from mtq.notebook import available_architectures, build_strategy, warm_up
    from mtq.notebook_setup import start_chat_model

    vllm_base_url = os.getenv("VLLM_BASE_URL")
    if ARCHITECTURE_ID not in available_architectures(has_cuda, vllm_base_url):
        sys.exit("Architecture 8 needs a CUDA GPU or VLLM_BASE_URL in .env.")
    elephant_model = os.getenv("VLLM_SERVED_MODEL") or (
        "elephant-4bit" if vllm_base_url else "baselabs/elephant-1")
    llm, ollama_base_url = start_chat_model(MODEL_TAG, think=False, bootstrap=has_cuda,
                                            keep_alive=OLLAMA_KEEP_ALIVE)
    strategy = build_strategy(ARCHITECTURE_ID, llm, vllm_base_url=vllm_base_url,
                              elephant_model=elephant_model,
                              elephant_options={ARCHITECTURE_ID: ENSEMBLE_OPTIONS})
    warm_up(strategy, ARCHITECTURE_ID, llm, allow_generation_timeout=True)
    print("Architecture:", strategy.name, strategy.configuration())
    return strategy, llm, ollama_base_url


def cmd_status(_args, _has_cuda):
    from mtq.notebook import quiz_session

    with quiz_session() as client:
        print(client.status())


def cmd_offline(args, has_cuda):
    from mtq.local_test import load_questions, run_local_test
    from mtq.notebook import timestamped_path

    strategy, _llm, _url = build_system(has_cuda)
    questions = load_questions(ROOT / "local_test" / "validation.jsonl")
    total = len(questions) if args.limit is None else min(args.limit, len(questions))
    trace = timestamped_path(ROOT / "local_test_results", "local_test")
    report = run_local_test(strategy, questions, strategy=strategy, limit=args.limit,
                            network_margin=1.0, trace_path=trace, progress_callback=progress(total))
    print("Summary:", report["summary"])
    print("Trace saved to:", trace)


def cmd_live(args, has_cuda, *, practice):
    from mtq.live import run_live
    from mtq.notebook import QUIZ_CATEGORIES, print_live_summary, quiz_session, timestamped_path

    strategy, llm, ollama_base_url = build_system(has_cuda)
    count = args.per_category or COUNT_PER_TOPIC[args.mode]
    categories = args.categories or list(QUIZ_CATEGORIES)
    trace = timestamped_path(ROOT / "live_results", "live" if args.mode == "text" else "voice")
    extra, transcriber = {}, None
    if args.mode == "voice":
        from mtq.notebook_setup import setup_parakeet
        from mtq.ollama import OllamaClient
        from mtq.transcripts import TranscriptRepair

        transcriber = setup_parakeet(has_cuda, ROOT, os.getenv("PARAKEET_BASE_URL"))
        repair_llm = OllamaClient(model=MODEL_TAG, base_url=ollama_base_url, think=False,
                                  keep_alive=OLLAMA_KEEP_ALIVE)
        extra = {"mode": "voice", "transcriber": transcriber,
                 "audio_dir": trace.with_name(trace.stem + "_audio"),
                 "transcript_repair": TranscriptRepair(repair_llm, strip=True, seconds=8.0)}
    try:
        with quiz_session() as client:
            report = run_live(client, strategy, category=categories, count=count,
                              round_id=args.round_id, practice=practice, trace_path=trace,
                              margin=MARGIN_SECONDS[args.mode],
                              progress_callback=progress(count * len(categories)), **extra)
    finally:
        if transcriber is not None:
            transcriber.close()
    print_live_summary(report, trace)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="log in and print the round and score")
    offline = sub.add_parser("offline", help="score the final system on local_test/validation.jsonl")
    offline.add_argument("--limit", type=int, help="only the first N questions")
    for name in ("rehearsal", "competition"):
        live = sub.add_parser(name, help=f"play the {name} round live (submits real answers)")
        live.add_argument("--round-id", type=int, required=True, help="round ID shown by `status`")
        live.add_argument("--mode", choices=("text", "voice"), default="text")
        live.add_argument("--per-category", type=int, help="default: 10 text, 5 voice")
        live.add_argument("--categories", nargs="*")
        if name == "competition":
            live.add_argument("--play-competition", action="store_true", required=True,
                              help="required confirmation for the scored round")
    args = parser.parse_args()

    from mtq.notebook_setup import install_dependencies, locate_project

    _project, has_cuda = locate_project(str(ROOT))
    install_dependencies(ROOT, False)  # loads .env only
    if args.command == "status":
        cmd_status(args, has_cuda)
    elif args.command == "offline":
        cmd_offline(args, has_cuda)
    else:
        cmd_live(args, has_cuda, practice=args.command == "rehearsal")


if __name__ == "__main__":
    main()
