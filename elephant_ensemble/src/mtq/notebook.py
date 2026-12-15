"""Plumbing for main.ipynb: strategy construction, warmups, quiz login and progress output.

The notebook keeps the experiment's settings and flow visible; this module holds the
repetitive code around them so each cell reads as a short sequence of steps.
"""

import os
from contextlib import contextmanager
from datetime import datetime, timezone
from getpass import getpass
from pathlib import Path

from .strategies import ARCHITECTURES, create_strategy

# Architectures that score options with Elephant-1 through vLLM.
ELEPHANT_ARCHITECTURES = (5, 7, "7b", "7c", 8)
# Architectures that can read the local Wikipedia passage index.
PASSAGE_ARCHITECTURES = (6, 7, "7b")
QUIZ_CATEGORIES = (
    "high_school_science",
    "university_knowledge",
    "science_nature",
    "ancient_history",
    "entertainment",
    "philosophy_psychology",
)
WARMUP_QUESTION = {
    "text": "What is 2 + 2?",
    "category": "high_school_science",
    "options": [{"id": 0, "text": "3"}, {"id": 1, "text": "4"}],
}


def available_architectures(has_cuda, vllm_base_url):
    """Architecture IDs and names usable in this runtime. Elephant needs CUDA or a vLLM server."""
    return {
        architecture_id: name
        for architecture_id, (name, _) in ARCHITECTURES.items()
        if architecture_id not in ELEPHANT_ARCHITECTURES or has_cuda or vllm_base_url
    }


def prepare_passage_index(architecture_id, index_path, corpus_path=None):
    """Build a missing passage index from a corpus if one is given; return whether retrieval is on."""
    if architecture_id not in PASSAGE_ARCHITECTURES:
        return False
    index_path = Path(index_path)
    if not index_path.is_file():
        if corpus_path is None:
            print(f"Local passage index missing at {index_path}. Set PASSAGE_CORPUS to build it.")
            return False
        from .passages import build_index

        index_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Indexed {build_index(corpus_path, index_path)} Wikipedia passages.")
    print(f"Local passage retrieval: enabled ({index_path})")
    return True


def build_strategy(architecture_id, llm, *, vllm_base_url=None, elephant_model=None,
                   elephant_options=None, passage_index=None):
    """Construct the selected architecture with the settings it needs."""
    if architecture_id in ELEPHANT_ARCHITECTURES:
        options = (elephant_options or {}).get(architecture_id, {})
        return create_strategy(architecture_id, llm, base_url=vllm_base_url,
                               model=elephant_model, **options)
    if architecture_id == 6:
        return create_strategy(architecture_id, llm, passage_index=passage_index)
    return create_strategy(architecture_id, llm)


def warm_up(strategy, architecture_id, llm=None, *, allow_generation_timeout=False):
    """Load the models a strategy uses so that the first timed question is not slowed down."""
    strategy.predict(WARMUP_QUESTION, timeout=29)
    if architecture_id in (7, "7b"):
        print("Tool selection warmup (seconds):", strategy.baseline.warmup())
    elif architecture_id == "7c":
        print("Ministral thinking warmup:",
              strategy.baseline.warmup(allow_generation_timeout=allow_generation_timeout))
    elif llm is not None and architecture_id in ELEPHANT_ARCHITECTURES:
        # Confident Elephant answers skip the chat model, so load it explicitly.
        from .strategies.single import SingleCall

        SingleCall(llm).predict(WARMUP_QUESTION, timeout=29)


def timestamped_path(directory, prefix):
    """A new trace path such as ``live_results/live_20261130T123110_866082Z.json``."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    return Path(directory) / f"{prefix}_{stamp}.json"


def progress_bar(total):
    """Show a live "completed / total" line and return the callback that updates it."""
    from IPython.display import display

    handle = display(f"Questions completed: 0 / {total}", display_id=True)
    return lambda completed: handle.update(f"Questions completed: {completed} / {total}")


@contextmanager
def quiz_session():
    """A logged-in quiz client. Credentials come from the environment or a hidden prompt."""
    from .challenge import ChallengeClient

    username = os.getenv("MTQ_USERNAME") or input("Team username: ")
    password = os.getenv("MTQ_PASSWORD") or getpass("Team password: ")
    client = ChallengeClient()
    try:
        client.login(username, password)
        del password
        yield client
    finally:
        client.close()


def print_live_summary(report, trace_path):
    summary = report["summary"]
    print(f"Correct / assessed: {summary['correct']} / {summary['assessed']}")
    print(f"Questions received: {summary['questions_received']}; "
          f"answer responses: {summary['answer_responses_received']}")
    print(f"Wrong: {summary['wrong']}; late: {summary['late']}; skipped: {summary['skipped']}; "
          f"uncertain submissions: {summary['uncertain_submissions']}")
    print(f"Points from confirmed responses: {summary['points']}")
    print("Stopped:", report["stop_reason"])
    print("Trace saved to:", trace_path)
