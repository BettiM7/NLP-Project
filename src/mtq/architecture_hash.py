"""Fingerprint the project source files used by a registered architecture."""

import hashlib
from pathlib import Path


_FILES = {
    "single_call_confidence": ("strategies/single.py",),
    "single_call": ("strategies/single.py",),
    "wikipedia_rag": ("strategies/wikipedia.py", "wikipedia_worker.py"),
    "bounded_verification": ("strategies/verification.py", "strategies/single.py"),
    "elephant_decision": ("strategies/elephant.py", "strategies/single.py", "elephant_worker.py", "vllm.py"),
    "evidence_gated_retrieval": ("strategies/evidence.py", "strategies/single.py", "passages.py"),
    "elephant_tools": ("strategies/tools.py", "strategies/elephant.py", "strategies/single.py",
                       "elephant_worker.py", "vllm.py", "calculator.py", "tool_worker.py", "passages.py",
                       "strategies/verification.py"),
}


def architecture_sha256(strategy):
    """Return a deterministic hash of the architecture's source files, if known."""
    files = _FILES.get(strategy.name) if isinstance(strategy.name, str) else None
    if files is None:
        return None
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    try:
        for name in sorted(files):
            content = (root / name).read_bytes()
            digest.update(name.encode("utf-8") + b"\0")
            digest.update(len(content).to_bytes(8, "big"))
            digest.update(content)
    except OSError:
        return None
    return digest.hexdigest()
