"""Constants from the API reference (docs/api_readme.pdf), project paths and credential loading."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("MTQ_DATA_DIR", ROOT / "data"))
ARTIFACTS_DIR = ROOT / "artifacts"

BASE_URL = os.environ.get("MTQ_BASE_URL", "https://mai-nlp-course.usi.ch")  # always https://
TIMEOUT = 5.0  # seconds the client waits for any response
SAFE_RATE_TIME = 1.1  # min seconds between question requests (rate limit: 60/min)

CATEGORIES = [
    "high_school_science",
    "university_knowledge",
    "science_nature",
    "ancient_history",
    "entertainment",
    "philosophy_psychology",
]


def load_env(path: Path = ROOT / ".env") -> None:
    """Load KEY=VALUE lines from a .env file into os.environ (existing variables win)."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def credentials() -> tuple[str, str]:
    """Team username and password from MTQ_USERNAME / MTQ_PASSWORD (env or .env file)."""
    load_env()
    username = os.environ.get("MTQ_USERNAME", "").strip()
    password = os.environ.get("MTQ_PASSWORD", "")
    if not username or not password:
        raise SystemExit(
            "Missing credentials: copy .env.example to .env in the project root and fill in "
            "MTQ_USERNAME and MTQ_PASSWORD (or set them as environment variables)."
        )
    return username, password
