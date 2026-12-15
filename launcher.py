"""Set up, check and run one of the three team systems from one notebook.

Folders: ensemble_rag_escalation/ (Andrii), elephant_ensemble/ (Mike), checked_hybrid/ (Fatih).

The three folders are separate projects that all name their package ``mtq``, so nothing here imports
them. Each system gets its own ``<folder>/.venv``, built in a background thread, and every command
runs as ``<folder>/.venv/bin/python run.py ...`` with its output streamed into the caller.

Only the standard library is used, so any Jupyter kernel can import this file. No check contacts the
quiz server; only ``run(..., "status")``, ``rehearsal`` and ``competition`` do.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from getpass import getpass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / ".launcher"
SYSTEMS = ("ensemble_rag_escalation", "elephant_ensemble", "checked_hybrid")
ALIASES = {"andrii": "ensemble_rag_escalation", "mike": "elephant_ensemble", "fatih": "checked_hybrid"}
DEFAULT_SYSTEM = "ensemble_rag_escalation"
ANDRII, MIKE, FATIH = SYSTEMS

# What each command needs. A failed check removes the features it names.
COMMAND_NEEDS = {
    "status": {"env", "login"},
    "offline": {"env", "llm", "offline"},
    "text": {"env", "login", "llm"},
    "voice": {"env", "login", "llm", "voice"},
}

ANDRII_MODELS = ("qwen3.5:9b", "ministral-3:14b", "gemma4:12b")
ANDRII_VOICE_MODELS = ("qwen3.5:9b", "gemma4:12b")
MIKE_CHAT_MODEL = "ministral-3:14b"
FATIH_MODELS = ("qwen3.5:9b", "nomic-embed-text")
FATIH_QWEN_DIGEST = "d63f830f28d515fefea546f213fca7a75e9dd5176ef51a6deabc952d1c99a911"
FATIH_CORPUS = ("full.npy", "full.json", "full.manifest.json", "plan.json")

_session_env: dict[str, str] = {}  # credentials typed into login(); passed to runs, never written


# ---------------------------------------------------------------- helpers

def resolve(system: str) -> str:
    """The folder name for a system, also accepting the author's name."""
    system = ALIASES.get(system, system)
    if system not in SYSTEMS:
        raise ValueError(f"Choose one of {SYSTEMS} (or {tuple(ALIASES)})")
    return system


def folder(system: str) -> Path:
    return ROOT / resolve(system)


def venv_python(system: str) -> Path:
    venv = folder(system) / ".venv"
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def read_env_file(path: Path) -> dict[str, str]:
    values = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def setting(system: str, key: str, default: str | None = None) -> str | None:
    """A value from the session, the environment, or the system's .env, in that order."""
    for source in (_session_env, os.environ, read_env_file(folder(system) / ".env")):
        if source.get(key):
            return source[key]
    return default


def _get_json(url: str, timeout: float = 3.0):
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def _reachable(url: str, timeout: float = 3.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout):
            return True
    except urllib.error.HTTPError:
        return True  # something answered
    except (urllib.error.URLError, OSError, ValueError):
        return False


def _ollama_models(base_url: str) -> dict[str, str] | None:
    """Installed Ollama models (name -> digest), or None if the server does not answer."""
    try:
        data = _get_json(base_url.rstrip("/") + "/api/tags")
    except (urllib.error.URLError, OSError, ValueError):
        return None
    return {m["name"]: m.get("digest", "") for m in data.get("models", [])}


def _has_cuda() -> bool:
    if not sys.platform.startswith("linux"):
        return False
    return shutil.which("nvidia-smi") is not None and subprocess.call(
        ["nvidia-smi", "-L"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0


# ---------------------------------------------------------------- setup

def _setup_steps(system: str) -> tuple[list[list[str]], Path]:
    """Commands that build <folder>/.venv, and the file whose content decides when to rebuild."""
    uv = shutil.which("uv")
    py = str(venv_python(system))
    if system == MIKE:
        if uv:
            return [[uv, "sync"]], folder(system) / "uv.lock"
        return [[sys.executable, "-m", "venv", ".venv"], [py, "-m", "pip", "install", "-q", "-e", "."]], \
            folder(system) / "pyproject.toml"
    if system == ANDRII:
        install = ["-r", "requirements.txt"]
        deps = folder(system) / "requirements.txt"
    else:  # checked_hybrid: the audio extra has no wheels for Python 3.15 yet
        install = ["-e", ".[audio,math]"]
        deps = folder(system) / "pyproject.toml"
    if uv:
        return [[uv, "venv", "-q", "--allow-existing", "-p", "3.12", ".venv"],
                [uv, "pip", "install", "-q", "--python", py, *install]], deps
    return [[sys.executable, "-m", "venv", ".venv"], [py, "-m", "pip", "install", "-q", *install]], deps


class Setup:
    """Builds one system's virtual environment in a background thread."""

    def __init__(self, system: str, force: bool = False):
        self.system = system
        self.log = LOGS / f"setup-{system}.log"
        self.state = "pending"
        self.error: str | None = None
        self.started = time.monotonic()
        self.seconds: float | None = None
        steps, deps = _setup_steps(system)
        self._steps = steps
        self._stamp = folder(system) / ".venv" / ".launcher-stamp"
        self._digest = hashlib.sha256(deps.read_bytes()).hexdigest()
        self._force = force
        self._thread = threading.Thread(target=self._run, name=f"setup-{system}", daemon=True)
        self._thread.start()

    def _run(self):
        LOGS.mkdir(exist_ok=True)
        try:
            if (not self._force and venv_python(self.system).exists() and self._stamp.is_file()
                    and self._stamp.read_text().strip() == self._digest):
                self.state = "ready"
                return
            self.state = "installing"
            with self.log.open("w") as log:
                for step in self._steps:
                    log.write("$ " + " ".join(step) + "\n")
                    log.flush()
                    code = subprocess.call(step, cwd=folder(self.system), stdout=log,
                                           stderr=subprocess.STDOUT)
                    if code:
                        raise RuntimeError(f"`{' '.join(step)}` exited with {code}")
            self._stamp.write_text(self._digest)
            self.state = "ready"
        except Exception as error:  # reported by check(), never raised in the thread
            self.state, self.error = "failed", str(error)
        finally:
            self.seconds = round(time.monotonic() - self.started, 1)

    @property
    def done(self) -> bool:
        return self.state in ("ready", "failed")

    def wait(self, timeout: float | None = None) -> "Setup":
        """Block until setup ends, printing a heartbeat every 15 s."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while not self.done and (deadline is None or time.monotonic() < deadline):
            self._thread.join(15)
            if not self.done:
                print(f"  ... still installing {self.system} "
                      f"({time.monotonic() - self.started:.0f} s, log: {self.log.relative_to(ROOT)})",
                      flush=True)
        return self

    def __repr__(self):
        extra = f", {self.seconds} s" if self.seconds is not None else ""
        return f"<Setup {self.system}: {self.state}{extra}>"


_setups: dict[str, Setup] = {}


def start_setup(system: str = DEFAULT_SYSTEM, force: bool = False) -> Setup:
    """Start (or reuse) the background environment build for ``system`` and return at once."""
    system = resolve(system)
    if force or system not in _setups or _setups[system].state == "failed":
        _setups[system] = Setup(system, force=force)
    setup = _setups[system]
    print(f"Setting up {system} in the background ({setup.state}); "
          f"environment: {system}/.venv, log: .launcher/setup-{system}.log")
    return setup


# ---------------------------------------------------------------- credentials

def login(system: str = DEFAULT_SYSTEM, prompt: bool = True) -> bool:
    """Make MTQ_USERNAME / MTQ_PASSWORD available to runs; prompt (hidden) if they are not set."""
    system = resolve(system)
    have = setting(system, "MTQ_USERNAME") and setting(system, "MTQ_PASSWORD")
    if have:
        print("Quiz credentials: found (environment or", f"{system}/.env)")
        return True
    if not prompt:
        print("Quiz credentials: not set")
        return False
    username = input("Team username: ").strip()
    password = getpass("Team password: ")
    if username and password:
        _session_env.update(MTQ_USERNAME=username, MTQ_PASSWORD=password)
        print("Quiz credentials: kept for this kernel session only")
        return True
    print("Quiz credentials: not set")
    return False


# ---------------------------------------------------------------- checks

@dataclass
class Check:
    item: str
    ok: bool
    detail: str
    fix: str = ""
    blocks: set = field(default_factory=set)  # features unavailable when this fails
    warn_only: bool = False  # failing does not block anything, but is worth knowing


@dataclass
class Report:
    system: str
    checks: list[Check]

    def missing(self) -> set:
        return {feature for c in self.checks if not c.ok for feature in c.blocks}

    def can(self, command: str) -> bool:
        return not (COMMAND_NEEDS[command] & self.missing())

    def why_not(self, command: str) -> str:
        lacking = COMMAND_NEEDS[command] & self.missing()
        items = [c.item for c in self.checks if not c.ok and c.blocks & lacking]
        return ", ".join(items)

    def _symbol(self, c: Check) -> str:
        return "✅" if c.ok else ("⚠️" if c.warn_only or not c.blocks & {"env", "login", "llm"} else "❌")

    def _ipython_display_(self):
        from IPython.display import HTML, display

        rows = "".join(
            f"<tr><td>{self._symbol(c)}</td><td>{c.item}</td><td>{c.detail}</td>"
            f"<td><code>{c.fix}</code></td></tr>" for c in self.checks)
        commands = " · ".join(f"{'✅' if self.can(k) else '❌'} {k}" for k in COMMAND_NEEDS)
        display(HTML(f"<b>{self.system}</b>: {commands}<table><tr><th></th><th>Check</th>"
                     f"<th>Found</th><th>Fix</th></tr>{rows}</table>"))

    def __str__(self):
        lines = [f"{self.system}: " + "  ".join(
            f"{'ok' if self.can(k) else 'NO'}:{k}" for k in COMMAND_NEEDS)]
        for c in self.checks:
            lines.append(f"  {self._symbol(c)} {c.item}: {c.detail}" + (f"  -> {c.fix}" if c.fix and not c.ok else ""))
        return "\n".join(lines)


def _env_check(system: str) -> Check:
    setup = _setups.get(system)
    if setup is None:
        ready = venv_python(system).exists()
        return Check("Python environment", ready, f"{system}/.venv" + ("" if ready else " missing"),
                     f"launcher.start_setup('{system}')", {"env"})
    if setup.state == "failed":
        return Check("Python environment", False, f"setup failed: {setup.error}",
                     f"see .launcher/setup-{system}.log, then launcher.start_setup('{system}', force=True)",
                     {"env"})
    if not setup.done:
        return Check("Python environment", False, f"still installing ({setup.state})",
                     "re-run the check when setup finishes", {"env"})
    return Check("Python environment", True, f"{system}/.venv ready")


def _login_check(system: str) -> Check:
    ok = bool(setting(system, "MTQ_USERNAME") and setting(system, "MTQ_PASSWORD"))
    return Check("Quiz credentials", ok, "MTQ_USERNAME and MTQ_PASSWORD set" if ok else "not set",
                 f"launcher.login('{system}') or {system}/.env", {"login"})


def _ollama_check(label: str, base_url: str, models: tuple, blocks: set, fix_server: str,
                  digests: dict | None = None) -> list[Check]:
    installed = _ollama_models(base_url)
    if installed is None:
        return [Check(f"Ollama at {base_url}", False, "no answer", fix_server, blocks)]
    checks = [Check(f"Ollama at {base_url}", True, f"{len(installed)} models installed")]
    absent = [m for m in models if m not in installed and f"{m}:latest" not in installed]
    checks.append(Check(label, not absent, "all present" if not absent else "missing: " + ", ".join(absent),
                        " && ".join(f"ollama pull {m}" for m in absent), blocks))
    for model, digest in (digests or {}).items():
        found = installed.get(model, installed.get(f"{model}:latest", ""))
        if found and found != digest:
            checks.append(Check(f"{model} digest", False, f"{found[:12]}… differs from the frozen {digest[:12]}…",
                                "restore the team's model build (docs/submission-dec13.md)", blocks))
    return checks


def _checks_andrii() -> list[Check]:
    base = folder(ANDRII)
    ollama = setting(ANDRII, "OLLAMA_URL", "http://localhost:11434")
    asr = setting(ANDRII, "ASR_URL", "http://localhost:11500")
    host = base / "data" / "vast_instance.json"
    checks = [
        Check("GPU host (vast.ai)", host.is_file(),
              "data/vast_instance.json found" if host.is_file() else "no host recorded",
              "set START_GPU_HOST = True (costs money) or run scripts/vast.py up", warn_only=True),
        Check("VAST_API_KEY", bool(setting(ANDRII, "VAST_API_KEY")), "needed only to create/destroy hosts",
              "add VAST_API_KEY to ensemble_rag_escalation/.env", warn_only=True),
        *_ollama_check("Ensemble models", ollama, ANDRII_MODELS, {"llm"},
                       "launcher.start_tunnel() (after the GPU host is up)"),
        Check(f"Whisper ASR at {asr}", _reachable(asr + "/health") or _reachable(asr), "voice transcription",
              "launcher.vast('asr', '--asr-resident') with the tunnel open", {"voice"}),
        Check("MTQ_WIKI_CONTACT", bool(setting(ANDRII, "MTQ_WIKI_CONTACT")),
              "Wikipedia allows ~200 req/min with it, ~10 without", "add MTQ_WIKI_CONTACT to ensemble_rag_escalation/.env",
              warn_only=True),
    ]
    store = base / "data" / "questions" / "questions.jsonl"
    shared = ROOT / "data" / "questions" / "questions.jsonl"
    fix = (f"cp {shared.relative_to(ROOT)} ensemble_rag_escalation/data/questions/" if shared.is_file()
           else "get questions.jsonl from Andrii (docs/question_store.md)")
    checks.append(Check("Question store", store.is_file(), "data/questions/questions.jsonl (not in git)",
                        fix, {"offline"}))
    return checks


def _checks_mike() -> list[Check]:
    base = folder(MIKE)
    cuda = _has_cuda()
    checks = [Check("CUDA GPU", cuda, "local GPU starts Elephant, Ollama and Parakeet here" if cuda
                    else "none; services must be remote (VASTAI_setup.md)", warn_only=True)]
    vllm = setting(MIKE, "VLLM_BASE_URL")
    if vllm:
        url = vllm.rstrip("/") + ("" if vllm.rstrip("/").endswith("/v1") else "/v1") + "/models"
        ok = _reachable(url)
        checks.append(Check("Elephant-1 (vLLM)", ok, f"{url} " + ("answers" if ok else "no answer"),
                            "open the SSH tunnel to the vLLM server (VASTAI_setup.md)", {"llm"}))
    else:
        checks.append(Check("Elephant-1 (vLLM)", cuda, "started locally on CUDA" if cuda else "VLLM_BASE_URL not set",
                            "set VLLM_BASE_URL in elephant_ensemble/.env", {"llm"}))
    ollama = setting(MIKE, "OLLAMA_BASE_URL")
    if ollama:
        checks += _ollama_check("Chat model", ollama, (MIKE_CHAT_MODEL,), {"llm"},
                                "open the SSH tunnel to Ollama (VASTAI_setup.md)")
    else:
        checks.append(Check("Chat model (Ollama)", cuda, "bootstrapped locally on CUDA" if cuda
                            else "OLLAMA_BASE_URL not set", "set OLLAMA_BASE_URL in elephant_ensemble/.env", {"llm"}))
    parakeet = setting(MIKE, "PARAKEET_BASE_URL")
    voice_ok = _reachable(parakeet.rstrip("/") + "/health") if parakeet else cuda
    checks.append(Check("Parakeet ASR", voice_ok, parakeet or ("local on CUDA" if cuda else "PARAKEET_BASE_URL not set"),
                        "set PARAKEET_BASE_URL (VASTAI_setup.md, section 7)", {"voice"}))
    validation = base / "local_test" / "validation.jsonl"
    checks.append(Check("Validation set", validation.is_file(), "local_test/validation.jsonl", "", {"offline"}))
    return checks


def _checks_fatih() -> list[Check]:
    base = folder(FATIH)
    ollama = "http://127.0.0.1:11434"  # fixed in checked_hybrid/src/mtq/ollama.py
    checks = _ollama_check("Answer + embedding models", ollama, FATIH_MODELS, {"llm"},
                           "start Ollama on this machine (`ollama serve`)",
                           digests={"qwen3.5:9b": FATIH_QWEN_DIGEST})
    corpus = base / "local_corpus" / "coverage-v1"
    absent = [name for name in FATIH_CORPUS if not (corpus / name).is_file()]
    checks.append(Check("Frozen retrieval index", not absent, "local_corpus/coverage-v1" +
                        ("" if not absent else " missing " + ", ".join(absent)), "", {"llm"}))
    whisper = base / "local_models" / "whisper-small-en"
    checks.append(Check("Whisper small.en weights", (whisper / "model.bin").is_file(), str(whisper.relative_to(ROOT)),
                        "hf download Systran/faster-whisper-small.en --revision "
                        "d1d751a5f8271d482d14ca55d9e2deeebbae577f --local-dir local_models/whisper-small-en",
                        {"voice"}))
    return checks


def check(system: str = DEFAULT_SYSTEM) -> Report:
    """Check everything the system needs; nothing here contacts the quiz server."""
    system = resolve(system)
    specific = {ANDRII: _checks_andrii, MIKE: _checks_mike, FATIH: _checks_fatih}[system]()
    report = Report(system, [_env_check(system), _login_check(system), *specific])
    if system == FATIH:
        report.checks.append(Check("Offline replay", False, "not available for checked_hybrid", "", {"offline"},
                                   warn_only=True))
    return report


# ---------------------------------------------------------------- running

def _run_env(system: str) -> dict:
    env = dict(os.environ)
    env.update(_session_env)
    env["PYTHONUNBUFFERED"] = "1"
    env.pop("VIRTUAL_ENV", None)
    return env


def _stream(command: list[str], cwd: Path, env: dict) -> int:
    print("$", " ".join(str(part) for part in command), flush=True)
    process = subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    try:
        for line in process.stdout:
            print(line, end="", flush=True)
        return process.wait()
    except KeyboardInterrupt:
        process.send_signal(signal.SIGINT)  # lets the runner stop between questions
        return process.wait()


def _require_env(system: str):
    setup = _setups.get(system)
    if setup is not None and not setup.done:
        print(f"Waiting for the {system} environment ...")
        setup.wait()
    if not venv_python(system).exists():
        raise RuntimeError(f"{system}/.venv is missing: run launcher.start_setup('{system}') first")


def run(system: str, *args: str) -> int:
    """Run ``<system>/run.py <args>`` in its own environment and stream the output."""
    system = resolve(system)
    _require_env(system)
    return _stream([str(venv_python(system)), "run.py", *map(str, args)], folder(system), _run_env(system))


def rehearsal(system: str, mode: str = "text", round_id: int | None = None,
              per_category: int | None = None) -> int:
    """Play the Rehearsal round live with the system's final architecture (submits answers)."""
    system = resolve(system)
    if system == MIKE:
        if round_id is None:
            raise ValueError("elephant_ensemble needs round_id (see the status output)")
        args = ["rehearsal", "--round-id", round_id, "--mode", mode]
        args += ["--per-category", per_category] if per_category else []
    elif system == ANDRII:
        args = ["rehearsal", "--mode", mode] + (["--per-category", per_category] if per_category else [])
    else:  # checked_hybrid plays text and voice in one balanced batch
        args = ["rehearsal"] + (["--per-mode-category", per_category] if per_category else [])
    return run(system, *args)


def competition(system: str, *, round_id: int, mode: str = "text", text_per_category: int | None = None,
                voice_per_category: int | None = None, per_category: int | None = None) -> int:
    """The scored Competition run. Every question is served once: start it on purpose."""
    system = resolve(system)
    if system == FATIH:
        if text_per_category is None or voice_per_category is None:
            raise ValueError("checked_hybrid needs text_per_category and voice_per_category")
        args = ["competition", "--round-id", round_id, "--text-per-category", text_per_category,
                "--voice-per-category", voice_per_category]
    elif system == MIKE:
        args = ["competition", "--round-id", round_id, "--mode", mode]
        args += ["--per-category", per_category] if per_category else []
    else:  # ensemble_rag_escalation's play.py itself checks that the open round is the Competition
        args = ["competition", "--mode", mode] + (["--per-category", per_category] if per_category else [])
    return run(system, *args, "--play-competition")


# ---------------------------------------------------------------- GPU host for ensemble_rag_escalation

_tunnel: subprocess.Popen | None = None


def vast(*args: str) -> int:
    """Run ensemble_rag_escalation/scripts/vast.py with arguments, e.g. vast('up', '--yes', ...) or vast('destroy')."""
    _require_env(ANDRII)
    return _stream([str(venv_python(ANDRII)), "scripts/vast.py", *map(str, args)], folder(ANDRII),
                   _run_env(ANDRII))


def start_gpu_host() -> int:
    """Rent the vast.ai host with the three models. It costs money until destroy_gpu_host()."""
    return vast("up", "--yes", "--disk", "50", "--models", *ANDRII_MODELS)


def destroy_gpu_host() -> int:
    stop_tunnel()
    return vast("destroy")


def start_tunnel(wait: float = 20.0) -> bool:
    """Open the SSH tunnel to the GPU host in the background (Ollama :11434, ASR :11500)."""
    global _tunnel
    if _tunnel is not None and _tunnel.poll() is None:
        print("Tunnel already running")
        return True
    if not (folder(ANDRII) / "data" / "vast_instance.json").is_file():
        print("No GPU host recorded (ensemble_rag_escalation/data/vast_instance.json); start one first. Skipping the tunnel.")
        return False
    _require_env(ANDRII)
    LOGS.mkdir(exist_ok=True)
    log = (LOGS / "tunnel.log").open("a")
    _tunnel = subprocess.Popen([str(venv_python(ANDRII)), "scripts/vast.py", "tunnel"], cwd=folder(ANDRII),
                               env=_run_env(ANDRII), stdin=subprocess.DEVNULL, stdout=log,
                               stderr=subprocess.STDOUT)
    url = setting(ANDRII, "OLLAMA_URL", "http://localhost:11434") + "/api/tags"
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline and _tunnel.poll() is None:
        if _reachable(url):
            print("Tunnel open: Ollama answers on", url.rsplit("/api", 1)[0])
            return True
        time.sleep(1)
    print("Tunnel started but Ollama is not answering yet; see .launcher/tunnel.log"
          if _tunnel.poll() is None else f"Tunnel exited ({_tunnel.returncode}); see .launcher/tunnel.log")
    return _tunnel.poll() is None


def stop_tunnel():
    global _tunnel
    if _tunnel is not None and _tunnel.poll() is None:
        _tunnel.terminate()
        _tunnel.wait(10)
        print("Tunnel closed")
    _tunnel = None
