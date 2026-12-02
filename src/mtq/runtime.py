"""Set up local inference backends in the notebook runtime."""

import ctypes
import os
import shutil
import subprocess
import sys
import time
import urllib.request


def has_cuda_gpu():
    if not sys.platform.startswith("linux"):
        return False
    try:
        cuda = ctypes.CDLL("libcuda.so.1")
        count = ctypes.c_int()
        return (cuda.cuInit(0) == 0
                and cuda.cuDeviceGetCount(ctypes.byref(count)) == 0
                and count.value > 0)
    except (OSError, AttributeError):
        return False


def ensure_vllm_executable(env_dir, *, bitsandbytes=False):
    """Install the Elephant-compatible CUDA build in a separate environment."""
    override = os.getenv("MTQ_VLLM_EXECUTABLE")
    if override:
        return override

    executable = env_dir / "bin" / "vllm"
    if executable.is_file():
        return str(executable)

    uv = shutil.which("uv")
    if uv:
        uv_command = [uv]
    else:
        uv_command = [sys.executable, "-m", "uv"]
        subprocess.run([sys.executable, "-m", "pip", "install", "uv"], check=True)

    python = env_dir / "bin" / "python"
    if not python.is_file():
        subprocess.run([*uv_command, "venv", "--python", "3.12", str(env_dir)], check=True)
    if bitsandbytes:
        subprocess.run(
            [*uv_command, "pip", "install", "--python", str(python), "--no-deps",
             "vllm-bnb-plugin==0.0.3", "bitsandbytes>=0.48.1"],
            check=True,
        )
    subprocess.run(
        [*uv_command, "pip", "install", "--python", str(python), "--prerelease", "allow", "vllm",
         "--torch-backend=auto", "--extra-index-url", "https://wheels.vllm.ai/nightly"],
        check=True,
    )
    return str(executable)


PARAKEET_REQUIREMENTS = ("nemo_toolkit[asr]>=2.4,<3",)


def ensure_parakeet_python(env_dir):
    """Install NeMo for the Parakeet worker in its own environment, apart from vLLM's PyTorch."""
    override = os.getenv("MTQ_PARAKEET_PYTHON")
    if override:
        return override
    python = env_dir / "bin" / "python"
    ready = env_dir / ".mtq-parakeet-ready"
    if python.is_file() and ready.is_file():
        return str(python)
    uv = shutil.which("uv")
    if uv:
        uv_command = [uv]
    else:
        uv_command = [sys.executable, "-m", "uv"]
        subprocess.run([sys.executable, "-m", "pip", "install", "uv"], check=True)
    if not python.is_file():
        subprocess.run([*uv_command, "venv", "--python", "3.12", str(env_dir)], check=True)
    subprocess.run(
        [*uv_command, "pip", "install", "--python", str(python), "--torch-backend=auto",
         *PARAKEET_REQUIREMENTS],
        check=True,
    )
    ready.touch()
    return str(python)


def start_local_server(command, health_url, log_path, *, startup_seconds):
    """Start a server when its health endpoint is unavailable."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def healthy():
        try:
            with opener.open(health_url, timeout=2) as response:
                return response.status == 200
        except OSError:
            return False

    if healthy():
        return
    with open(log_path, "a") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
    deadline = time.monotonic() + startup_seconds
    try:
        while time.monotonic() < deadline and process.poll() is None:
            if healthy():
                return
            time.sleep(1)
    except KeyboardInterrupt:
        if process.poll() is None:
            process.terminate()
        raise
    # Another process may have started the server after the first health check.
    if healthy():
        return
    if process.poll() is None:
        process.terminate()
    raise RuntimeError(f"{command[0]} failed to start. Inspect {log_path}")
