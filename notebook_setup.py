"""Notebook setup for local and hosted Jupyter runtimes."""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def locate_project(project_dir_override=None):
    kernel_dir = Path.cwd()
    override = project_dir_override or os.getenv("MTQ_PROJECT_DIR")
    if override:
        candidates = [Path(override).expanduser().resolve()]
    else:
        candidates = [kernel_dir, *kernel_dir.parents, Path("/content/NLP_code"), Path("/content/NLP-Project")]

    project_dir = next(
        (path for path in candidates
         if (path / "pyproject.toml").is_file() and (path / "src" / "mtq").is_dir()),
        None,
    )
    if project_dir is None:
        location = f" at {candidates[0]}" if override else f" from kernel directory {kernel_dir}"
        raise FileNotFoundError(
            f"Could not locate the NLP project{location}. Set PROJECT_DIR_OVERRIDE to the checkout "
            "directory containing pyproject.toml and src/mtq."
        )
    if not (project_dir / "src" / "mtq" / "runtime.py").is_file():
        raise FileNotFoundError(
            f"The checkout at {project_dir} is missing src/mtq/runtime.py. "
            "Sync the latest project files to the notebook machine and restart the kernel."
        )
    os.chdir(project_dir)

    # Make the selected checkout available to the notebook and worker processes.
    source_dir = str(project_dir / "src")
    sys.path[:] = [source_dir] + [path for path in sys.path if path != source_dir]
    os.environ["PYTHONPATH"] = os.pathsep.join(
        [source_dir] + [path for path in os.environ.get("PYTHONPATH", "").split(os.pathsep)
                        if path and path != source_dir]
    )

    from mtq.runtime import has_cuda_gpu

    has_cuda = has_cuda_gpu()
    print(f"Project: {project_dir}")
    print(f"Linux CUDA GPU available: {has_cuda}")
    return project_dir, has_cuda


def install_dependencies(project_dir, install_dependencies_flag):
    if install_dependencies_flag:
        # Keep these requirements in sync with pyproject.toml.
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "python-dotenv>=1,<2", "requests>=2,<3",
             "sympy>=1.13,<2", "pint>=0.24,<1"],
            check=True,
        )

    from dotenv import load_dotenv
    load_dotenv(project_dir / ".env")


def setup_ollama(needs_ollama, bootstrap_ollama, ollama_base_url,
                 ollama_model, prefetch_models, think, *, remote=False):
    if not needs_ollama:
        return

    import requests
    from mtq.runtime import start_local_server

    if bootstrap_ollama and not remote:
        if shutil.which("ollama") is None:
            subprocess.run(["bash", "-o", "pipefail", "-c", "curl -fsSL https://ollama.com/install.sh | sh"],
                           check=True)
        os.environ["OLLAMA_HOST"] = ollama_base_url
        start_local_server(["ollama", "serve"], ollama_base_url + "/",
                           Path(tempfile.gettempdir()) / "mtq-ollama.log", startup_seconds=60)

    try:
        response = requests.get(f"{ollama_base_url}/api/tags", timeout=5)
        response.raise_for_status()
        models = [model["name"] for model in response.json().get("models", [])]
    except requests.RequestException:
        hint = "Check OLLAMA_BASE_URL and the Vast SSH tunnel." if remote else "Check that Ollama is running."
        raise ConnectionError(f"Could not list Ollama models. {hint}") from None

    if bootstrap_ollama or remote:
        from mtq.ollama import pull_model

        models_to_pull = [ollama_model]
        if prefetch_models:
            models_to_pull += ["ministral-3:14b", "qwen3.5:9b", "gemma4:12b"]
        for model in dict.fromkeys(models_to_pull):
            if model not in models:
                print(f"Pulling {model} on the Ollama server...")
                pull_model(model, ollama_base_url)
    elif ollama_model not in models:
        raise ValueError(f"Pull {ollama_model} or choose an installed model: {models}")
    print(f"Selected: {ollama_model}. Thinking: {think}")


def setup_elephant(architecture_id, gpu_memory_utilization, *, base_url=None, model="baselabs/elephant-1"):
    from mtq.runtime import start_local_server

    if architecture_id not in (5, 7):
        return
    if base_url:
        from mtq.vllm import VLLMClient

        VLLMClient(model, base_url=base_url).check_model(
            key_env="VLLM_API_KEY",
        )
        return
    from mtq.runtime import ensure_vllm_executable

    vllm_url = "http://127.0.0.1:8000"
    vllm_executable = ensure_vllm_executable(Path(tempfile.gettempdir()) / "mtq-vllm")
    try:
        start_local_server(
            [vllm_executable, "serve", model, "--host", "127.0.0.1",
             "--port", "8000", "--max-model-len", "2048", "--no-enable-prefix-caching",
             "--gpu-memory-utilization", str(gpu_memory_utilization)],
            vllm_url + "/health", Path(tempfile.gettempdir()) / "mtq-elephant.log",
            startup_seconds=900,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(f"vLLM executable not found at {vllm_executable}. Check MTQ_VLLM_EXECUTABLE.") from exc
