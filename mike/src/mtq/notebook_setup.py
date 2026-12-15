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
                 ollama_model, prefetch_models, think, *, remote=False, source_model=None):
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
        models = {model["name"].casefold(): model["name"] for model in response.json().get("models", [])}
    except requests.RequestException:
        hint = "Check OLLAMA_BASE_URL and the Vast SSH tunnel." if remote else "Check that Ollama is running."
        raise ConnectionError(f"Could not list Ollama models. {hint}") from None

    from mtq.ollama import copy_model, pull_model

    can_pull = bootstrap_ollama or remote
    if ollama_model.casefold() not in models:
        source = source_model or ollama_model
        if source.casefold() not in models:
            if not can_pull:
                raise ValueError(f"Run 'ollama pull {source}' or choose an installed model: {list(models.values())}")
            print(f"Pulling {source} on the Ollama server...")
            pull_model(source, ollama_base_url)
            models[source.casefold()] = source
        if source_model:
            copy_model(models[source.casefold()], ollama_model, ollama_base_url)

    if can_pull and prefetch_models:
        models_to_pull = ["ministral-3:14b", "qwen3.5:9b", "gemma4:12b"]
        for model in models_to_pull:
            if model.casefold() not in models:
                print(f"Pulling {model} on the Ollama server...")
                pull_model(model, ollama_base_url)
    print(f"Selected: {ollama_model}. Thinking: {think}")


def start_chat_model(model_tag, *, think, bootstrap, source_model=None, reasoning=False,
                     prefetch=None, keep_alive="10m"):
    """Reach (or start) Ollama, make sure the model is present, and return a client and its URL.

    ``OLLAMA_BASE_URL`` selects a remote server, such as Vast.ai over an SSH tunnel; without it
    Ollama runs in this runtime. ``reasoning`` applies the 7c settings: a 2,048-token context
    and streamed output.
    """
    from mtq.ollama import OllamaClient

    endpoint = os.getenv("OLLAMA_BASE_URL")
    base_url = (endpoint or "http://127.0.0.1:11434").rstrip("/")
    if prefetch is None:
        prefetch = not endpoint and not reasoning
    if reasoning and bootstrap and not endpoint:
        os.environ.setdefault("OLLAMA_CONTEXT_LENGTH", "2048")
    setup_ollama(True, bootstrap, base_url, model_tag, prefetch, think,
                 remote=bool(endpoint), source_model=source_model)
    client = OllamaClient(model=model_tag, base_url=base_url, think=think, keep_alive=keep_alive,
                          allow_default_thinking=source_model is not None,
                          context_length=2048 if reasoning else None, stream=reasoning)
    return client, base_url


def setup_elephant(architecture_id, gpu_memory_utilization, *, base_url=None, model="baselabs/elephant-1"):
    from mtq.runtime import start_local_server

    if architecture_id not in (5, 7, "7b", "7c", 8):
        return
    if base_url:
        from mtq.vllm import VLLMClient

        VLLMClient(model, base_url=base_url).check_model(
            key_env="VLLM_API_KEY",
        )
        return base_url
    from mtq.runtime import ensure_vllm_executable

    quantized = architecture_id == "7c"
    port = "8001" if quantized else "8000"
    vllm_url = f"http://127.0.0.1:{port}"
    env_name = "mtq-vllm-bnb" if quantized else "mtq-vllm"
    vllm_executable = ensure_vllm_executable(Path(tempfile.gettempdir()) / env_name,
                                            bitsandbytes=quantized)
    quantization_args = ["--quantization", "bitsandbytes", "--max-num-seqs", "1",
                         "--enforce-eager"] if quantized else []
    try:
        start_local_server(
            [vllm_executable, "serve", model, "--host", "127.0.0.1",
             "--port", port, "--max-model-len", "2048", "--no-enable-prefix-caching",
             "--gpu-memory-utilization", str(gpu_memory_utilization), *quantization_args],
            vllm_url + "/health", Path(tempfile.gettempdir()) / "mtq-elephant.log",
            startup_seconds=900,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(f"vLLM executable not found at {vllm_executable}. Check MTQ_VLLM_EXECUTABLE.") from exc
    return vllm_url


def setup_parakeet(has_cuda, project_dir, base_url=None):
    """Connect to a Parakeet worker, or start one in this CUDA runtime, and return its client."""
    from mtq.speech import DEFAULT_PARAKEET_URL, ParakeetClient

    if not base_url:
        if not has_cuda:
            raise RuntimeError("Set PARAKEET_BASE_URL in .env to the tunnelled Parakeet worker "
                               "(see VASTAI_setup.md, section 7), or run on a CUDA runtime.")
        from mtq.runtime import ensure_parakeet_python, start_local_server

        python = ensure_parakeet_python(Path(tempfile.gettempdir()) / "mtq-parakeet")
        worker = Path(project_dir) / "src" / "mtq" / "parakeet_worker.py"
        # -I keeps src/mtq off the worker's import path; it needs only NeMo and the standard library.
        start_local_server([python, "-I", str(worker), "--port", DEFAULT_PARAKEET_URL.rsplit(":", 1)[1]],
                           DEFAULT_PARAKEET_URL + "/health",
                           Path(tempfile.gettempdir()) / "mtq-parakeet.log", startup_seconds=900)
        base_url = DEFAULT_PARAKEET_URL
    client = ParakeetClient(base_url)
    print("Parakeet worker:", client.health())
    return client
