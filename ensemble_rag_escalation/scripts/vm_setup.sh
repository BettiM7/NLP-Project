#!/usr/bin/env bash
# One-time environment setup ON the Workbench VM (Debian 12, micromamba image), following
# docs/google_cloud_manual.pdf step 2, plus Ollama and the project's extra packages.
#
# Copy it to the VM and run it from your SSH user (needs sudo):
#   bash vm_setup.sh            # everything
#   bash vm_setup.sh env        # only the Python env (as user jupyter)
#   bash vm_setup.sh ollama     # only Ollama
#
# Result:
#   /home/jupyter/envs/sandbox      Python 3.12 env on the persistent data disk
#   Jupyter kernel "Python 3.12 (sandbox)" for JupyterLab (which runs as user jupyter)
#   ollama systemd service on http://localhost:11434
set -euo pipefail
WHAT="${1:-all}"
ENV=/home/jupyter/envs/sandbox
MM=/opt/micromamba/bin/micromamba
FLASH_WHL="https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.7.16/flash_attn-2.8.3+cu128torch2.9-cp312-cp312-linux_x86_64.whl"

setup_env() {
  sudo -u jupyter -H env ENV="$ENV" MM="$MM" FLASH_WHL="$FLASH_WHL" bash -euo pipefail <<'EOS'
    export HF_HOME=/home/jupyter/hf_cache
    [ -x "$ENV/bin/python" ] || "$MM" create -y -p "$ENV" -c conda-forge python=3.12
    PY="$ENV/bin/python"
    "$PY" -m pip install -q --upgrade pip uv
    UV="$ENV/bin/uv pip install --python $PY"
    $UV torch==2.9.0 torchvision --index-url https://download.pytorch.org/whl/cu128
    $UV transformers accelerate datasets bitsandbytes peft trl ipykernel ipywidgets
    $UV "$FLASH_WHL" || echo "WARNING: flash-attn wheel failed (optional)"
    # project extras: API client, LangChain + Ollama, retrieval, speech
    $UV requests python-dotenv pandas matplotlib \
        langchain langchain-core langchain-community langchain-ollama wikipedia \
        sentence-transformers rank_bm25 faster-whisper soundfile
    "$PY" -m ipykernel install --user --name sandbox --display-name "Python 3.12 (sandbox)"
    grep -q HF_HOME ~/.bashrc || echo 'export HF_HOME=/home/jupyter/hf_cache' >> ~/.bashrc
    "$PY" - <<'EOP'
import torch, transformers
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0))
print("transformers", transformers.__version__)
try:
    import flash_attn; print("flash_attn", flash_attn.__version__)
except Exception as e:
    print("flash_attn not available:", e)
EOP
EOS
}

setup_ollama() {
  if ! command -v ollama >/dev/null; then
    sudo apt-get install -y -q zstd
    curl -fsSL https://ollama.com/install.sh | sh
  fi
  sudo systemctl enable --now ollama
  sleep 3
  ollama --version
  curl -s http://localhost:11434/api/version; echo
}

case "$WHAT" in
  env) setup_env ;;
  ollama) setup_ollama ;;
  all) setup_ollama; setup_env ;;
  *) echo "usage: $0 [all|env|ollama]"; exit 1 ;;
esac
echo "SETUP DONE ($WHAT)"
