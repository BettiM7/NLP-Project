# Elephant-1 + Ministral + Parakeet on Vast.ai (vLLM + Ollama + NeMo)

This setup runs **Elephant-1** through vLLM, **Ministral 3 14B** through Ollama and, for voice-mode questions, **Parakeet-TDT-0.6B-v2** speech-to-text through a small NeMo worker, all on the **same Vast.ai instance**, using a modified copy of Vast.ai's **original vLLM template**. There is no need to build or publish a custom Docker image.

The local notebook/project connects to the inference servers through a **single SSH session with forwarded ports** (two for text mode, three with voice mode). Neither inference API needs to be exposed publicly.

| Service | Model | Address inside Vast.ai | Address on the Mac (SSH tunnel) |
| --- | --- | --- | --- |
| vLLM | `baselabs/elephant-1`, served as `elephant-4bit` | `http://127.0.0.1:18000` | `http://127.0.0.1:18000` |
| Ollama | `ministral-3:14b` (Ministral Instruct) | `http://127.0.0.1:11434` | `http://127.0.0.1:11434` |
| Parakeet worker (voice mode) | `nvidia/parakeet-tdt-0.6b-v2` | `http://127.0.0.1:18100` | `http://127.0.0.1:18100` |

> **Important:** The notebook requires a vLLM build that supports Elephant-1's `POST /v1/systemone` endpoint. The Vast.ai `v0.32.0` image used here recognizes this endpoint, but `/v1/models` alone does **not** prove the notebook's decision API works. Run the notebook smoke test as well.

## 1. Create a custom copy of Vast.ai's vLLM template

1. In **Vast.ai → Templates**, locate the **original Vast.ai vLLM** template and create/edit a **copy**. Do not start from the generic `vllm/vllm-openai:latest` image: that image does not reproduce the original Vast.ai Instance Portal setup.
2. Keep the original Docker image used in the working setup:
   
   ```text
   vastai/vllm:v0.32.0-cuda-13.0
   ```
3. Keep **Jupyter + SSH** launch mode, the existing `PORTAL_CONFIG`, `OPEN_BUTTON_PORT`, other portal environment settings, and the template's existing published ports. Do not replace the portal configuration or expose inference ports for SSH-only use.
4. Use approximately **100 GB disk** as a starting point for the image, Hugging Face model, Ollama model, and cache. Adjust to actual storage requirements.
5. Set the following **environment variables** in the template:

   | Variable | Value |
   | --- | --- |
   | `VLLM_MODEL` | `baselabs/elephant-1` |
   | `AUTO_PARALLEL` | `false` |
   | `VLLM_ARGS` | The complete one-line value below |

   ```text
   --max-model-len 2048 --max-num-seqs 1 --no-enable-prefix-caching --quantization bitsandbytes --served-model-name elephant-4bit --kv-cache-memory=536870912 --enforce-eager --host 127.0.0.1 --port 18000
   ```

The vLLM server uses **BitsAndBytes quantization at load time**. It downloads `baselabs/elephant-1` through the normal Vast.ai/vLLM startup process. The separate GGUF download (`waseigo/elephant-1-decision-GGUF`, `elephant-1-Q4_K_M.gguf`) is **not** used by these vLLM settings.

## 2. Paste this into the template's On-start Script

This script:

- Installs the missing BitsAndBytes plugin in **the exact Python environment vLLM uses**, `/venv/main`.
- Installs Ollama if necessary, starts it locally, and pulls Ministral Instruct in the background.
- Installs NeMo for the Parakeet worker in its own environment, `/workspace/parakeet-venv`, and starts the worker after vLLM is up if `/workspace/parakeet_worker.py` is present (see [section 7](#7-parakeet-speech-to-text-for-voice-mode)).
- Hands control back to Vast.ai's original `entrypoint.sh`, preserving its vLLM, portal, and Jupyter startup behavior.

```bash

set -eo pipefail

mkdir -p /workspace/ollama /var/log/portal

echo "Configuring BitsAndBytes installation..."

cat > /usr/local/bin/ensure-vllm-bnb.sh <<'BASH'
#!/bin/bash
set -eo pipefail

exec > >(tee -a /var/log/portal/bnb-install.log) 2>&1

echo "Checking BitsAndBytes dependencies..."

uv pip install \
  --python /venv/main/bin/python \
  --no-deps \
  "vllm-bnb-plugin==0.0.3" \
  "bitsandbytes>=0.48.1"

/venv/main/bin/python - <<'PY'
from vllm.plugins import load_general_plugins

load_general_plugins()

from vllm.model_executor.layers.quantization import QUANTIZATION_METHODS

if "bitsandbytes" not in QUANTIZATION_METHODS:
    raise RuntimeError("BitsAndBytes registration failed")

print("SUCCESS: BitsAndBytes registered with vLLM")
PY
BASH

chmod +x /usr/local/bin/ensure-vllm-bnb.sh

# Install the plugin immediately before vLLM launches,
# after Vast.ai environment initialization and provisioning.
VLLM_SCRIPT=/opt/supervisor-scripts/vllm.sh

if ! grep -q '/usr/local/bin/ensure-vllm-bnb.sh' "$VLLM_SCRIPT"; then
    grep -q '^# Launch vllm' "$VLLM_SCRIPT"

    cp "$VLLM_SCRIPT" "${VLLM_SCRIPT}.bak"

    sed -i '/^# Launch vllm/i /usr/local/bin/ensure-vllm-bnb.sh || exit 1' \
        "$VLLM_SCRIPT"
fi

echo "Installing Ollama if missing..."

if ! command -v ollama >/dev/null 2>&1; then
    apt-get update
    apt-get install -y curl ca-certificates zstd
    curl -fsSL https://ollama.com/install.sh | sh
fi

export OLLAMA_HOST=127.0.0.1:11434
export OLLAMA_MODELS=/workspace/ollama
export OLLAMA_NO_CLOUD=1
# Keep Ministral loaded between sparse cascade requests.
export OLLAMA_KEEP_ALIVE=10m
export OLLAMA_CONTEXT_LENGTH=2048
export OLLAMA_MAX_LOADED_MODELS=1

if ! curl -fsS http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
    echo "Starting Ollama..."
    nohup ollama serve > /workspace/ollama.log 2>&1 < /dev/null &
fi

(
    for i in $(seq 1 90); do
        if curl -fsS http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
            echo "Pulling Ministral Instruct..."
            ollama pull ministral-3:14b
            echo "Ministral Instruct is ready."
            exit 0
        fi
        sleep 2
    done

    echo "ERROR: Ollama did not become ready."
    exit 1
) > /workspace/ollama-pull.log 2>&1 < /dev/null &

echo "Preparing the Parakeet speech-to-text worker in the background..."

(
    export HF_HOME=/workspace/hf
    # A separate environment keeps NeMo's PyTorch away from vLLM's /venv/main.
    if [ ! -f /workspace/parakeet-venv/.mtq-parakeet-ready ]; then
        apt-get install -y libsndfile1 ffmpeg || true
        uv venv --python 3.12 /workspace/parakeet-venv
        uv pip install --python /workspace/parakeet-venv/bin/python \
            --torch-backend=auto "nemo_toolkit[asr]>=2.4,<3"
        touch /workspace/parakeet-venv/.mtq-parakeet-ready
    fi
    # Load Parakeet only after vLLM has reserved its memory.
    for i in $(seq 1 450); do
        curl -fsS http://127.0.0.1:18000/v1/models >/dev/null 2>&1 && break
        sleep 2
    done
    if [ -f /workspace/parakeet_worker.py ] && \
            ! curl -fsS http://127.0.0.1:18100/health >/dev/null 2>&1; then
        exec /workspace/parakeet-venv/bin/python -I /workspace/parakeet_worker.py --port 18100
    fi
    echo "Copy parakeet_worker.py to /workspace and start it (VASTAI_setup.md, section 7)."
) > /workspace/parakeet.log 2>&1 < /dev/null &

echo "Starting original Vast.ai services and vLLM..."
exec entrypoint.sh
```

**Why `/venv/main` matters:** Using plain `python -m pip install` in the On-start Script previously left the vLLM environment without its plugin, resulting in `Unknown quantization method: bitsandbytes`. The `uv pip install --python /venv/main/bin/python` command fixed this on the running instance.

The startup script gives newly launched Ollama servers a 10-minute idle timeout. If the script finds a running daemon, that process keeps its original environment. The notebook sends `keep_alive="10m"` on each generation request, so it can use the longer timeout with an existing daemon. Use `ollama ps` on the Vast instance to check residency and expiry.

**Startup behavior:** vLLM can begin its own model loading while Ollama is downloading Ministral. The presence of the portal does not mean that both inference APIs are ready. The Ollama download progress appears in `/workspace/ollama-pull.log`.

## 3. Launch and check the Vast.ai instance

Create an instance from the modified template. Use the **SSH command supplied by that instance's Connect dialog**; SSH host and port may change when the instance is replaced.

Once connected to the **Vast.ai SSH terminal**, check:

```bash
supervisorctl status vllm
curl -fsS http://127.0.0.1:18000/v1/models
curl -fsS http://127.0.0.1:11434/api/tags
ollama list
ollama ps
```

The vLLM response should eventually list `elephant-4bit`. After the pull finishes, `ollama list` should include `ministral-3:14b`. `ollama ps` lists models currently loaded for inference. The startup script allows one resident Ollama model at a time.

For progress and startup failures:

```bash
tail -n 80 /var/log/portal/vllm.log
tail -n 80 /workspace/ollama.log
tail -n 80 /workspace/ollama-pull.log
```

If the vLLM process says `RUNNING` but the port isn't listening, the server may still be downloading or loading weights. Check the newest log lines before restarting it.

## 4. Forward the inference ports to your Mac using one SSH command

The key used in the working setup is `~/.ssh/id_vastai`. With the **example instance connection details from this setup**, run this on the **Mac**, not inside Vast.ai:

```bash
ssh -N -o ExitOnForwardFailure=yes \
  -i ~/.ssh/id_vastai \
  -p 14237 \
  -L 127.0.0.1:18000:127.0.0.1:18000 \
  -L 127.0.0.1:11434:127.0.0.1:11434 \
  -L 127.0.0.1:18100:127.0.0.1:18100 \
  root@ssh7.vast.ai
```

Replace `14237` and `ssh7.vast.ai` with the current instance's SSH port and host whenever they change. The SSH command uses only the **inference ports** (the `18100` line is the Parakeet worker for voice mode; it is harmless when the worker is not running); there is no need to forward Jupyter (`8080`) or the Instance Portal (`1111`).

Leave this terminal open. With `-N`, a blank terminal after successful authentication is expected: it means the forwarding session is running.

Open a **second Mac terminal** and test them:

```bash
curl -fsS http://127.0.0.1:18000/v1/models
curl -fsS http://127.0.0.1:11434/api/tags
curl -fsS http://127.0.0.1:18100/health   # voice mode only
```

If SSH responds `Permission denied (publickey)`, check that `id_vastai.pub` is registered and attached to the running Vast.ai instance. Never upload or share the **private** key `id_vastai`.

## 5. Configure the local notebook/project

In the **Mac project's** `.env` file:

```dotenv
VLLM_BASE_URL=http://127.0.0.1:18000
OLLAMA_BASE_URL=http://127.0.0.1:11434
PARAKEET_BASE_URL=http://127.0.0.1:18100
```

This README deliberately sets `VLLM_BASE_URL` **without** `/v1`, preserving the existing notebook convention where the caller appends paths such as `/v1/systemone`. For clients using an OpenAI SDK with `base_url`, use `http://127.0.0.1:18000/v1` instead.

The direct local SSH-forwarded vLLM endpoint does not require `VLLM_API_KEY` unless you specifically configured vLLM with API-key authentication. If the local client demands a nonempty value despite the server being unauthenticated, use an arbitrary placeholder; it is not a real credential. **Do not use the Vast.ai portal token as an automatically assumed vLLM API key.**

Restart the notebook kernel after changing `.env`. For the live quiz configuration, set `ARCHITECTURE_ID = "7b"` in section 3 and `MODEL_INDEX = 1` in section 4 of `main.ipynb`. Section 5 checks the inference backends. See the [native-thinking experiment notes](REASONING_FINDINGS.md) for the timing results and optional offline setup.

## 6. GPU memory and monitoring

A model can occupy VRAM while GPU utilization reports `0%` when idle. In Docker, `nvidia-smi` may also omit the process list even though VRAM is allocated.

On the Vast.ai SSH terminal, use this `watch` command to refresh the key metrics every second:

```bash
watch -n 1 'nvidia-smi --query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu --format=csv'
```

Press `Ctrl+C` to stop. For process/service checks:

```bash
supervisorctl status vllm
ollama ps
ps aux | grep -E 'vllm|ollama|python' | grep -v grep
```

**Tested RTX 3090 (24 GB VRAM):** With the configuration documented here, an RTX 3090 can accommodate **both `elephant-4bit` (vLLM) and `ministral-3:14b` (Ollama)**, with approximately **4 GB of VRAM remaining free** in the observed setup. This is a useful practical baseline, not a guaranteed free-memory amount: VRAM use can change with model loading state, context length, KV cache, and concurrent requests. Verify both models are actually loaded and monitor free VRAM under your own workload; simply downloading both models does not place them in GPU memory.

For the assignment, use one GPU with at most 24 GB, such as the NVIDIA L4. Check `ollama ps` and `nvidia-smi` after section 5 to verify model residency and memory use on the selected instance.


## 7. Parakeet speech-to-text for voice mode

Voice-mode questions arrive as five WAV recordings (question and four options, about 20 s of speech in total) with a 60 s deadline. Section 9 of `main.ipynb` downloads them, sends them in one batch to the Parakeet worker and passes the transcripts to the selected architecture. The worker is `src/mtq/parakeet_worker.py`: a standard-library HTTP server that keeps `nvidia/parakeet-tdt-0.6b-v2` loaded through NeMo. It runs in its own environment, `/workspace/parakeet-venv`, so NeMo's PyTorch cannot change vLLM's.

The On-start Script in section 2 installs the environment and starts the worker when the file is present. On a **new instance** the file is not there yet, so copy it once and start the worker by hand.

1. On the **Mac**, from the project directory, copy the worker (use the instance's SSH port and host, as in section 4):

   ```bash
   scp -P 14237 -i ~/.ssh/id_vastai src/mtq/parakeet_worker.py root@ssh7.vast.ai:/workspace/parakeet_worker.py
   ```

2. On the **Vast.ai SSH terminal**, wait for the On-start installation to finish. `tail` shows `Copy parakeet_worker.py ...` when it is done. For an instance created before this section existed, run the installation yourself:

   ```bash
   tail -n 20 /workspace/parakeet.log
   ```

   ```bash
   apt-get install -y libsndfile1 ffmpeg
   uv venv --python 3.12 /workspace/parakeet-venv
   uv pip install --python /workspace/parakeet-venv/bin/python --torch-backend=auto "nemo_toolkit[asr]>=2.4,<3"
   touch /workspace/parakeet-venv/.mtq-parakeet-ready
   ```

3. Start the worker after vLLM and Ministral are loaded (run the notebook's section 5 smoke test first). The first start downloads the model (about 2.5 GB) to `/workspace/hf`:

   ```bash
   HF_HOME=/workspace/hf nohup /workspace/parakeet-venv/bin/python -I /workspace/parakeet_worker.py --port 18100 > /workspace/parakeet.log 2>&1 < /dev/null &
   ```

   ```bash
   tail -f /workspace/parakeet.log
   ```

   Wait for `Serving on http://127.0.0.1:18100`, then press `Ctrl+C` and check:

   ```bash
   curl -fsS http://127.0.0.1:18100/health
   ```

   `-I` keeps the script's directory and `PYTHON*` variables off the import path; the worker needs only NeMo and the standard library. After a restart of the same instance, the On-start Script starts it again from `/workspace`.

4. Forward port `18100` (section 4) and set `PARAKEET_BASE_URL` in the Mac's `.env` (section 5). Restart the kernel, then set `RUN_LIVE_VOICE = True` in section 9 of the notebook when ready to play.

**Memory:** the worker loads the model on the CPU and moves it to the GPU with the encoder, nearly all of the weights, in **bfloat16**; the preprocessor, decoder and joint network stay in float32. If the bfloat16 warmup fails it switches the encoder to float32 and logs the fallback. CUDA-graph decoding is off, because graphs keep pointers to the old weights after such a switch. After any CUDA error, `/health` answers `503` with `"status": "cuda_error"`: stop and start the worker. `/health` reports the effective `dtype`, `batch_size` and `peak_vram_mb`. It transcribes the five files one at a time (`--batch-size 1`), chunks the subsampling convolution and empties PyTorch's cache after each request: a batch of five pads every file to the longest recording, and on the tested RTX 3090 that padding ran out of memory on a long `university_knowledge` question (about 900 MiB requested with under 800 MiB free). It should fit in the ~4 GB left by Elephant and Ministral, but check with `nvidia-smi` and confirm that `ollama ps` still shows Ministral at `100% GPU`: if Ollama has to reload Ministral after Parakeet takes memory, it may move layers to the CPU and slow every text answer. If memory is too tight, run the worker on the CPU instead. It is slower but needs no VRAM:

```bash
HF_HOME=/workspace/hf nohup /workspace/parakeet-venv/bin/python -I /workspace/parakeet_worker.py --port 18100 --device cpu > /workspace/parakeet.log 2>&1 < /dev/null &
```

To stop the worker:

```bash
pkill -f parakeet_worker.py
```

**Copying updates:** repeat step 1 after any change to `src/mtq/parakeet_worker.py`, then stop and start the worker.

## 8. Security notes

- Keep all inference services, including the Parakeet worker, bound to `127.0.0.1` on Vast.ai, and forward them only to `127.0.0.1` on the Mac.
- The SSH tunnel provides an encrypted transport, with no need to publish the Ollama or raw vLLM ports.
- The original Vast.ai Instance Portal has its **own** authentication; it is separate from raw local forwarding to vLLM.
- Save your changes to the **template**; editing only a running instance does not guarantee future rented instances will get the same dependency fix.

## References

- [vLLM BitsAndBytes plugin](https://github.com/vllm-project/vllm-bnb-plugin)
- [Parakeet-TDT-0.6B-v2 model card](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2)
- [vLLM 0.32.0 release notes (`/v1/systemone`)](https://github.com/vllm-project/vllm/releases)
- [Vast.ai example of forwarding an Ollama port over SSH](https://vast.ai/article/build-agent-on-vast-ai-less-than-100-lines-python)
