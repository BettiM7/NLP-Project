# Elephant-1 + Ministral on Vast.ai (vLLM + Ollama)

This setup runs **Elephant-1** through vLLM and **Ministral 3 14B** through Ollama on the **same Vast.ai instance**, using a modified copy of Vast.ai's **original vLLM template**. There is no need to build or publish a custom Docker image.

The local notebook/project connects to both inference servers through a **single SSH session with two forwarded ports**. Neither inference API needs to be exposed publicly.

| Service | Model | Address inside Vast.ai | Address on the Mac (SSH tunnel) |
| --- | --- | --- | --- |
| vLLM | `baselabs/elephant-1`, served as `elephant-4bit` | `http://127.0.0.1:18000` | `http://127.0.0.1:18000` |
| Ollama | `ministral-3:14b` | `http://127.0.0.1:11434` | `http://127.0.0.1:11434` |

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
   --max-model-len 2048 --max-num-seqs 1 --no-enable-prefix-caching --quantization bitsandbytes --served-model-name elephant-4bit --gpu-memory-utilization 0.50 --enforce-eager --host 127.0.0.1 --port 18000
   ```

The vLLM server uses **BitsAndBytes quantization at load time**. It downloads `baselabs/elephant-1` through the normal Vast.ai/vLLM startup process. The separate GGUF download (`waseigo/elephant-1-decision-GGUF`, `elephant-1-Q4_K_M.gguf`) is **not** used by these vLLM settings.

## 2. Paste this into the template's On-start Script

This script:

- Installs the missing BitsAndBytes plugin in **the exact Python environment vLLM uses**, `/venv/main`.
- Installs Ollama if necessary, starts it locally, and pulls `ministral-3:14b` in the background.
- Hands control back to Vast.ai's original `entrypoint.sh`, preserving its vLLM, portal, and Jupyter startup behavior.

```bash
set -eo pipefail

mkdir -p /workspace/ollama /var/log/portal

echo "Installing BitsAndBytes dependencies in /venv/main..."
uv pip install \
  --python /venv/main/bin/python \
  --no-deps \
  "vllm-bnb-plugin==0.0.3" \
  "bitsandbytes>=0.48.1"

echo "Installing Ollama if missing..."
if ! command -v ollama >/dev/null 2>&1; then
  apt-get update
  apt-get install -y curl ca-certificates zstd
  curl -fsSL https://ollama.com/install.sh | sh
fi

export OLLAMA_HOST=127.0.0.1:11434
export OLLAMA_MODELS=/workspace/ollama
export OLLAMA_NO_CLOUD=1
export OLLAMA_KEEP_ALIVE=30s
export OLLAMA_CONTEXT_LENGTH=2048
export OLLAMA_MAX_LOADED_MODELS=1

if ! curl -fsS http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
  echo "Starting Ollama..."
  nohup ollama serve > /workspace/ollama.log 2>&1 < /dev/null &
fi

(
  for i in $(seq 1 90); do
    if curl -fsS http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
      echo "Pulling ministral-3:14b..."
      ollama pull ministral-3:14b
      echo "Ministral download complete."
      exit 0
    fi
    sleep 2
  done

  echo "ERROR: Ollama did not become ready."
  exit 1
) > /workspace/ollama-pull.log 2>&1 < /dev/null &

echo "Starting original Vast.ai services and vLLM..."
exec entrypoint.sh
```

**Why `/venv/main` matters:** Using plain `python -m pip install` in the On-start Script previously left the vLLM environment without its plugin, resulting in `Unknown quantization method: bitsandbytes`. The `uv pip install --python /venv/main/bin/python` command fixed this on the running instance.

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

The vLLM response should eventually list `elephant-4bit`. Ollama's `/api/tags` and `ollama list` should list `ministral-3:14b` **after the pull finishes**. `ollama ps` only lists models currently loaded for inference; an empty result is not a failed download.

For progress and startup failures:

```bash
tail -n 80 /var/log/portal/vllm.log
tail -n 80 /workspace/ollama.log
tail -n 80 /workspace/ollama-pull.log
```

If the vLLM process says `RUNNING` but the port isn't listening, the server may still be downloading or loading weights. Check the newest log lines before restarting it.

## 4. Forward both ports to your Mac using one SSH command

The key used in the working setup is `~/.ssh/id_vastai`. With the **example instance connection details from this setup**, run this on the **Mac**, not inside Vast.ai:

```bash
ssh -N -o ExitOnForwardFailure=yes \
  -i ~/.ssh/id_vastai \
  -p 14237 \
  -L 127.0.0.1:18000:127.0.0.1:18000 \
  -L 127.0.0.1:11434:127.0.0.1:11434 \
  root@ssh7.vast.ai
```

Replace `14237` and `ssh7.vast.ai` with the current instance's SSH port and host whenever they change. The SSH command uses only the **two inference ports**; there is no need to forward Jupyter (`8080`) or the Instance Portal (`1111`).

Leave this terminal open. With `-N`, a blank terminal after successful authentication is expected: it means the forwarding session is running.

Open a **second Mac terminal** and test both:

```bash
curl -fsS http://127.0.0.1:18000/v1/models
curl -fsS http://127.0.0.1:11434/api/tags
```

If SSH responds `Permission denied (publickey)`, check that `id_vastai.pub` is registered and attached to the running Vast.ai instance. Never upload or share the **private** key `id_vastai`.

## 5. Configure the local notebook/project

In the **Mac project's** `.env` file:

```dotenv
VLLM_BASE_URL=http://127.0.0.1:18000
OLLAMA_BASE_URL=http://127.0.0.1:11434
```

This README deliberately sets `VLLM_BASE_URL` **without** `/v1`, preserving the existing notebook convention where the caller appends paths such as `/v1/systemone`. For clients using an OpenAI SDK with `base_url`, use `http://127.0.0.1:18000/v1` instead.

The direct local SSH-forwarded vLLM endpoint does not require `VLLM_API_KEY` unless you specifically configured vLLM with API-key authentication. If the local client demands a nonempty value despite the server being unauthenticated, use an arbitrary placeholder; it is not a real credential. **Do not use the Vast.ai portal token as an automatically assumed vLLM API key.**

Restart the notebook kernel after changing `.env`, then run the setup and the `/v1/systemone` smoke test in `main.ipynb`. For the Ministral fallback, use **architecture 7**, or **architecture 5** with `ELEPHANT_CASCADE` enabled, as configured by the notebook.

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


## 8. Security notes

- Keep both inference services bound to `127.0.0.1` on Vast.ai, and forward them only to `127.0.0.1` on the Mac.
- The SSH tunnel provides an encrypted transport, with no need to publish the Ollama or raw vLLM ports.
- The original Vast.ai Instance Portal has its **own** authentication; it is separate from raw local forwarding to vLLM.
- Save your changes to the **template**; editing only a running instance does not guarantee future rented instances will get the same dependency fix.

## References

- [vLLM BitsAndBytes plugin](https://github.com/vllm-project/vllm-bnb-plugin)
- [vLLM 0.32.0 release notes (`/v1/systemone`)](https://github.com/vllm-project/vllm/releases)
- [Vast.ai example of forwarding an Ollama port over SSH](https://vast.ai/article/build-agent-on-vast-ai-less-than-100-lines-python)
