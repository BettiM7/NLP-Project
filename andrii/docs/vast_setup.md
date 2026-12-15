# vast.ai: rented GPU used only as an Ollama server

We rent a single GPU on vast.ai for development while GCP has no GPU capacity. The instance runs
**only Ollama**. The play loop, quiz credentials and data stay on the laptop, which reaches Ollama
through an SSH tunnel. Everything goes through [scripts/vast.py](../scripts/vast.py).

Requirements: `VAST_API_KEY` in `.env` (vast.ai → Account → API Keys) and prepaid credit. The SSH key
`~/.ssh/vast_mtq` is created on first use.

## From zero to a working model (about 3 minutes)

```bash
python scripts/vast.py offers          # best matching offers, nothing rented
python scripts/vast.py up              # picks the best offer, asks [y/N], rents, waits, pulls qwen3:8b, warms up
python scripts/vast.py tunnel          # keep this open: Ollama is now http://localhost:11434 (reconnects by itself if the host resets SSH)
```

`up` performs these steps:
1. **Picks an offer:** one 24 GB GPU (RTX 3090 / 3090 Ti / A5000 / L4), reliability ≥ 0.98, ≥ 24 GB RAM,
   ≥ 300 Mbit/s, CUDA ≥ 12.4, ≤ `--max-price` (default 0.35 $/h). European and verified hosts come
   first, then the cheapest.
2. **Rents it** with the `ollama/ollama` image, a 40 GB disk (`--disk`) and Ollama bound to
   127.0.0.1 only. There's no public port.
3. **Attaches the SSH key** and waits until SSH works (about 1.5–2.5 minutes).
4. **Prepares the model:** pulls `--models` (default `qwen3:8b`, about 30 s), then sends one warm-up
   request. The first generation on a fresh host compiles GPU kernels (10–60 s); this way the play
   loop never waits for it.
5. **Saves the instance** (id, IP, SSH port) to `data/vast_instance.json`. `tunnel`, `ssh`, `stop` and
   `destroy` use this file.

Useful variants:

```bash
python scripts/vast.py up --models qwen3:8b qwen3:14b     # several models (40 GB disk fits 2-3 Q4 models)
python scripts/vast.py up --machine 150100                # a specific machine from `offers`
python scripts/vast.py up --attach 62209614               # adopt an already rented instance (resume)
python scripts/vast.py ssh "ollama list"                  # run a command on the instance
python scripts/vast.py setup --models gemma3:12b          # pull more models on the current instance
python scripts/vast.py status                             # credit + instances (* = current)
```

## Stopping and cleaning up

| Command | Effect | Cost while in that state |
|---|---|---|
| `stop` | GPU released, disk and models kept | only the disk, a few cents/day |
| `start` | asks for the same GPU back | **can wait indefinitely** if someone else rents it. Then `destroy` + `up` |
| `destroy` | everything deleted | nothing |

Because `start` can hang, **`destroy` + `up` is usually the faster way back**. A new instance is ready
in about 3 minutes.

## Gotchas we hit
- **Offer ids aren't stable:** vast.ai re-lists the same machine under new offer ids. Rent within the
  same call (`up`), or use `--machine`.
- **The vast.ai API rate-limits bursts** (HTTP 429, "3 requests"). `vast.py` waits and retries.
- **The first model call** after a fresh rent takes 10–60 s, so `up` warms the model up.
- **Same `num_ctx` everywhere** (8192). Otherwise Ollama reloads the model, which costs about 4 s.

## Policy
- **Credentials:** never put quiz credentials on the instance, because it's a third-party host.
  Only Ollama runs there.
- **Fairness:** a 3090 is faster than the reference L4. Use it for development. For the final
  Competition run, use an L4.
