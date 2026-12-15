"""vast.ai GPU as a remote Ollama server: rent, set up, tunnel, stop, in one script.

Needs VAST_API_KEY in .env (never printed). Uses the SSH key ~/.ssh/vast_mtq (created if missing).
The instance runs the official `ollama/ollama` image; Ollama listens on 127.0.0.1 inside the container
and is reached only through an SSH tunnel (no public port).

    python scripts/vast.py status                      # credit + my instances
    python scripts/vast.py offers                      # best matching offers (nothing rented)
    python scripts/vast.py up                          # pick best offer, ask, rent, wait, pull models
    python scripts/vast.py up --yes --models qwen3:8b qwen3:14b
    python scripts/vast.py up --machine 12345           # a specific machine from `offers`
    python scripts/vast.py tunnel                      # localhost:11434 -> Ollama, :11500 -> ASR (keep open)
    python scripts/vast.py asr                         # install + start the Whisper server (scripts/asr_server.py)
    python scripts/vast.py ssh "ollama list"           # run a command on the instance
    python scripts/vast.py stop | start | destroy      # current instance (or pass --id)

Offer filter (defaults): one RTX 3090/4090-class 24 GB GPU, reliability >= 0.98, >= 24 GB RAM,
>= 300 Mbit/s down, CUDA >= 12.4, price <= --max-price; European hosts first, then cheapest.
The current instance (id, IP, SSH port) is saved in data/vast_instance.json.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mtq.config import DATA_DIR, load_env  # noqa: E402

API = "https://console.vast.ai/api/v0"
STATE = DATA_DIR / "vast_instance.json"
KEY = Path(os.path.expanduser("~/.ssh/vast_mtq"))
IMAGE = "ollama/ollama:latest"
# Flash attention + 8-bit KV cache: with Ollama 0.40.22 the 3-model ensemble no longer fits in 24 GB with an f16
# KV cache (gemma4 takes ~10 GB) and Ollama silently moved qwen3.5 to the CPU (4 tok/s, math expert timed out).
# With these two settings all three stay loaded (qwen3.5 fully on the GPU, ~99 tok/s).
ONSTART = ("export OLLAMA_KEEP_ALIVE=2h OLLAMA_HOST=127.0.0.1:11434 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0; "
           "nohup ollama serve > /root/ollama.log 2>&1 &")
EU = {"AT", "BE", "BG", "CH", "CZ", "DE", "DK", "EE", "ES", "FI", "FR", "GB", "GR", "HR", "HU", "IE", "IT", "LT",
      "LU", "LV", "NL", "NO", "PL", "PT", "RO", "SE", "SI", "SK"}


# -- API helpers ---------------------------------------------------------------------------------
def session() -> requests.Session:
    load_env()
    key = os.environ.get("VAST_API_KEY", "").strip()
    if not key:
        sys.exit("VAST_API_KEY missing: add it to .env")
    s = requests.Session()
    s.headers["Authorization"] = f"Bearer {key}"
    return s


def call(s: requests.Session, method: str, path: str, **kw) -> dict:
    for _ in range(6):  # vast.ai allows only a few API requests per second: wait and retry on 429
        r = s.request(method, API + path, timeout=30, **kw)
        try:
            body = r.json()
        except ValueError:
            body = {"text": r.text[:500]}
        if r.status_code != 429:
            break
        time.sleep(float(body.get("retry_after") or r.headers.get("Retry-After") or 10) + 1)
    if not r.ok:
        sys.exit(f"vast.ai HTTP {r.status_code}: {json.dumps(body)[:500]}")
    return body


def country(o: dict) -> str:
    return (o.get("geolocation") or "").split(",")[-1].strip()


def find_offers(gpus: list[str], max_price: float, disk: float, limit: int = 10) -> list[dict]:
    q = {"num_gpus": {"eq": 1}, "gpu_name": {"in": gpus}, "rentable": {"eq": True}, "rented": {"eq": False},
         "reliability2": {"gte": 0.98}, "cpu_ram": {"gte": 24000}, "inet_down": {"gte": 300},
         "disk_space": {"gte": disk + 10}, "cuda_max_good": {"gte": 12.4}, "dph_total": {"lte": max_price},
         "type": "on-demand", "order": [["dph_total", "asc"]], "limit": 300}
    offers = requests.get(API + "/bundles/", params={"q": json.dumps(q)}, timeout=30).json().get("offers", [])
    offers.sort(key=lambda o: (country(o) not in EU, o.get("verification") != "verified", o["dph_total"]))
    return offers[:limit]


def show_offer(o: dict) -> str:
    return (f"machine {o.get('machine_id'):>6}  {o['gpu_name']:<10} {o['dph_total']:.3f} $/h  rel {o.get('reliability2', 0):.3f}  "
            f"{'verified' if o.get('verification') == 'verified' else 'unverified':<10}  "
            f"RAM {o['cpu_ram'] / 1024:.0f}G  net {o['inet_down']:.0f}/{o['inet_up']:.0f}  {o.get('geolocation')}")


def instance(s: requests.Session, iid: int) -> dict | None:
    for i in call(s, "GET", "/instances/", params={"owner": "me"}).get("instances", []):
        if i["id"] == iid:
            return i
    return None


def ssh_target(inst: dict) -> tuple[str, int] | None:
    """Direct SSH (public IP + mapped port 22) when available."""
    ports = (inst.get("ports") or {}).get("22/tcp") or []
    if inst.get("public_ipaddr") and ports:
        return inst["public_ipaddr"].strip(), int(ports[0]["HostPort"])
    return None


def ssh_cmd(host: str, port: int, *extra: str) -> list[str]:
    return ["ssh", "-i", str(KEY), "-p", str(port), "-o", "StrictHostKeyChecking=accept-new",
            "-o", "ConnectTimeout=15", "-o", "BatchMode=yes", "-o", "LogLevel=ERROR", *extra, f"root@{host}"]


def remote(host: str, port: int, command: str, timeout: float = 600) -> subprocess.CompletedProcess:
    return subprocess.run(ssh_cmd(host, port) + [command], capture_output=True, text=True, timeout=timeout,
                          encoding="utf-8", errors="replace")


def load_state() -> dict:
    if not STATE.exists():
        sys.exit("no current instance (data/vast_instance.json); run `up` first or pass --id")
    return json.loads(STATE.read_text(encoding="utf-8"))


def ensure_key() -> str:
    if not KEY.exists():
        KEY.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-f", str(KEY), "-N", "", "-C", "mtq-vast"], check=True)
    return KEY.with_suffix(".pub").read_text().strip()


# -- commands ------------------------------------------------------------------------------------
def cmd_up(s: requests.Session, a: argparse.Namespace) -> None:
    pub = ensure_key()
    if a.attach:  # instance already rented (e.g. an earlier `up` was interrupted): just wait + set up
        inst = instance(s, a.attach) or sys.exit(f"instance {a.attach} not found")
        o = {"gpu_name": inst.get("gpu_name"), "dph_total": inst.get("dph_total"), "geolocation": inst.get("geolocation")}
        call(s, "POST", f"/instances/{a.attach}/ssh/", json={"ssh_key": pub})
        return wait_and_setup(s, a.attach, o, a)
    if a.machine:
        # offer ids change between listings; machine ids are stable. Same filters as `offers`.
        offers = [o for o in find_offers(a.gpus, a.max_price, a.disk, 300) if o.get("machine_id") == a.machine]
        if not offers:
            sys.exit(f"machine {a.machine} has no matching offer right now")
    else:
        offers = find_offers(a.gpus, a.max_price, a.disk)
        if not offers:
            sys.exit("no offer matches; try --max-price higher or other --gpus")
    o = offers[0]
    print("selected offer:\n " + show_offer(o) + f"\n disk {a.disk:.0f} GB, image {IMAGE}")
    if not a.yes and input("Rent it? [y/N] ").strip().lower() != "y":
        sys.exit("not rented")

    res = call(s, "PUT", f"/asks/{o['id']}/", json={"client_id": "me", "image": IMAGE, "disk": a.disk,
                                                     "label": "mtq-ollama", "onstart": ONSTART,
                                                     "runtype": "ssh_direc ssh_proxy", "env": {}})
    iid = int(res["new_contract"])
    print(f"rented: instance {iid}  (if anything below fails: `up --attach {iid}` resumes, `destroy --id {iid}` cancels)")
    call(s, "POST", f"/instances/{iid}/ssh/", json={"ssh_key": pub})
    wait_and_setup(s, iid, o, a)


def wait_and_setup(s: requests.Session, iid: int, o: dict, a: argparse.Namespace) -> None:
    t0 = time.monotonic()
    target = None
    while time.monotonic() - t0 < a.wait:
        inst = instance(s, iid) or {}
        status = inst.get("actual_status")
        target = ssh_target(inst) if status == "running" else None
        print(f"  {time.monotonic() - t0:5.0f}s  status={status}  {inst.get('status_msg') or ''}"[:120])
        if target and remote(*target, "echo ok", timeout=30).stdout.strip() == "ok":
            break
        target = None
        time.sleep(15)
    if not target:
        sys.exit(f"instance {iid} not reachable after {a.wait}s; check `status`, or `destroy --id {iid}`")
    host, port = target
    state = {"id": iid, "host": host, "port": port, "gpu": o["gpu_name"], "dph_total": o["dph_total"],
             "geolocation": o.get("geolocation"), "disk": a.disk, "rented_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(state, indent=2), encoding="utf-8")
    print(f"ssh ok: root@{host} -p {port} (saved in {STATE.relative_to(ROOT).as_posix()})")
    setup(host, port, a.models)


def setup(host: str, port: int, models: list[str]) -> None:
    """Make sure Ollama runs, then pull the models."""
    r = remote(host, port, "curl -s -m 5 localhost:11434/api/version || (" + ONSTART + " sleep 3; curl -s -m 5 localhost:11434/api/version)")
    print("ollama:", r.stdout.strip() or r.stderr.strip())
    gpu = remote(host, port, "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
    print("gpu:", gpu.stdout.strip())
    for m in models:
        t = time.monotonic()
        r = remote(host, port, f"ollama pull {m} 2>&1 | tail -1", timeout=1800)
        print(f"pull {m}: {r.stdout.strip()[-80:]} ({time.monotonic() - t:.0f}s)")
    print(remote(host, port, "ollama list").stdout.strip())
    # The first generation on a fresh host compiles GPU kernels (10-60 s). Do it now, with the same
    # num_ctx as the system (8192), so the model is loaded exactly as the play loop will use it.
    for m in models[:1]:
        body = json.dumps({"model": m, "messages": [{"role": "user", "content": "Say OK."}], "stream": False,
                           "think": False, "keep_alive": "2h", "options": {"num_predict": 2, "num_ctx": 8192}})
        t = time.monotonic()
        r = remote(host, port, f"curl -s -m 600 localhost:11434/api/chat -d '{body}' > /dev/null && echo warm", timeout=650)
        print(f"warm-up {m}: {r.stdout.strip() or r.stderr.strip()} ({time.monotonic() - t:.0f}s)")
        speed = decode_speed(host, port, m)
        if speed is not None:
            ok = speed >= MIN_TOKS
            print(f"decode speed {m}: {speed:.0f} tok/s " + ("(ok)" if ok else
                  f"-> SLOW host (expected >= {MIN_TOKS} for an 8B Q4 on a 3090-class GPU). "
                  "Consider `destroy` + `up` for another machine."))


MIN_TOKS = 60  # qwen3:8b Q4 decode on a healthy RTX 3090: ~80-120 tok/s; a bad host gave 30


def decode_speed(host: str, port: int, model: str) -> float | None:
    """Server-side decode tokens/s for 200 tokens: hosts with the same GPU differ by 3x (power, PCIe, sharing)."""
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": "Count from 1 to 200."}],
                       "stream": False, "think": False, "options": {"num_predict": 200, "num_ctx": 8192, "temperature": 0}})
    r = remote(host, port, f"curl -s -m 120 localhost:11434/api/chat -d '{body}'", timeout=150)
    try:
        d = json.loads(r.stdout)
        return d["eval_count"] / (d["eval_duration"] / 1e9)
    except (ValueError, KeyError, ZeroDivisionError):
        return None
    print("\nnext: python scripts/vast.py tunnel   (keep it open; Ollama is then at http://localhost:11434)")


def cmd_tunnel(a: argparse.Namespace) -> None:
    st = load_state()
    print(f"tunnel localhost:{a.local_port} -> instance {st['id']} Ollama, localhost:{a.asr_port} -> ASR (Ctrl+C to close)")
    cmd = ssh_cmd(st["host"], st["port"], "-N", "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=15",
                  "-o", "ServerAliveCountMax=3", "-L", f"{a.local_port}:127.0.0.1:11434",
                  "-L", f"{a.asr_port}:127.0.0.1:{ASR_PORT}")
    # Some hosts reset idle-ish SSH connections (~every 25 min): reconnect instead of exiting.
    # Exit codes other than 255 (ssh's own connection error), e.g. port already in use, stop the loop.
    while True:
        started = time.monotonic()
        code = subprocess.call(cmd)
        if code != 255:
            raise SystemExit(code)
        wait = 2.0 if time.monotonic() - started > 60 else 10.0  # fast-failing reconnects back off
        print(f"{time.strftime('%H:%M:%S')} tunnel dropped (ssh exit 255), reconnecting in {wait:.0f}s", flush=True)
        time.sleep(wait)


ASR_PORT = 11500
ASR_SETUP = """set -e
command -v python3 >/dev/null
if [ ! -x /root/asr/bin/pip ]; then
  rm -rf /root/asr
  PYV=$(python3 -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')
  (python3 -m venv /root/asr 2>/dev/null) || (rm -rf /root/asr && apt-get update -qq &&     DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-venv "python$PYV-venv" >/dev/null && python3 -m venv /root/asr)
  /root/asr/bin/pip install -q --upgrade pip
fi
# idempotent (fast when satisfied); faster-whisper 1.1.1 imports requests without declaring it
/root/asr/bin/pip install -q faster-whisper==1.1.1 'av<14' requests nvidia-cublas-cu12 'nvidia-cudnn-cu12==9.*'
LIBS=$(/root/asr/bin/python -c 'import os, nvidia.cublas.lib as a, nvidia.cudnn.lib as b; print(list(a.__path__)[0] + ":" + list(b.__path__)[0])')
# stop a running server: only processes named exactly "python" (pgrep -f would match this very shell)
asr_pids() { for p in $(pgrep -x python || true); do grep -qa asr_server /proc/$p/cmdline 2>/dev/null && echo $p; done; }
for p in $(asr_pids); do kill $p; done
for i in $(seq 1 20); do [ -z "$(asr_pids)" ] && break; sleep 0.5; done
cd /root
# not "cd /root && cmd &": that backgrounds a subshell which keeps the SSH output open (the call never returns)
LD_LIBRARY_PATH=$LIBS setsid nohup /root/asr/bin/python asr_server.py --model {model} --port {port} {extra} > /root/asr.log 2>&1 < /dev/null & disown
echo $! > /root/asr.pid
for i in $(seq 1 180); do grep -q -E '^ready|no device worked' /root/asr.log && break; sleep 2; done
tail -3 /root/asr.log
"""


def cmd_asr(a: argparse.Namespace) -> None:
    """Copy scripts/asr_server.py to the instance, install faster-whisper (+ CUDA libs) once, start it."""
    st = load_state()
    src = (Path(__file__).parent / "asr_server.py").read_bytes()
    subprocess.run(ssh_cmd(st["host"], st["port"]) + ["cat > /root/asr_server.py"], input=src, check=True)
    extra = ("--resident " if a.asr_resident else "") + (a.asr_args or "")
    r = remote(st["host"], st["port"], ASR_SETUP.replace("{model}", a.asr_model).replace("{port}", str(ASR_PORT))
               .replace("{extra}", extra), timeout=1800)
    print(r.stdout.strip() or r.stderr.strip()[-2000:])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["status", "offers", "up", "tunnel", "ssh", "setup", "asr", "stop", "start", "destroy"])
    p.add_argument("command", nargs="?", help="for `ssh`: the remote command")
    p.add_argument("--id", type=int, help="instance id (default: data/vast_instance.json)")
    p.add_argument("--attach", type=int, help="adopt an already rented instance: wait for it, set it up, save it")
    p.add_argument("--machine", type=int, help="rent this machine (id from `offers`) instead of the best match")
    p.add_argument("--gpus", nargs="+", default=["RTX 3090", "RTX 3090 Ti", "RTX A5000", "L4"])
    p.add_argument("--max-price", type=float, default=0.35, help="$/h including storage (default 0.35)")
    p.add_argument("--disk", type=float, default=40, help="GB (2-3 Q4 models ~ 25 GB)")
    p.add_argument("--models", nargs="*", default=["qwen3:8b"])
    p.add_argument("--wait", type=float, default=600, help="max seconds to wait for the instance to boot")
    p.add_argument("--local-port", type=int, default=11434)
    p.add_argument("--asr-port", type=int, default=11500, help="local port of the ASR tunnel")
    p.add_argument("--asr-model", default="large-v3-turbo", help="faster-whisper model for `asr`")
    p.add_argument("--asr-resident", action="store_true",
                   help="`asr`: keep Whisper on the GPU instead of swapping (with a 2-model ensemble there is room)")
    p.add_argument("--asr-args", default="", help='`asr`: extra asr_server.py arguments, written with "=": --asr-args="--device cpu --cpu-threads 16"')
    p.add_argument("--yes", action="store_true", help="rent without the confirmation prompt")
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    if a.cmd == "tunnel":
        return cmd_tunnel(a)
    if a.cmd == "asr":
        return cmd_asr(a)
    s = session()
    if a.cmd == "status":
        u = call(s, "GET", "/users/current/")
        print(f"credit: {u.get('credit', 0):.2f} USD")
        cur = json.loads(STATE.read_text(encoding="utf-8")).get("id") if STATE.exists() else None
        for i in call(s, "GET", "/instances/", params={"owner": "me"}).get("instances", []):
            print(f"{'*' if i['id'] == cur else ' '} {i['id']}  {i.get('gpu_name')}  {i.get('actual_status')}/"
                  f"{i.get('intended_status')}  {i.get('dph_total', 0):.3f} $/h  disk {i.get('disk_space')} GB  "
                  f"{i.get('geolocation')}  ssh {ssh_target(i)}  {(i.get('status_msg') or '')[:60]}")
    elif a.cmd == "offers":
        for o in find_offers(a.gpus, a.max_price, a.disk):
            print(show_offer(o))
    elif a.cmd == "up":
        cmd_up(s, a)
    elif a.cmd in ("ssh", "setup"):
        st = load_state()
        if a.cmd == "setup":
            setup(st["host"], st["port"], a.models)
        else:
            r = remote(st["host"], st["port"], a.command or "nvidia-smi")
            print(r.stdout, r.stderr, sep="")
    else:
        iid = a.id or load_state()["id"]
        if a.cmd == "destroy":
            call(s, "DELETE", f"/instances/{iid}/")
            if STATE.exists() and json.loads(STATE.read_text(encoding="utf-8")).get("id") == iid:
                STATE.unlink()
            print(f"destroyed {iid} (disk and models deleted)")
        else:
            call(s, "PUT", f"/instances/{iid}/", json={"state": "stopped" if a.cmd == "stop" else "running"})
            print(f"{a.cmd} requested for {iid}")
            if a.cmd == "start":
                print("note: SSH port/IP may change; run `status`, then update data/vast_instance.json via `up` or by hand")


if __name__ == "__main__":
    main()
