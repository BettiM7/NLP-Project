"""Build a voice test set with Kokoro-82M neural TTS (closer to the quiz server's voice than Windows SAPI).

Picks N stored questions with a known answer (round-robin over categories), writes TTS jobs (question + 4
options, voices rotated), runs scripts/tts_kokoro.py on the GPU host (CPU there) over SSH and copies the WAVs
back to data/audio/kokoro/<qkey>/ (git-ignored). A manifest with the reference texts goes next to them.

    python scripts/agent/kokoro_set.py --n 120
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import random  # noqa: E402
from collections import defaultdict  # noqa: E402

from mtq import questions  # noqa: E402
from mtq.config import DATA_DIR  # noqa: E402
import vast  # noqa: E402

KOKORO_DIR = DATA_DIR / "audio" / "kokoro"
VOICES = ["af_heart", "am_michael", "bf_emma", "af_bella"]
# Kokoro in its own CPU venv on the host (the GPU is busy with the LLMs); espeak-ng for unknown words.
INSTALL = ("[ -x /root/tts/bin/python ] || ((apt-get install -y -qq espeak-ng >/dev/null 2>&1 || "
           "(apt-get update -qq && apt-get install -y -qq espeak-ng >/dev/null)) && python3 -m venv /root/tts && "
           "/root/tts/bin/pip -q install torch --index-url https://download.pytorch.org/whl/cpu && "
           "/root/tts/bin/pip -q install 'kokoro>=0.9.4' soundfile)")


def pick(n: int, seed: int) -> list[dict]:
    """n stored questions with a known answer, round-robin over categories."""
    by_cat: dict[str, list] = defaultdict(list)
    for q in sorted(questions.load().values(), key=lambda q: q["qkey"]):
        if q["answer"]["text"] and q.get("text") and q["mode"] == "text":
            by_cat[q["category"]].append(q)
    rng, picked = random.Random(seed), []
    while len(picked) < n and any(by_cat.values()):
        for c in sorted(by_cat):
            if by_cat[c] and len(picked) < n:
                picked.append(by_cat[c].pop(rng.randrange(len(by_cat[c]))))
    return picked


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=120)
    p.add_argument("--seed", type=int, default=2)
    a = p.parse_args()
    picked = pick(a.n, a.seed)
    jobs, manifest = [], []
    for i, q in enumerate(picked):
        voice = VOICES[i % len(VOICES)]
        jobs.append({"path": f"{q['qkey']}/question.wav", "text": q["text"], "voice": voice})
        jobs += [{"path": f"{q['qkey']}/option_{k}.wav", "text": o, "voice": voice} for k, o in enumerate(q["options"])]
        manifest.append({"qkey": q["qkey"], "category": q["category"], "text": q["text"], "options": q["options"],
                         "answer": q["answer"]["text"], "voice": voice})
    KOKORO_DIR.mkdir(parents=True, exist_ok=True)
    (KOKORO_DIR / "manifest.jsonl").write_text("".join(json.dumps(m, ensure_ascii=False) + "\n" for m in manifest),
                                               encoding="utf-8")
    todo = [j for j in jobs if not (KOKORO_DIR / j["path"]).exists()]
    print(f"{len(picked)} questions, {len(todo)} clips to synthesise")
    if not todo:
        return
    st = vast.load_state()
    ssh = vast.ssh_cmd(st["host"], st["port"])
    jobs_text = "".join(json.dumps(j, ensure_ascii=False) + "\n" for j in todo)
    subprocess.run(ssh + [INSTALL], check=True)
    subprocess.run(ssh + ["mkdir -p /root/kokoro && cat > /root/kokoro/jobs.jsonl"], input=jobs_text.encode(), check=True)
    subprocess.run(ssh + ["cat > /root/tts_kokoro.py"], input=(ROOT / "scripts" / "tts_kokoro.py").read_bytes(), check=True)
    r = subprocess.run(ssh + ["cd /root/kokoro && rm -rf out && /root/tts/bin/python /root/tts_kokoro.py jobs.jsonl out cpu"
                              " 2>&1 | grep -v -i warn | tail -3"], capture_output=True, text=True, check=True)
    print(r.stdout.strip())
    data = subprocess.run(ssh + ["tar -C /root/kokoro/out -cf - ."], capture_output=True, check=True).stdout
    tar = KOKORO_DIR / "_batch.tar"
    tar.write_bytes(data)
    with tarfile.open(tar) as t:
        t.extractall(KOKORO_DIR, filter="data")
    tar.unlink()
    print(f"written {len(todo)} clips to {KOKORO_DIR}")


if __name__ == "__main__":
    main()
