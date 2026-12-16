"""Load the frozen Competition models and retrieval index."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from mtq.embeddings import EmbeddingClient
from mtq.improved_retrieval import ImprovedIndex
from mtq.ollama import OllamaClient
from mtq.selective_v4 import HybridRetrieverV4

ROOT = Path(__file__).resolve().parents[2]
QWEN_DIGEST = "d63f830f28d515fefea546f213fca7a75e9dd5176ef51a6deabc952d1c99a911"


def save(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def load_index(folder):
    manifest = json.loads((folder / "full.manifest.json").read_text())
    for filename, key in [("plan.json", "plan_sha256"), ("full.json", "corpus_sha256"),
                          ("full.npy", "documents_sha256")]:
        if hashlib.sha256((folder / filename).read_bytes()).hexdigest() != manifest[key]:
            raise ValueError(f"Frozen retrieval asset changed: {filename}")
    passages = json.loads((folder / "full.json").read_text())
    index = ImprovedIndex(passages, np.load(folder / "full.npy", allow_pickle=False))
    if [p["id"] for p in index.passages] != manifest["passage_ids"]:
        raise ValueError("Frozen passage order changed")
    return index


def setup():
    folder = ROOT / "local_corpus/coverage-v1"
    model = OllamaClient("qwen3.5:9b", think=False, options={
        "temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 1024})
    with urlopen(model.base_url + "/api/tags", timeout=10) as response:
        models = json.load(response)["models"]
    if not any(m["name"] == model.model and m["digest"] == QWEN_DIGEST for m in models):
        raise ValueError("The frozen Qwen model is missing or has changed")
    embedding = EmbeddingClient()
    plan = json.loads((folder / "plan.json").read_text())
    embedding.validate_identity(plan["embedding_digest"])
    index = load_index(folder)
    embedding.embed(["search_query: warmup"], timeout=120)
    model.generate("Return ready.", timeout=120)
    return model, HybridRetrieverV4(index, embedding)
