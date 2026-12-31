"""Encode the 257-item exemplar memory and the fixed dev queries (MiniLM)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kgqa.encoder import DenseEncoder  # noqa: E402


def main():
    items = json.loads((ROOT / "data" / "processed" / "memory_items.json").read_text(encoding="utf-8"))
    encoder = DenseEncoder(
        os.environ.get("TRUSTPATH_MINILM", r"D:\Anaconda_envs\models\all-MiniLM-L6-v2")
    )
    emb = encoder.encode([x["question"] for x in items], show_progress=True)
    np.save(ROOT / "data" / "processed" / "memory_embeddings.npy", emb)
    # Fixed 900 dev queries used by scripts/make_figures.py for the alpha curve.
    dev_queries = []
    for hop in (1, 2, 3):
        lines = (ROOT / "data" / "metaqa" / f"{hop}-hop_vanilla_qa_dev.txt").read_text(encoding="utf-8").splitlines()
        sample = random.Random(3026 + hop).sample(lines, 300)
        dev_queries.extend(x.split("\t")[0] for x in sample)
    dev_qemb = encoder.encode(dev_queries)
    np.save(ROOT / "data" / "processed" / "dev_qemb.npy", dev_qemb)
    print("memory", emb.shape, "dev", dev_qemb.shape)


if __name__ == "__main__":
    main()
