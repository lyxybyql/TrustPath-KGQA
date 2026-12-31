"""Collect TrustPath predictions on the fixed 900-question dev sample.

The resulting dev_trustpath_search_k6.json is the only file read by
scripts/fit_calibrator.py.  It is reconstructed here so that the complete
pipeline can be reproduced from raw MetaQA data and the two pretrained models.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kgqa.encoder import DenseEncoder  # noqa: E402
from kgqa.graph import KGGraph, extract_subject  # noqa: E402
from kgqa.llm_guide import QwenPlanner  # noqa: E402
from kgqa.retrieval import DenseRetriever, LexicalRetriever, MemoryItem, fuse_scores  # noqa: E402
from kgqa.search import hybrid_candidates  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-hop", type=int, default=300)
    ap.add_argument("--out", default=str(ROOT / "data" / "processed" / "dev_trustpath_search_k6.json"))
    args = ap.parse_args()
    data = ROOT / "data" / "metaqa"
    graph = KGGraph.from_metaqa(data / "kb_kb.txt")
    items = json.loads((ROOT / "data" / "processed" / "memory_items.json").read_text(encoding="utf-8"))
    emb = np.load(ROOT / "data" / "processed" / "memory_embeddings.npy")
    mem = [MemoryItem(x["hop"], x["question"], tuple(x["relations"])) for x in items]
    dense, lexical = DenseRetriever(mem, emb), LexicalRetriever(mem)
    encoder = DenseEncoder(os.environ.get("TRUSTPATH_MINILM", r"D:\Anaconda_envs\models\all-MiniLM-L6-v2"))
    planner = QwenPlanner()
    planner.load()
    out, t0 = [], time.time()
    for hop in (1, 2, 3):
        lines = (data / f"{hop}-hop_vanilla_qa_dev.txt").read_text(encoding="utf-8").splitlines()
        sample = random.Random(3026 + hop).sample(lines, args.per_hop)
        qemb = encoder.encode([x.split("\t")[0] for x in sample])
        for i, line in enumerate(sample):
            q, a = line.split("\t")
            gold = frozenset(a.split("|"))
            subject = extract_subject(q)
            cands = [c for c in graph.executable_candidates(subject, hop) if c.depth == hop]
            cm = {c.relations: c for c in cands}
            ds, ls = dense.score(qemb[i], cands, hop), lexical.score(q, cands, hop)
            fs = fuse_scores(ls, ds, alpha=0.9)
            shortlist, traces = hybrid_candidates(
                cands, fs, retrieval_k=4, per_search_k=2, seed=2026 + hop * 1000 + i
            )
            top = [cm[k] for k in shortlist[:6]]
            result = planner.choose_candidate(q, [list(c.relations) for c in top])
            j = result["index"] or 1
            chosen = top[j - 1]
            out.append(
                {
                    "hop": hop,
                    "idx": i,
                    "question": q,
                    "subject": subject,
                    "gold": sorted(gold),
                    "n_candidates": len(cands),
                    "top": [
                        {
                            "relations": list(c.relations),
                            "answers": sorted(c.answers),
                            "ret": fs[c.relations],
                            "lex": ls[c.relations],
                            "dense": ds[c.relations],
                        }
                        for c in top
                    ],
                    "llm_index": j,
                    "llm_response": result["response"],
                    "llm_probs": result["number_probs"],
                    "llm_hit": bool({x.lower() for x in chosen.answers} & {x.lower() for x in gold}),
                    "ret_hit": bool({x.lower() for x in top[0].answers} & {x.lower() for x in gold}),
                    "trace_sizes": {k: v.expanded for k, v in traces.items()},
                }
            )
        print("hop", hop, "done", round(time.time() - t0, 1), flush=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print("saved", args.out, len(out))


if __name__ == "__main__":
    main()
