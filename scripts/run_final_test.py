"""Run the frozen TrustPath configuration on a held-out MetaQA test sample.

The script also records retrieval/search baselines and an LLM-with-random-
shortlist ablation.  No test label is used for fitting or model selection.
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

from kgqa.calibration import Calibrator, classification_metrics, selective_curve  # noqa: E402
from kgqa.encoder import DenseEncoder  # noqa: E402
from kgqa.graph import KGGraph, extract_subject  # noqa: E402
from kgqa.llm_guide import QwenPlanner  # noqa: E402
from kgqa.retrieval import (  # noqa: E402
    DenseRetriever,
    LexicalRetriever,
    MemoryItem,
    candidate_f1,
    fuse_scores,
)
from kgqa.search import hybrid_candidates, rank_by_utility  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-hop", type=int, default=300)
    ap.add_argument("--seed", type=int, default=4026)
    ap.add_argument("--skip-random-judge", action="store_true")
    ap.add_argument("--tag", default="test")
    args = ap.parse_args()
    data = ROOT / "data" / "metaqa"
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    graph = KGGraph.from_metaqa(data / "kb_kb.txt")
    items = json.loads((ROOT / "data" / "processed" / "memory_items.json").read_text(encoding="utf-8"))
    embeddings = np.load(ROOT / "data" / "processed" / "memory_embeddings.npy")
    memory = [MemoryItem(x["hop"], x["question"], tuple(x["relations"])) for x in items]
    dense = DenseRetriever(memory, embeddings)
    lexical = LexicalRetriever(memory)
    encoder = DenseEncoder(
        os.environ.get("TRUSTPATH_MINILM", r"D:\Anaconda_envs\models\all-MiniLM-L6-v2")
    )
    planner = QwenPlanner()
    planner.load()
    calibrator = Calibrator.load(ROOT / "data" / "processed" / "calibrator.json")

    rows = []
    random_rows = []
    t_all = time.time()
    methods = ["dense_top1", "lexical_top1", "fused_top1", "astar_top1", "ga_top1", "mcts_top1"]
    def norm(values):
        return {str(x).lower() for x in values}

    for hop in (1, 2, 3):
        lines = (data / f"{hop}-hop_vanilla_qa_test.txt").read_text(encoding="utf-8").splitlines()
        sample = random.Random(args.seed + hop).sample(lines, args.per_hop)
        questions = [x.split("\t")[0] for x in sample]
        qemb = encoder.encode(questions)
        ok_llm = 0
        t_hop = time.time()
        for i, line in enumerate(sample):
            question, answer_text = line.split("\t")
            gold = frozenset(answer_text.split("|"))
            gold_norm = norm(gold)
            subject = extract_subject(question)
            candidates = [
                c for c in graph.executable_candidates(subject, hop) if c.depth == hop
            ]
            candidate_map = {c.relations: c for c in candidates}
            ds = dense.score(qemb[i], candidates, hop)
            ls = lexical.score(question, candidates, hop)
            fs = fuse_scores(ls, ds, alpha=0.9)
            ranked = rank_by_utility(candidates, fs)
            shortlist, traces = hybrid_candidates(
                candidates,
                fs,
                retrieval_k=4,
                per_search_k=2,
                seed=args.seed + hop * 1000 + i,
            )
            shortlist = shortlist[:6]
            top = [candidate_map[k] for k in shortlist]
            result = planner.choose_candidate(question, [list(c.relations) for c in top])
            j = result["index"] or 1
            chosen = top[j - 1]
            hit = bool(norm(chosen.answers) & gold_norm)
            ok_llm += hit
            row = {
                "hop": hop,
                "idx": i,
                "question": question,
                "subject": subject,
                "gold": sorted(gold),
                "n_candidates": len(candidates),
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
                "llm_hit": hit,
                "ret_hit": bool(norm(top[0].answers) & gold_norm),
                "predicted": sorted(chosen.answers),
                "trace_sizes": {k: v.expanded for k, v in traces.items()},
                "baselines": {
                    "dense_top1": bool(norm(max(candidates, key=lambda c: ds[c.relations]).answers) & gold_norm),
                    "lexical_top1": bool(norm(max(candidates, key=lambda c: ls[c.relations]).answers) & gold_norm),
                    "fused_top1": bool(norm(candidate_map[ranked[0]].answers) & gold_norm),
                    "astar_top1": bool(norm(candidate_map[traces["A*"].ranking[0]].answers) & gold_norm),
                    "ga_top1": bool(norm(candidate_map[traces["GA"].ranking[0]].answers) & gold_norm),
                    "mcts_top1": bool(norm(candidate_map[traces["MCTS"].ranking[0]].answers) & gold_norm),
                },
                "answer_f1": candidate_f1(norm(chosen.answers), gold_norm),
                "exact_match": norm(chosen.answers) == gold_norm,
            }
            rows.append(row)

            if not args.skip_random_judge:
                # Same LLM and output budget, but candidates are sampled without
                # retrieval guidance; this isolates the retrieval contribution.
                rng = random.Random(args.seed + 9000 + hop * 1000 + i)
                if len(candidates) <= 6:
                    random_shortlist = list(candidates)
                    rng.shuffle(random_shortlist)
                else:
                    random_shortlist = rng.sample(candidates, 6)
                rr = planner.choose_candidate(
                    question, [list(c.relations) for c in random_shortlist]
                )
                rj = rr["index"] or 1
                rhit = bool(norm(random_shortlist[rj - 1].answers) & gold_norm)
                random_rows.append(
                    {
                        "hop": hop,
                        "idx": i,
                        "question": question,
                        "gold": sorted(gold),
                        "n_candidates": len(candidates),
                        "shortlist_size": len(random_shortlist),
                        "llm_index": rj,
                        "llm_hit": rhit,
                    }
                )
        print(
            f"hop {hop}: TrustPath {ok_llm}/{len(sample)} = {ok_llm/len(sample):.3f}; "
            f"elapsed {time.time()-t_hop:.1f}s",
            flush=True,
        )

    conf = [float(x) for x in calibrator.predict(rows)]
    for row, p in zip(rows, conf):
        row["calibrated_confidence"] = p
    (out_dir / f"{args.tag}_predictions.json").write_text(
        json.dumps(rows, ensure_ascii=False), encoding="utf-8"
    )
    if random_rows:
        (out_dir / f"{args.tag}_random_llm.json").write_text(
            json.dumps(random_rows, ensure_ascii=False), encoding="utf-8"
        )

    per_hop = {}
    for hop in (1, 2, 3):
        subset = [r for r in rows if r["hop"] == hop]
        per_hop[str(hop)] = {
            "n": len(subset),
            "trustpath_accuracy": float(np.mean([r["llm_hit"] for r in subset])),
            **{
                name: float(np.mean([r["baselines"][name] for r in subset]))
                for name in methods
            },
            "mean_candidates": float(np.mean([r["n_candidates"] for r in subset])),
            "top6_candidate_recall": float(
                np.mean(
                    [
                        any(norm(c["answers"]) & norm(r["gold"]) for c in r["top"])
                        for r in subset
                    ]
                )
            ),
            "macro_answer_f1": float(np.mean([r["answer_f1"] for r in subset])),
            "exact_match": float(np.mean([r["exact_match"] for r in subset])),
        }
        if random_rows:
            rs = [r for r in random_rows if r["hop"] == hop]
            per_hop[str(hop)]["llm_random_shortlist_accuracy"] = float(
                np.mean([r["llm_hit"] for r in rs])
            )
    y = [int(r["llm_hit"]) for r in rows]
    raw_conf = [float(r["llm_probs"][r["llm_index"] - 1]) for r in rows]
    thresholds = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]
    report = {
        "tag": args.tag,
        "seed": args.seed,
        "per_hop": args.per_hop,
        "n": len(rows),
        "elapsed_sec": time.time() - t_all,
        "overall": {
            "trustpath_accuracy": float(np.mean(y)),
            **{
                name: float(np.mean([r["baselines"][name] for r in rows]))
                for name in methods
            },
            "top6_candidate_recall": float(
                np.mean(
                    [
                        any(norm(c["answers"]) & norm(r["gold"]) for c in r["top"])
                        for r in rows
                    ]
                )
            ),
            "macro_answer_f1": float(np.mean([r["answer_f1"] for r in rows])),
            "exact_match": float(np.mean([r["exact_match"] for r in rows])),
        },
        "per_hop": per_hop,
        "confidence_raw": classification_metrics(y, raw_conf),
        "confidence_calibrated": classification_metrics(y, conf),
        "selective_raw": selective_curve(y, raw_conf, thresholds),
        "selective_calibrated": selective_curve(y, conf, thresholds),
        "avg_candidates": float(np.mean([r["n_candidates"] for r in rows])),
        "avg_shortlist": float(np.mean([len(r["top"]) for r in rows])),
        "avg_trace_sizes": {
            name: float(np.mean([r["trace_sizes"][name] for r in rows]))
            for name in ("retrieval", "A*", "GA", "MCTS")
        },
    }
    if random_rows:
        report["overall"]["llm_random_shortlist_accuracy"] = float(
            np.mean([r["llm_hit"] for r in random_rows])
        )
    (out_dir / f"{args.tag}_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report["overall"], indent=2))
    print("elapsed", report["elapsed_sec"])


if __name__ == "__main__":
    main()
