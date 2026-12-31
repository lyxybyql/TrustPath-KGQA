"""Select a compact high-confidence exemplar memory from MetaQA train splits.

Only 80 exemplars per hop are retained (240 total, <0.3% of the official
training questions).  Coverage is stratified over all relation skeletons seen
in a 1,000-question sample per hop, so retrieval is not dominated by the large
frequency skew of templatic questions.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kgqa.graph import KGGraph, extract_subject, load_qa  # noqa: E402
from kgqa.retrieval import candidate_f1  # noqa: E402


def main() -> None:
    data = ROOT / "data" / "metaqa"
    graph = KGGraph.from_metaqa(data / "kb_kb.txt")
    all_items = []
    for hop in (1, 2, 3):
        lines = (data / f"{hop}-hop_vanilla_qa_train.txt").read_text(encoding="utf-8").splitlines()
        indices = random.Random(2026 + hop).sample(range(len(lines)), 1000)
        by_pattern = defaultdict(list)
        for idx in indices:
            q, a = lines[idx].split("\t")
            subject = extract_subject(q)
            gold = frozenset(a.split("|"))
            cands = [c for c in graph.executable_candidates(subject, hop) if c.depth == hop]
            ranked = sorted(
                cands,
                key=lambda c: (
                    candidate_f1(c.answers, gold),
                    -abs(len(c.answers) - len(gold)),
                    -len(c.answers),
                ),
                reverse=True,
            )
            best = ranked[0]
            best_f1 = candidate_f1(best.answers, gold)
            second_f1 = candidate_f1(ranked[1].answers, gold) if len(ranked) > 1 else 0.0
            if best_f1 >= 0.7:
                by_pattern[best.relations].append(
                    {
                        "hop": hop,
                        "question": q,
                        "subject": subject,
                        "answers": list(gold),
                        "relations": list(best.relations),
                        "best_f1": best_f1,
                        "margin": best_f1 - second_f1,
                        "train_index": idx,
                    }
                )
        counts = {k: len(v) for k, v in by_pattern.items()}
        total = sum(counts.values())
        budget = 80
        quotas = {k: max(1, min(len(v), round(budget * len(v) / total))) for k, v in by_pattern.items()}
        # Redistribute unused budget to the most frequent patterns first.
        while sum(quotas.values()) < budget:
            changed = False
            for k, v in sorted(by_pattern.items(), key=lambda kv: len(kv[1]), reverse=True):
                if quotas[k] < len(v):
                    quotas[k] += 1
                    changed = True
                    if sum(quotas.values()) >= budget:
                        break
            if not changed:
                break
        for pattern, items in by_pattern.items():
            # High margin first, then diversify by question prefix length.
            items = sorted(items, key=lambda x: (-x["margin"], len(x["question"])))
            all_items.extend(items[: quotas[pattern]])
        print(
            f"hop {hop}: selected {sum(quotas.values())} exemplars across {len(by_pattern)} skeletons"
        )
    out = ROOT / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    (out / "memory_items.json").write_text(json.dumps(all_items, ensure_ascii=False, indent=2), encoding="utf-8")
    print("total", len(all_items))


if __name__ == "__main__":
    main()
