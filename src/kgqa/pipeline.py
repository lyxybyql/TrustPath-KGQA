"""End-to-end inference for TrustPath-KGQA (shared by CLI and Gradio demo)."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .calibration import Calibrator
from .encoder import DenseEncoder
from .graph import KGGraph, Candidate, extract_subject, strip_markers
from .llm_guide import QwenPlanner, RELATION_CATALOG
from .retrieval import (
    DenseRetriever,
    LexicalRetriever,
    MemoryItem,
    fuse_scores,
)
from .search import hybrid_candidates


@dataclass
class Prediction:
    question: str
    subject: str
    hop: int
    answer: str = "（拒答）"
    accepted: bool = False
    confidence: float = 0.0
    raw_confidence: float = 0.0
    relations: List[str] = field(default_factory=list)
    witness: List[Dict[str, str]] = field(default_factory=list)
    candidates: List[Dict[str, Any]] = field(default_factory=list)
    decision: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return self.__dict__.copy()


def link_subject(question: str, graph: KGGraph) -> str:
    """Use MetaQA's bracketed marker, or fall back to longest entity mention."""

    if re.search(r"\[.+?\]", question):
        return extract_subject(question)
    clean = question.strip()
    lowered = clean.lower()
    best = ""
    # Longest-match entity linking; adequate for the closed-domain demo.
    for entity in graph.entities:
        if len(entity) > len(best) and entity.lower() in lowered:
            best = entity
    if not best:
        raise ValueError("未在知识图谱中找到问题中的主题实体，请用 [实体] 标注，例如 [Inception]。")
    return best


class TrustPathPipeline:
    def __init__(self, root: str | Path | None = None, threshold: float = 0.9):
        self.root = Path(root or Path(__file__).resolve().parents[2])
        self.threshold = threshold
        self.graph = KGGraph.from_metaqa(self.root / "data" / "metaqa" / "kb_kb.txt")
        items = json.loads(
            (self.root / "data" / "processed" / "memory_items.json").read_text(encoding="utf-8")
        )
        embeddings = np.load(self.root / "data" / "processed" / "memory_embeddings.npy")
        self.memory = [MemoryItem(x["hop"], x["question"], tuple(x["relations"])) for x in items]
        self.dense = DenseRetriever(self.memory, embeddings)
        self.lexical = LexicalRetriever(self.memory)
        self.encoder = DenseEncoder(
            os.environ.get("TRUSTPATH_MINILM", r"D:\Anaconda_envs\models\all-MiniLM-L6-v2")
        )
        self.planner = QwenPlanner()
        self.calibrator = Calibrator.load(self.root / "data" / "processed" / "calibrator.json")

    def predict(self, question: str, hop: int = 1, threshold: float | None = None) -> Prediction:
        threshold = self.threshold if threshold is None else threshold
        subject = link_subject(question, self.graph)
        candidates = [
            c for c in self.graph.executable_candidates(subject, hop) if c.depth == hop
        ]
        if not candidates:
            return Prediction(
                question=question,
                subject=subject,
                hop=hop,
                decision="该主题实体不存在可执行的指定跳数路径，系统拒答。",
            )
        qv = self.encoder.encode([question])[0]
        dense_scores = self.dense.score(qv, candidates, hop)
        lex_scores = self.lexical.score(question, candidates, hop)
        fused = fuse_scores(lex_scores, dense_scores, alpha=0.9)
        key_to_candidate = {c.relations: c for c in candidates}
        shortlist, traces = hybrid_candidates(
            candidates, fused, retrieval_k=4, per_search_k=2, seed=2026
        )
        shortlist = shortlist[:6]
        top = [key_to_candidate[k] for k in shortlist]
        judge = self.planner.choose_candidate(question, [list(c.relations) for c in top])
        j = judge["index"] or 1
        chosen = top[j - 1]
        row = {
            "hop": hop,
            "n_candidates": len(candidates),
            "top": [
                {
                    "relations": list(c.relations),
                    "answers": sorted(c.answers),
                    "ret": fused[c.relations],
                    "lex": lex_scores[c.relations],
                    "dense": dense_scores[c.relations],
                }
                for c in top
            ],
            "llm_index": j,
            "llm_probs": judge["number_probs"],
        }
        conf = float(self.calibrator.predict([row])[0])
        accepted = conf >= threshold
        answers = sorted(chosen.answers)
        answer = "；".join(answers if accepted else ["（低置信度，系统拒答并请求人工核验）"])
        witness = []
        if accepted and answers:
            trail = self.graph.find_witness_path(subject, chosen.relations, answers[0])
            for head, relation, tail in trail:
                witness.append(
                    {
                        "head": head,
                        "relation": relation,
                        "relation_meaning": RELATION_CATALOG.get(relation, ""),
                        "tail": tail,
                    }
                )
        candidate_rows = []
        for idx, c in enumerate(top, 1):
            candidate_rows.append(
                {
                    "序号": idx,
                    "关系路径": " → ".join(c.relations),
                    "检索融合分": round(float(fused[c.relations]), 4),
                    "候选答案数": len(c.answers),
                    "LLM概率": round(float(judge["number_probs"][idx - 1]), 4),
                }
            )
        decision = (
            f"校准置信度 {conf:.3f} ≥ 阈值 {threshold:.2f}：接受并给出可追溯证据路径。"
            if accepted
            else f"校准置信度 {conf:.3f} < 阈值 {threshold:.2f}：拒答，避免无把握断言。"
        )
        return Prediction(
            question=question,
            subject=subject,
            hop=hop,
            answer=answer,
            accepted=accepted,
            confidence=conf,
            raw_confidence=float(judge["number_probs"][j - 1]),
            relations=list(chosen.relations),
            witness=witness,
            candidates=candidate_rows,
            decision=decision,
        )
