"""Contrastive dense retrieval over a small labelled relation-plan memory.

Every memory item is (question, gold executable skeleton).  Candidate plans
are scored by their best matching positive question; scores over candidates
are normalized into a retrieval distribution.  This is a non-parametric
contrastive classifier: the nearest positive is contrasted against the
nearest memories of all other skeletons.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

from .graph import Candidate, QAExample


def candidate_f1(pred: frozenset[str], gold: frozenset[str]) -> float:
    inter = len(pred & gold)
    return 2.0 * inter / (len(pred) + len(gold)) if (pred or gold) else 1.0


@dataclass
class MemoryItem:
    hop: int
    question: str
    relations: Tuple[str, ...]
    vector: np.ndarray | None = None


class DenseRetriever:
    def __init__(
        self,
        items: List[MemoryItem],
        embeddings: np.ndarray,
        top_k: int = 3,
        temperature: float = 0.07,
    ):
        if len(items) != len(embeddings):
            raise ValueError("Memory items and embeddings have different lengths")
        self.items = items
        self.embeddings = embeddings.astype(np.float32)
        self.top_k = top_k
        self.temperature = temperature

    def score(
        self, query_vector: np.ndarray, candidates: Sequence[Candidate], hop: int
    ) -> Dict[Tuple[str, ...], float]:
        """Return top-k-mean cosine score for each candidate skeleton."""

        scores: Dict[Tuple[str, ...], float] = {}
        q = np.asarray(query_vector, dtype=np.float32)
        q = q / max(float(np.linalg.norm(q)), 1e-9)
        for cand in candidates:
            idx = [
                i
                for i, item in enumerate(self.items)
                if item.hop == hop and item.relations == cand.relations
            ]
            if not idx:
                scores[cand.relations] = 0.0
                continue
            sims = self.embeddings[idx] @ q
            k = min(self.top_k, len(sims))
            vals = np.sort(sims)[-k:]
            # Weight the best match more, but use top-k to reduce variance.
            scores[cand.relations] = float(np.mean(vals))
        return scores

    def distribution(
        self, query_vector: np.ndarray, candidates: Sequence[Candidate], hop: int
    ) -> Dict[Tuple[str, ...], float]:
        raw = self.score(query_vector, candidates, hop)
        vals = np.array([raw[c.relations] for c in candidates], dtype=np.float64)
        vals = vals / self.temperature
        vals -= vals.max()
        exps = np.exp(vals)
        probs = exps / exps.sum()
        return {c.relations: float(p) for c, p in zip(candidates, probs)}


class LexicalRetriever:
    """Small-memory character n-gram TF-IDF retriever.

    Character n-grams are robust to the morphological variation in template
    questions (e.g. release/released, write/written/writer) and need no
    tokenizer or additional parameters.
    """

    def __init__(self, items: List[MemoryItem], ngram: int = 4, top_k: int = 3):
        self.items = items
        self.ngram = ngram
        self.top_k = top_k
        docs = [self._features(x.question) for x in items]
        self.df: Dict[str, int] = {}
        for doc in docs:
            for token in set(doc):
                self.df[token] = self.df.get(token, 0) + 1
        self.n_docs = len(docs)
        self.vectors: List[Dict[str, float]] = [self._vector(doc) for doc in docs]
        self.relation_counts: Dict[Tuple[int, Tuple[str, ...]], int] = {}
        for item in items:
            key = (item.hop, item.relations)
            self.relation_counts[key] = self.relation_counts.get(key, 0) + 1

    def _features(self, text: str) -> List[str]:
        clean = re.sub(r"\s+", " ", text.lower()).strip()
        padded = " " + clean + " "
        n = self.ngram
        return [padded[i : i + n] for i in range(max(0, len(padded) - n + 1))]

    def _vector(self, features: Sequence[str]) -> Dict[str, float]:
        tf: Dict[str, int] = {}
        for token in features:
            tf[token] = tf.get(token, 0) + 1
        vec = {
            token: (1.0 + math.log(count))
            * math.log((self.n_docs + 1.0) / (self.df.get(token, 0) + 1.0))
            for token, count in tf.items()
            if token in self.df
        }
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {k: v / norm for k, v in vec.items()}

    def score(
        self, query: str, candidates: Sequence[Candidate], hop: int
    ) -> Dict[Tuple[str, ...], float]:
        qv = self._vector(self._features(query))
        per_item = []
        for j, item in enumerate(self.items):
            if item.hop != hop:
                per_item.append(0.0)
                continue
            per_item.append(sum(x * self.vectors[j].get(token, 0.0) for token, x in qv.items()))
        scores: Dict[Tuple[str, ...], float] = {}
        for cand in candidates:
            idx = [
                j
                for j, item in enumerate(self.items)
                if item.hop == hop and item.relations == cand.relations
            ]
            if not idx:
                scores[cand.relations] = 0.0
                continue
            top = sorted((per_item[j] for j in idx), reverse=True)[: self.top_k]
            scores[cand.relations] = float(sum(top) / len(top))
        return scores


def fuse_scores(
    lexical: Mapping[Tuple[str, ...], float],
    dense: Mapping[Tuple[str, ...], float],
    alpha: float = 0.9,
) -> Dict[Tuple[str, ...], float]:
    """Min-max normalize dense scores and mix with lexical matching scores."""

    vals = list(dense.values())
    lo, hi = (min(vals), max(vals)) if vals else (0.0, 1.0)
    out = {}
    for key, lv in lexical.items():
        dv = (dense.get(key, lo) - lo) / (hi - lo + 1e-9)
        out[key] = alpha * float(lv) + (1.0 - alpha) * float(dv)
    return out
