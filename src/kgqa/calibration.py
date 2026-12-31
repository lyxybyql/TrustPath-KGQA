"""Small-sample confidence calibration for selective TrustPath predictions."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

import numpy as np


FEATURE_NAMES = [
    "llm_logit_confidence",
    "llm_prob_margin",
    "llm_entropy",
    "retrieval_top1",
    "retrieval_margin",
    "llm_choice_index",
    "log_n_candidates",
    "log_answer_size",
    "log_shortlist_size",
    "is_two_hop",
    "is_three_hop",
    "llm_agrees_with_retrieval_top1",
]


def logit(p: float) -> float:
    p = float(np.clip(p, 1e-6, 1 - 1e-6))
    return math.log(p / (1.0 - p))


def extract_features(row: Mapping[str, Any]) -> List[float]:
    """Extract calibration features from one serialized TrustPath prediction."""

    top = row["top"]
    j = int(row["llm_index"]) - 1
    probs = np.asarray(row["llm_probs"], dtype=np.float64)
    if len(probs) != len(top):
        # A malformed judge response falls back to candidate 1; represent it
        # with low confidence rather than dropping the example.
        probs = np.full(len(top), 1.0 / max(1, len(top)))
        j = 0
    conf = float(probs[j])
    order = np.argsort(-probs)
    prob_margin = float(probs[order[0]] - (probs[order[1]] if len(order) > 1 else 0.0))
    entropy = float(-(probs * np.log(np.clip(probs, 1e-9, 1.0))).sum())
    ret_vals = sorted((float(c["ret"]) for c in top), reverse=True)
    ret1 = ret_vals[0]
    ret_margin = ret_vals[0] - ret_vals[1] if len(ret_vals) > 1 else 0.0
    chosen = top[j]
    hop = int(row["hop"])
    return [
        logit(conf),
        prob_margin,
        entropy,
        ret1,
        ret_margin,
        float(j),
        math.log1p(int(row["n_candidates"])),
        math.log1p(len(chosen["answers"])),
        math.log1p(len(top)),
        float(hop == 2),
        float(hop == 3),
        float(j == 0),
    ]


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


def expected_calibration_error(y_true: Sequence[int], probs: Sequence[float], bins: int = 10) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(probs, dtype=np.float64)
    ids = np.minimum((p * bins).astype(int), bins - 1)
    ece = 0.0
    for b in range(bins):
        mask = ids == b
        if mask.any():
            ece += mask.mean() * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def classification_metrics(y_true: Sequence[int], probs: Sequence[float]) -> Dict[str, float]:
    from sklearn.metrics import brier_score_loss, log_loss

    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(probs, dtype=float), 1e-6, 1 - 1e-6)
    return {
        "n": int(len(y)),
        "accuracy": float(y.mean()),
        "mean_confidence": float(p.mean()),
        "ece_10": expected_calibration_error(y, p),
        "brier": float(brier_score_loss(y, p)),
        "nll": float(log_loss(y, p, labels=[0, 1])),
    }


@dataclass
class Calibrator:
    mean: List[float]
    scale: List[float]
    coef: List[float]
    intercept: float
    C: float = 0.3

    def predict(self, rows: Iterable[Mapping[str, Any]]) -> np.ndarray:
        X = np.asarray([extract_features(r) for r in rows], dtype=np.float64)
        mean = np.asarray(self.mean)
        scale = np.asarray(self.scale)
        z = ((X - mean) / scale) @ np.asarray(self.coef) + self.intercept
        return sigmoid(z)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.__dict__, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Calibrator":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


def fit_calibrator(rows: Sequence[Mapping[str, Any]], C: float = 0.3) -> Calibrator:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    X = np.asarray([extract_features(r) for r in rows], dtype=np.float64)
    y = np.asarray([int(bool(r["llm_hit"])) for r in rows], dtype=int)
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    clf = LogisticRegression(C=C, max_iter=2000, solver="lbfgs")
    clf.fit(Xs, y)
    return Calibrator(
        mean=[float(x) for x in scaler.mean_],
        scale=[float(x) for x in scaler.scale_],
        coef=[float(x) for x in clf.coef_[0]],
        intercept=float(clf.intercept_[0]),
        C=C,
    )


def selective_curve(y_true: Sequence[int], probs: Sequence[float], thresholds: Sequence[float]) -> List[Dict[str, float]]:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=float)
    out = []
    for threshold in thresholds:
        mask = p >= threshold
        out.append(
            {
                "threshold": float(threshold),
                "coverage": float(mask.mean()),
                "selective_accuracy": float(y[mask].mean()) if mask.any() else 0.0,
                "accepted": int(mask.sum()),
                "errors": int((1 - y[mask]).sum()) if mask.any() else 0,
            }
        )
    return out
