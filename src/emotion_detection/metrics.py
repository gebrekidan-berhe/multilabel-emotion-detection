"""Multi-label evaluation metrics.

Macro-F1 is the official SemEval-2025 Task 11 Track A metric; the others give a
fuller picture of how a model behaves on an imbalanced, multi-label problem.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    hamming_loss,
    jaccard_score,
    precision_recall_fscore_support,
)

from emotion_detection.config import LABELS


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Aggregate metrics for binary indicator matrices of shape (n_samples, n_labels)."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    kw = {"zero_division": 0}
    return {
        "macro_f1": f1_score(y_true, y_pred, average="macro", **kw),
        "micro_f1": f1_score(y_true, y_pred, average="micro", **kw),
        "samples_f1": f1_score(y_true, y_pred, average="samples", **kw),
        "jaccard_samples": jaccard_score(y_true, y_pred, average="samples", **kw),
        "exact_match": accuracy_score(y_true, y_pred),
        "hamming_loss": hamming_loss(y_true, y_pred),
    }


def per_label(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, dict[str, float]]:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, average=None, zero_division=0)
    return {
        label: {"precision": p[i], "recall": r[i], "f1": f[i], "support": int(s[i])}
        for i, label in enumerate(LABELS)
    }


def tune_thresholds(
    y_true: np.ndarray, y_prob: np.ndarray, grid: np.ndarray | None = None
) -> np.ndarray:
    """Pick, independently for each label, the probability cut-off that maximises F1.

    Must be run on *validation* data, never on the test set.
    """
    grid = np.arange(0.10, 0.91, 0.02) if grid is None else grid
    thresholds = np.empty(y_true.shape[1])
    for j in range(y_true.shape[1]):
        scores = [f1_score(y_true[:, j], y_prob[:, j] >= t, zero_division=0) for t in grid]
        thresholds[j] = grid[int(np.argmax(scores))]
    return thresholds


def bootstrap_ci(
    y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 1000, alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for macro-F1 (resampling test texts)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = [
        f1_score(y_true[idx], y_pred[idx], average="macro", zero_division=0)
        for idx in (rng.integers(0, n, n) for _ in range(n_boot))
    ]
    lo, hi = np.quantile(scores, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)
