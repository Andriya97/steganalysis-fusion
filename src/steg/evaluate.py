"""Metrics and grouped bootstrap helpers."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, roc_curve


def tpr_at_fpr(y_true, scores, target=.01) -> float:
    """Interpolate true-positive rate at a target false-positive rate."""
    fpr, tpr, _ = roc_curve(y_true, scores)
    valid = fpr <= target
    if not np.any(valid):
        return 0.0
    # Include first point above target using linear interpolation.
    idx = np.searchsorted(fpr, target, side="right")
    if idx >= len(fpr):
        return float(tpr[-1])
    left = max(0, idx - 1)
    if fpr[idx] == fpr[left]:
        return float(tpr[left])
    return float(tpr[left] + (target - fpr[left]) * (tpr[idx] - tpr[left]) / (fpr[idx] - fpr[left]))


def metrics(y_true, scores, threshold=0.0, fpr_target=.01) -> dict[str, float]:
    """Compute binary classification and ROC metrics."""
    y = np.asarray(y_true, dtype=int); s = np.asarray(scores, dtype=float)
    pred = (s >= threshold).astype(int)
    return {"accuracy": float(accuracy_score(y, pred)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan"),
            "tpr_at_1pct_fpr": tpr_at_fpr(y, s, fpr_target)}


def grouped_bootstrap_auc(y, scores, groups, n_resamples=1000, seed=42) -> tuple[float, float]:
    """Return percentile 95% AUC interval by resampling cover IDs."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y); scores = np.asarray(scores); groups = np.asarray(groups)
    unique, inverse = np.unique(groups, return_inverse=True)
    vals = []
    for _ in range(n_resamples):
        # Cluster multiplicities are sample weights equivalent to concatenating
        # each sampled cover's rows, without repeatedly rescanning group IDs.
        counts = np.bincount(rng.integers(0, len(unique), size=len(unique)), minlength=len(unique))
        weights = counts[inverse]
        if np.any((y == 0) & (weights > 0)) and np.any((y == 1) & (weights > 0)):
            vals.append(roc_auc_score(y, scores, sample_weight=weights))
    return tuple(np.quantile(vals, [.025, .975])) if vals else (float("nan"), float("nan"))
