"""Evaluation metrics. Accuracy is deliberately absent: with ~0.4% fraud it says nothing."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_curve


def recall_at_fpr(y: np.ndarray, score: np.ndarray, fpr_target: float) -> float:
    """Share of fraud caught when at most `fpr_target` of legit payments are flagged."""
    fpr, tpr, _ = roc_curve(y, score)
    ok = fpr <= fpr_target
    return float(tpr[ok].max()) if ok.any() else 0.0


def evaluate(y: np.ndarray, score: np.ndarray) -> dict[str, float]:
    return {
        "pr_auc": float(average_precision_score(y, score)),
        "brier": float(brier_score_loss(y, score)),
        "recall_at_fpr_0.1%": recall_at_fpr(y, score, 0.001),
        "recall_at_fpr_1%": recall_at_fpr(y, score, 0.01),
    }
