"""Evaluation metrics, including credit-industry measures (Gini, KS)."""

from __future__ import annotations

import numpy as np
from scipy.stats import ks_2samp
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)


def evaluate(
    y_true: np.ndarray, proba: np.ndarray, classes: list[str], high_risk_idx: list[int]
) -> dict:
    """y_true holds integer class indices; proba has one column per class in `classes` order."""
    y_true = np.asarray(y_true)
    y_pred = proba.argmax(axis=1)
    labels = list(range(len(classes)))
    prec, rec, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)

    is_high = np.isin(y_true, high_risk_idx).astype(int)
    p_high = np.clip(proba[:, high_risk_idx].sum(axis=1), 0.0, 1.0)
    if 0 < is_high.sum() < len(is_high):
        auc_high = float(roc_auc_score(is_high, p_high))
        ks = float(ks_2samp(p_high[is_high == 1], p_high[is_high == 0]).statistic)
    else:
        auc_high, ks = float("nan"), float("nan")

    try:
        auc_ovr = float(roc_auc_score(y_true, proba, multi_class="ovr", average="macro", labels=labels))
    except ValueError:
        auc_ovr = float("nan")

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)),
        "log_loss": float(log_loss(y_true, proba, labels=labels)),
        "roc_auc_ovr_macro": auc_ovr,
        "high_risk": {
            "roc_auc": auc_high,
            "gini": 2 * auc_high - 1 if np.isfinite(auc_high) else float("nan"),
            "ks": ks,
            "brier": float(brier_score_loss(is_high, p_high)),
        },
        "per_class": {
            c: {"precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1[i]), "support": int(support[i])}
            for i, c in enumerate(classes)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
