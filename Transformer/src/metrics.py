import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def binary_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    """
    Calculate binary classification metrics
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    # Evaluate metrics 
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "support": int(len(y_true)),
    }


def select_threshold(y_true, y_prob, lo: float = 0.05, hi: float = 0.95, step: float = 0.01):
    """
    Return best evaluation metrics
    """
    # Calculate evaluation metrics for different prediction thresholds
    rows = [binary_metrics(y_true, y_prob, round(t, 2)) for t in np.arange(lo, hi + step / 2, step)]
    best = max(rows, key=lambda r: (r["f1"], r["recall"]))
    return best["threshold"], rows
