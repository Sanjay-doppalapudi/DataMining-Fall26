"""Evaluation metrics: overall AUC, sensitivity, specificity and per-race AUCs."""
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

GROUPS = ("Asian", "Black", "White")


def safe_auc(y, p):
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def youden_threshold(y, p):
    """Threshold maximising sensitivity + specificity - 1 (chosen on validation data)."""
    if len(np.unique(y)) < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr - fpr)])


def evaluate(y, p, races, threshold):
    y, p, races = np.asarray(y), np.asarray(p), np.asarray(races)
    pred = (p >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    out = {
        "auc": safe_auc(y, p),
        "sensitivity": tp / (tp + fn) if tp + fn else float("nan"),
        "specificity": tn / (tn + fp) if tn + fp else float("nan"),
        "threshold": float(threshold),
    }
    for g in GROUPS:
        m = races == g
        out[f"auc_{g.lower()}"] = safe_auc(y[m], p[m])
        out[f"n_{g.lower()}"] = int(m.sum())
        out[f"npos_{g.lower()}"] = int(y[m].sum())
    return out
