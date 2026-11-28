"""Sanity checks and simple (non-deep) baselines under the same CV protocol.

1) Age-only AUC; 2) logistic regression on age + mean RNFLT in a 5x5 grid of regions (+global mean).
Writes report_assets/baselines.md
"""
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from data import load_gdp500  # noqa: E402
from metrics import evaluate, youden_threshold  # noqa: E402


def region_features(maps, grid=5):
    m = np.where(maps < 0, np.nan, maps)
    h = m.shape[1] // grid
    feats = [np.nanmean(m[:, i * h:(i + 1) * h, j * h:(j + 1) * h], axis=(1, 2)) for i in range(grid) for j in range(grid)]
    feats.append(np.nanmean(m, axis=(1, 2)))
    f = np.stack(feats, 1)
    return np.where(np.isnan(f), np.nanmean(f, 0), f)


def cv_logreg(X, y, races, seeds=(1, 2, 3)):
    res = []
    for seed in seeds:
        strat = np.char.add(y.astype(str), races)
        oof = np.zeros(len(y)); thr = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, strat):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000))
            clf.fit(X[tr], y[tr])
            oof[te] = clf.predict_proba(X[te])[:, 1]
            # threshold from training-fold predictions (no separate val split needed for a linear model)
            thr[te] = youden_threshold(y[tr], clf.predict_proba(X[tr])[:, 1])
        r = evaluate(y, oof, races, 0.5)
        pos = oof >= thr
        r["sensitivity"], r["specificity"] = pos[y == 1].mean(), (~pos[y == 0]).mean()
        res.append(r)
    return res


def fmt(res, k):
    v = np.array([r[k] for r in res])
    return f"{v.mean():.3f} ± {v.std(ddof=1):.3f}"


def main():
    lines = ["| Label | Baseline | AUC | Sens. | Spec. | AUC Asian | AUC Black | AUC White |", "|---|---|---|---|---|---|---|---|"]
    keys = ["auc", "sensitivity", "specificity", "auc_asian", "auc_black", "auc_white"]
    for label in ["progression_md", "progression_vfi"]:
        maps, y, races, ids = load_gdp500(os.path.join(ROOT, "data", "GDP500"), label)
        age = np.array([float(np.load(os.path.join(ROOT, "data", "GDP500", i))["age"]) for i in ids])
        feats = region_features(maps)
        for name, X in [("LogReg: age", age[:, None]),
                        ("LogReg: regional RNFLT (26 feats)", feats),
                        ("LogReg: age + regional RNFLT", np.column_stack([age, feats]))]:
            res = cv_logreg(X, y, races)
            lines.append(f"| {label} | {name} | " + " | ".join(fmt(res, k) for k in keys) + " |")

        # Pipeline sanity check target: is the map's global mean thickness above the median? (should be easy)
        if label == "progression_md":
            easy = (feats[:, -1] > np.median(feats[:, -1])).astype(int)
            os.makedirs(os.path.join(ROOT, "results", "sanity"), exist_ok=True)
            np.save(os.path.join(ROOT, "results", "sanity", "easy_target.npy"), easy)
    out = os.path.join(ROOT, "report_assets", "baselines.md")
    open(out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
