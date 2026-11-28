"""Aggregate results into report tables and figures.

Usage: python scripts/aggregate.py [--root results/final] [--sweep results/sweep] [--out report_assets]
Writes:
  results_table.md / results_table.tex : mean +/- std over seeds of pooled out-of-fold metrics
  sweep_table.md                       : every sweep config with inner-val AUC (selection criterion)
  roc_curves.png                       : pooled OOF ROC per model (all seeds pooled)
  group_auc.png                        : per-race AUC per model, mean +/- std over seeds
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS = ["auc", "sensitivity", "specificity", "auc_asian", "auc_black", "auc_white"]
HEAD = ["AUC", "Sens.", "Spec.", "AUC Asian", "AUC Black", "AUC White"]
NICE = {"resnet18": "ResNet-18", "efficientnet_b0": "EfficientNet-B0", "densenet121": "DenseNet-121",
        "vit_small_patch16_224": "ViT-S/16", "vgg16_bn": "VGG-16"}


def load_runs(root):
    rows = []
    for p in sorted(glob.glob(os.path.join(root, "*", "summary.json"))):
        s = json.load(open(p))
        a = s["args"]
        folds = pd.read_csv(os.path.join(os.path.dirname(p), "folds.csv"))
        rows.append(dict(dir=os.path.dirname(p), label=a["label"], model=a["model"], lr=a["lr"],
                         select=a.get("select", "val_auc"), seed=a["seed"], val_auc=folds["val_auc"].mean(),
                         minutes=s["minutes"], **{m: s["pooled_oof"][m] for m in METRICS}))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(ROOT, "results", "final"))
    ap.add_argument("--sweep", default=os.path.join(ROOT, "results", "sweep"))
    ap.add_argument("--out", default=os.path.join(ROOT, "report_assets"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    sw = load_runs(args.sweep)
    if len(sw):
        sw = sw.sort_values(["label", "model", "val_auc"], ascending=[True, True, False])
        lines = ["| Label | Model | LR | Stopping | Inner-val AUC | Test AUC (OOF) |", "|---|---|---|---|---|---|"]
        for _, r in sw.iterrows():
            lines.append(f"| {r.label} | {NICE.get(r.model, r.model)} | {r.lr:g} | {r.select} | "
                         f"{r.val_auc:.3f} | {r.auc:.3f} |")
        open(os.path.join(args.out, "sweep_table.md"), "w").write("\n".join(lines) + "\n")

    df = load_runs(args.root)
    if not len(df):
        print("no final runs yet"); return
    md = ["| Label | Model | " + " | ".join(HEAD) + " |", "|---|---|" + "---|" * len(HEAD)]
    tex = [r"\begin{tabular}{ll" + "c" * len(HEAD) + "}", r"\toprule",
           "Label & Model & " + " & ".join(HEAD) + r" \\", r"\midrule"]
    for (label, model), g in df.groupby(["label", "model"], sort=True):
        cells = [f"{g[m].mean():.3f} ± {g[m].std(ddof=1) if len(g) > 1 else 0:.3f}" for m in METRICS]
        md.append(f"| {label} | {NICE.get(model, model)} (lr {g.lr.iloc[0]:g}, {g['select'].iloc[0]}, n={len(g)}) | "
                  + " | ".join(cells) + " |")
        tex.append(f"{label.replace('_', r'\_')} & {NICE.get(model, model)} & "
                   + " & ".join(c.replace("±", r"$\pm$") for c in cells) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(args.out, "results_table.md"), "w").write("\n".join(md) + "\n")
    open(os.path.join(args.out, "results_table.tex"), "w").write("\n".join(tex) + "\n")
    print("\n".join(md))

    for label, gl in df.groupby("label"):
        # ROC curves: concatenate OOF predictions over seeds for each model.
        fig, ax = plt.subplots(figsize=(4.2, 4))
        for model, g in gl.groupby("model"):
            oof = pd.concat([pd.read_csv(os.path.join(d, "oof_predictions.csv")) for d in g.dir])
            fpr, tpr, _ = roc_curve(oof.label, oof.prob)
            ax.plot(fpr, tpr, label=f"{NICE.get(model, model)} (AUC {g.auc.mean():.3f})")
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set_xlabel("1 - Specificity"); ax.set_ylabel("Sensitivity"); ax.set_title(f"ROC ({label})")
        ax.legend(fontsize=7, loc="lower right"); fig.tight_layout()
        fig.savefig(os.path.join(args.out, f"roc_curves_{label}.png"), dpi=200); plt.close(fig)

        # Per-group AUC bars.
        models = sorted(gl.model.unique())
        groups = ["auc", "auc_asian", "auc_black", "auc_white"]
        fig, ax = plt.subplots(figsize=(5.5, 3.2))
        w = 0.8 / len(models)
        for i, model in enumerate(models):
            g = gl[gl.model == model]
            ax.bar(np.arange(len(groups)) + i * w - 0.4 + w / 2, [g[c].mean() for c in groups], w,
                   yerr=[g[c].std(ddof=1) if len(g) > 1 else 0 for c in groups], capsize=2,
                   label=NICE.get(model, model))
        ax.axhline(0.5, color="k", ls="--", lw=0.8)
        ax.set_xticks(range(len(groups))); ax.set_xticklabels(["Overall", "Asian", "Black", "White"])
        ax.set_ylabel("AUC"); ax.set_ylim(0.3, 1.0); ax.legend(fontsize=7, ncol=2); fig.tight_layout()
        fig.savefig(os.path.join(args.out, f"group_auc_{label}.png"), dpi=200); plt.close(fig)
    print(f"wrote assets to {args.out}")


if __name__ == "__main__":
    main()
