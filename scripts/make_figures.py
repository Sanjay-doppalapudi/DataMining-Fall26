"""Method figure: example RNFLT maps + pipeline diagram (report_assets/method_pipeline.png)."""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from data import load_gdp500  # noqa: E402

out = os.path.join(ROOT, "report_assets")
os.makedirs(out, exist_ok=True)
maps, y, races, _ = load_gdp500(os.path.join(ROOT, "data", "GDP500"), "progression_md")

fig = plt.figure(figsize=(7.2, 2.5))
# Left: one non-progressing and one progressing example.
for k, (lab, title) in enumerate([(0, "Non-progression"), (1, "Progression")]):
    i = np.where(y == lab)[0][0]
    ax = fig.add_axes([0.005 + k * 0.155, 0.22, 0.15, 0.62])
    im = ax.imshow(np.ma.masked_less(maps[i], 0), cmap="jet", vmin=0, vmax=350)
    ax.set_title(title, fontsize=7); ax.axis("off")
cax = fig.add_axes([0.04, 0.13, 0.24, 0.035])
cb = fig.colorbar(im, cax=cax, orientation="horizontal"); cb.set_label("RNFLT (µm)", fontsize=6)
cb.ax.tick_params(labelsize=5)

# Right: pipeline boxes.
ax = fig.add_axes([0.32, 0.0, 0.68, 1.0]); ax.set_xlim(0, 10); ax.set_ylim(0, 4); ax.axis("off")
boxes = [
    (0.0, "RNFLT map\n225×225\n(−1/−2 → 0,\n÷350 µm)", "#dbe9f6"),
    (2.05, "Augment\nflip, ±10° rot.,\n±5% shift/zoom\n→ 224×224×3", "#e6f2df"),
    (4.1, "ImageNet-\npretrained backbone\nResNet-18, EffNet-B0,\nDenseNet-121, ViT-S", "#fde9d4"),
    (6.15, "Linear head\n1 logit → sigmoid\nweighted BCE\n(pos_weight≈10)", "#f3e0f0"),
    (8.2, "P(progression)\nthreshold from\nvalidation\n(Youden J)", "#eeeeee"),
]
for x, text, color in boxes:
    ax.add_patch(FancyBboxPatch((x + 0.1, 1.55), 1.65, 1.3, boxstyle="round,pad=0.05", fc=color, ec="k", lw=0.6))
    ax.text(x + 0.925, 2.2, text, ha="center", va="center", fontsize=5.8)
for x, _, _ in boxes[:-1]:
    ax.add_patch(FancyArrowPatch((x + 1.82, 2.2), (x + 2.13, 2.2), arrowstyle="-|>", mutation_scale=7, lw=0.7))
ax.text(5, 0.65, "5-fold CV stratified by label × race; 15% of each training fold held out for early stopping "
        "and threshold.\nMetrics on pooled out-of-fold predictions: AUC, sensitivity, specificity, "
        "AUC in Asian / Black / White groups.", ha="center", va="center", fontsize=5.6)
fig.savefig(os.path.join(out, "method_pipeline.png"), dpi=250, bbox_inches="tight")
print("saved", os.path.join(out, "method_pipeline.png"))
