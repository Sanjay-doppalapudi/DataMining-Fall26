"""Run a hyperparameter grid of src/train.py jobs, N at a time on one GPU.

Usage: python scripts/sweep.py --stage sweep      # seed-42 grid, results/sweep/
       python scripts/sweep.py --stage final      # best config per model x 3 seeds, results/final/
Model selection uses only the inner validation AUC (mean over folds), never the test folds.
"""
import argparse
import itertools
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.path.join(ROOT, ".venv", "bin", "python")

GRID = {
    "resnet18": [1e-4, 3e-4, 1e-3],
    "efficientnet_b0": [1e-4, 3e-4, 1e-3],
    "densenet121": [1e-4, 3e-4, 1e-3],
    "vit_small_patch16_224": [3e-5, 1e-4, 3e-4],
}
SELECT = {"val_auc": ["--epochs", "40", "--patience", "10"], "last": ["--epochs", "30"]}


def run(job):
    model, lr, select, seed, label, out_root = job
    tag = f"_lr{lr:g}_{select}"
    log = os.path.join(ROOT, "logs", f"{os.path.basename(out_root)}_{label}_{model}{tag}_s{seed}.log")
    if os.path.exists(os.path.join(ROOT, out_root, f"{label}_{model}_s{seed}{tag}", "summary.json")):
        return job, 0
    cmd = [PY, "-W", "ignore", "src/train.py", "--model", model, "--lr", str(lr), "--select", select,
           "--seed", str(seed), "--label", label, "--out_root", out_root, "--tag", tag] + SELECT[select]
    with open(log, "w") as f:
        rc = subprocess.call(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    print(f"{'OK ' if rc == 0 else 'FAIL'} {model} lr={lr:g} {select} seed={seed} {label}", flush=True)
    return job, rc


def best_configs(sweep_root, label):
    """Pick, per model, the (lr, select) with highest mean inner-validation AUC."""
    best = {}
    for d in os.listdir(sweep_root):
        p = os.path.join(sweep_root, d, "summary.json")
        if not d.startswith(label) or not os.path.exists(p):
            continue
        s = json.load(open(p))
        a = s["args"]
        import pandas as pd
        val = pd.read_csv(os.path.join(sweep_root, d, "folds.csv"))["val_auc"].mean()
        # Best-epoch val AUC (early stopping) is optimistically biased relative to last-epoch val AUC,
        # so the stopping strategy is fixed to early stopping and only the learning rate is selected.
        if a["select"] != "val_auc":
            continue
        if a["model"] not in best or val > best[a["model"]][0]:
            best[a["model"]] = (val, a["lr"], a["select"])
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["sweep", "final"], required=True)
    ap.add_argument("--label", default="progression_md")
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--config_from", default="", help="reuse the sweep selection made for another label")
    args = ap.parse_args()
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)

    if args.stage == "sweep":
        out_root = os.path.join("results", "sweep")  # relative to ROOT (jobs run with cwd=ROOT)
        jobs = [(m, lr, sel, 42, args.label, out_root)
                for m, lrs in GRID.items() for lr, sel in itertools.product(lrs, SELECT)]
    else:
        out_root = os.path.join("results", "final")
        best = best_configs(os.path.join(ROOT, "results", "sweep"), args.config_from or args.label)
        print("selected by inner val AUC:", json.dumps(best, indent=1), flush=True)
        jobs = [(m, lr, sel, int(s), args.label, out_root)
                for m, (_, lr, sel) in best.items() for s in args.seeds.split(",")]
    print(f"{len(jobs)} jobs", flush=True)
    with ThreadPoolExecutor(args.parallel) as ex:
        results = list(ex.map(run, jobs))
    failed = [j for j, rc in results if rc != 0]
    print(f"done, {len(failed)} failed: {failed}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
