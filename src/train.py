"""5-fold cross-validated glaucoma progression prediction from GDP500 RNFLT maps.

Example:
    python src/train.py --model resnet18 --label progression_md
    python src/train.py --model efficientnet_b0 --label progression_md
"""
import argparse
import json
import os
import random
import time

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader

from data import RNFLTDataset, load_gdp500
from metrics import GROUPS, evaluate, safe_auc, youden_threshold


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs = []
    for x, _ in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            probs.append(torch.sigmoid(model(x.to(device)).float().squeeze(1)).cpu())
    return torch.cat(probs).numpy()


def train_fold(args, maps, y, races, tr_idx, te_idx, fold, device):
    # Carve a stratified validation set out of the training folds for early stopping + threshold.
    strat = np.char.add(y[tr_idx].astype(str), races[tr_idx])
    try:
        tr_idx, va_idx = train_test_split(tr_idx, test_size=args.val_frac, stratify=strat, random_state=args.seed + fold)
    except ValueError:  # a stratum too small to split
        tr_idx, va_idx = train_test_split(tr_idx, test_size=args.val_frac, stratify=y[tr_idx], random_state=args.seed + fold)

    mk = lambda idx, train: RNFLTDataset(maps[idx], y[idx], img_size=args.img_size, train=train)
    kw = dict(num_workers=args.workers, pin_memory=True)
    tr_loader = DataLoader(mk(tr_idx, True), batch_size=args.batch_size, shuffle=True, drop_last=True, **kw)
    va_loader = DataLoader(mk(va_idx, False), batch_size=args.batch_size * 2, **kw)
    te_loader = DataLoader(mk(te_idx, False), batch_size=args.batch_size * 2, **kw)

    model = timm.create_model(args.model, pretrained=True, num_classes=1, drop_rate=args.dropout).to(device)
    n_pos = y[tr_idx].sum(); n_neg = len(tr_idx) - n_pos
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(n_neg / max(n_pos, 1), device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(tr_loader),
                                                pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    best_auc, best_state, best_epoch, bad = -1.0, None, 0, 0
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for x, t in tr_loader:
            x, t = x.to(device, non_blocking=True), t.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                loss = criterion(model(x).squeeze(1).float(), t)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            losses.append(loss.item())
        va_auc = safe_auc(y[va_idx], predict(model, va_loader, device))
        print(f"  fold {fold} epoch {epoch + 1:3d} loss {np.mean(losses):.4f} val_auc {va_auc:.4f}", flush=True)
        if args.select == "last":
            # Fixed-length training: keep the final weights; val split only sets the threshold.
            if epoch == args.epochs - 1:
                best_auc, best_epoch = va_auc, epoch + 1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            continue
        if best_state is None or va_auc > best_auc or (np.isnan(va_auc) and np.isnan(best_auc)):
            best_auc, best_epoch, bad = va_auc, epoch + 1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break

    model.load_state_dict(best_state)
    thr = youden_threshold(y[va_idx], predict(model, va_loader, device))
    p_te = predict(model, te_loader, device)
    if args.save_models:
        torch.save(best_state, os.path.join(args.out_dir, f"fold{fold}.pt"))
    del model, opt
    torch.cuda.empty_cache()
    return p_te, thr, best_auc, best_epoch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/GDP500")
    ap.add_argument("--label", default="progression_md", choices=["progression_md", "progression_vfi"])
    ap.add_argument("--model", default="resnet18", help="any timm model name")
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--select", default="val_auc", choices=["val_auc", "last"],
                    help="val_auc: early stopping on validation AUC; last: train a fixed number of epochs")
    ap.add_argument("--tag", default="", help="suffix for the results directory")
    ap.add_argument("--label_override", default="", help=".npy of substitute labels (pipeline sanity check)")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-2)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--val_frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out_root", default="results")
    ap.add_argument("--save_models", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir = os.path.join(args.out_root, f"{args.label}_{args.model}_s{args.seed}{args.tag}")
    os.makedirs(args.out_dir, exist_ok=True)

    maps, y, races, ids = load_gdp500(args.data_dir, args.label)
    if args.label_override:  # sanity checks: train on a substitute target saved as .npy (same order as files)
        y = np.load(args.label_override).astype(np.int64)
        args.out_dir = args.out_dir.replace(args.label, "override", 1)
        os.makedirs(args.out_dir, exist_ok=True)
    print(f"{len(y)} samples, {y.sum()} positive; races: {dict(zip(*np.unique(races, return_counts=True)))}")

    # Stratify folds on label x race so every fold has positives from each group where possible.
    strat = np.char.add(y.astype(str), races)
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    oof = np.full(len(y), np.nan); oof_thr = np.full(len(y), np.nan); oof_fold = np.full(len(y), -1)
    fold_rows = []
    t0 = time.time()
    for fold, (tr_idx, te_idx) in enumerate(skf.split(maps, strat)):
        p_te, thr, va_auc, ep = train_fold(args, maps, y, races, tr_idx, te_idx, fold, device)
        oof[te_idx], oof_thr[te_idx], oof_fold[te_idx] = p_te, thr, fold
        row = evaluate(y[te_idx], p_te, races[te_idx], thr)
        row.update(fold=fold, val_auc=va_auc, best_epoch=ep)
        fold_rows.append(row)
        print(f"fold {fold}: " + ", ".join(f"{k}={row[k]:.3f}" for k in
              ["auc", "sensitivity", "specificity"] + [f"auc_{g.lower()}" for g in GROUPS]), flush=True)

    folds_df = pd.DataFrame(fold_rows)
    folds_df.to_csv(os.path.join(args.out_dir, "folds.csv"), index=False)
    pd.DataFrame({"id": ids, "race": races, "label": y, "prob": oof, "threshold": oof_thr, "fold": oof_fold}) \
        .to_csv(os.path.join(args.out_dir, "oof_predictions.csv"), index=False)

    # Pooled out-of-fold metrics (each sample scored by the model that never saw it). Sens/spec use
    # each sample's own fold threshold so no test information leaks into the operating point.
    pred_pos = oof >= oof_thr
    pooled = evaluate(y, oof, races, 0.5)
    pooled["sensitivity"] = float(pred_pos[y == 1].mean())
    pooled["specificity"] = float((~pred_pos[y == 0]).mean())
    pooled.pop("threshold")
    metric_cols = ["auc", "sensitivity", "specificity"] + [f"auc_{g.lower()}" for g in GROUPS]
    summary = {
        "args": {k: v for k, v in vars(args).items()},
        "pooled_oof": pooled,
        "fold_mean": folds_df[metric_cols].mean().to_dict(),
        "fold_std": folds_df[metric_cols].std().to_dict(),
        "minutes": (time.time() - t0) / 60,
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\nPooled out-of-fold:", json.dumps({k: round(v, 4) for k, v in pooled.items()
                                                 if isinstance(v, float)}, indent=1))
    print("Fold mean +/- std:")
    for c in metric_cols:
        print(f"  {c:12s} {summary['fold_mean'][c]:.3f} +/- {summary['fold_std'][c]:.3f}")


if __name__ == "__main__":
    main()
