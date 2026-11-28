# Glaucoma Progression Prediction from RNFLT Maps (GDP500)

CSCE566 Final Project, Problem 3. We benchmark ImageNet-pretrained CNNs and a Vision Transformer
for predicting glaucoma progression from 2D retinal nerve fiber layer thickness (RNFLT) maps,
and report overall AUC, sensitivity, specificity, and AUC within the Asian, Black and White groups.

## Data

GDP500: 500 patients, one `225x225` RNFLT map per patient (`data_XXXX.npz`), with `age`, `gender`,
`race`, `hispanic` and two binary progression labels (`progression_md`, `progression_vfi`).

| | Total | Asian | Black | White |
|---|---|---|---|---|
| Patients | 500 | 47 | 78 | 375 |
| `progression_md` positive | 44 | 5 | 7 | 32 |
| `progression_vfi` positive | 43 | 6 | 8 | 29 |

Place the files as `data/GDP500/data_0001.npz ... data_0500.npz` (and optionally `data/data_summary.csv`).

## Setup

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
# CUDA builds of torch: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

## Method

- **Preprocessing** (`src/data.py`): negative values (-1/-2 mark the optic disc rim/cup, no RNFLT) set to 0; thickness divided by
  350 um and clipped to [0, 1]; replicated to 3 channels and ImageNet-normalised at 224x224.
- **Augmentation**: horizontal flip (left/right eye symmetry), +/-10 deg rotation, +/-5% shift and zoom.
- **Models** (`timm`, ImageNet-pretrained, single-logit head): ResNet-18, EfficientNet-B0, DenseNet-121, ViT-S/16.
- **Training**: AdamW, one-cycle LR, mixed precision, BCE with `pos_weight = #neg/#pos` for the ~9% positive rate.
- **Evaluation protocol** (`src/train.py`): 5-fold cross-validation stratified on label x race. Inside each training
  fold, 15% is held out (also stratified) for early stopping and for choosing the decision threshold
  (Youden's J). Sensitivity/specificity on the test fold use that validation threshold, so no test data is used
  to pick an operating point. Metrics are computed on the pooled out-of-fold predictions.
- **Hyperparameter selection** (`scripts/sweep.py`): grid over learning rate and stopping strategy
  (early stopping on validation AUC vs. fixed 30 epochs), selected per model by *mean inner-validation AUC*
  only. The selected configuration is then re-run with 3 new seeds (new fold splits) and reported as mean +/- std.

## Reproduce

```bash
.venv/bin/python src/train.py --model resnet18 --label progression_md      # single run
.venv/bin/python scripts/sweep.py --stage sweep  --label progression_md   # hyperparameter grid (seed 42)
.venv/bin/python scripts/sweep.py --stage final  --label progression_md   # best config per model x 3 seeds
.venv/bin/python scripts/aggregate.py                                      # tables + figures -> report_assets/
```

Each run writes `results/<...>/folds.csv` (per-fold metrics), `oof_predictions.csv` (per-patient probabilities)
and `summary.json` (pooled and fold-averaged metrics).

## Results

Pooled out-of-fold metrics, mean ± std over 3 seeds (`progression_md`):

| Model | AUC | Sens. | Spec. | AUC Asian | AUC Black | AUC White |
|---|---|---|---|---|---|---|
| ResNet-18 (lr 3e-4) | 0.559 ± 0.021 | 0.492 ± 0.112 | 0.656 ± 0.137 | 0.630 ± 0.026 | 0.573 ± 0.045 | 0.544 ± 0.018 |
| EfficientNet-B0 (lr 1e-3) | **0.578 ± 0.006** | 0.439 ± 0.052 | 0.648 ± 0.024 | 0.602 ± 0.146 | 0.551 ± 0.066 | 0.578 ± 0.040 |
| DenseNet-121 (lr 1e-3) | 0.575 ± 0.017 | 0.409 ± 0.099 | 0.659 ± 0.088 | 0.646 ± 0.050 | 0.547 ± 0.049 | 0.572 ± 0.038 |
| ViT-S/16 (lr 3e-4) | 0.541 ± 0.040 | 0.500 ± 0.099 | 0.669 ± 0.085 | 0.589 ± 0.056 | 0.460 ± 0.048 | 0.552 ± 0.052 |
| LogReg: age only | 0.606 ± 0.005 | 0.614 ± 0.039 | 0.525 ± 0.026 | 0.394 ± 0.019 | 0.682 ± 0.009 | 0.618 ± 0.008 |

Full tables (including `progression_vfi`): `report_assets/results_table.md`, `report_assets/baselines.md`,
`report_assets/sweep_table.md`. Figures: `report_assets/roc_curves_*.png`, `report_assets/group_auc_*.png`,
`report_assets/method_pipeline.png`.

Takeaways: progression forecasting from a single baseline RNFLT map is only modestly above chance on 500 patients;
CNNs beat ViT, but no image model beats an age-only logistic regression. A pipeline sanity check (ResNet-18 on the
target "global mean RNFLT above median") reaches 0.968 AUC, so the low scores reflect the task, not a bug.
Per-group AUCs rest on 5 (Asian) and 7 (Black) positive patients and are dominated by sampling noise.

Extra scripts: `scripts/baselines.py` (logistic-regression baselines), `scripts/make_figures.py` (method figure),
`scripts/fetch_missing.py` (rate-limit-tolerant Drive download).
