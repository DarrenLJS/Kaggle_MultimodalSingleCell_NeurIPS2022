# CITEseq Protein Prediction — NeurIPS 2022 Pipelines

Prediction of surface protein levels from single-cell RNA expression (scRNA-seq → CITE-seq).

**Competition:** [NeurIPS 2022 – Open Problems: Multimodal Single-Cell Integration](https://www.kaggle.com/competitions/open-problems-multimodal/)  
**Task:** Predict 140 ADT (antibody-derived tag) protein levels from ~22,050 RNA gene counts per cell.  
**Metric:** Mean row-wise Pearson Correlation Coefficient (PCC) across all test cells.

---

## Table of Contents

1. [Task Overview](#1-task-overview)
2. [Repository Structure](#2-repository-structure)
3. [Pipeline 1 — Ridge Regression (`CITEseq_pipeline.py`)](#3-pipeline-1--ridge-regression)
4. [Pipeline 2 — LightGBM + BiGRU Ensemble (`LightGBM_pipeline_optim.py`)](#4-pipeline-2--lightgbm--bigru-ensemble)
5. [Performance Comparison](#5-performance-comparison)
6. [Installation & Dependencies](#6-installation--dependencies)
7. [Usage Examples](#7-usage-examples)
8. [Output Files](#8-output-files)

---

## 1. Task Overview

CITE-seq (Cellular Indexing of Transcriptomes and Epitopes by Sequencing) measures both RNA and surface proteins from the same single cells. The NeurIPS 2022 competition challenges participants to predict protein abundance (140 targets) from RNA expression alone (~22,050 genes), enabling imputation of protein measurements without requiring the costly CITE-seq assay.

**Dataset dimensions:**
| Split | Cells | RNA genes | Protein targets |
|-------|------:|----------:|----------------:|
| Train | ~70,988 | 22,050 | 140 |
| Test  | ~48,663 | 22,050 | 140 |

**Evaluation metric:** Mean row-wise Pearson correlation — measures how well the predicted protein profile *ranks* proteins within each cell (scale-invariant).

---

## 2. Repository Structure

```
.
├── CITEseq_pipeline.py          # Pipeline 1: Ridge Regression + TruncatedSVD
├── LightGBM_pipeline_optim.py   # Pipeline 2: LightGBM + NN1(BiGRU) + NN2(Dense→BiGRU) ensemble
└── README.md                    # This file
```

---

## 3. Pipeline 1 — Ridge Regression

**File:** `CITEseq_pipeline.py`

### Model

**TruncatedSVD → Ridge Regression** — a single closed-form linear model applied to a compressed latent representation of the RNA profile.

### Feature Engineering (3 steps)

1. **HVG Selection** — retain the top-`n_hvg` (default: 4,000) most variable genes by coefficient of variation (CV = σ/μ), computed on training data only to prevent leakage.
2. **TruncatedSVD** — project HVG-filtered sparse matrix into `n_svd` (default: 512) components. Preferred over PCA because it preserves sparsity (no centering step needed).
3. **L2 Row Normalisation** — divide each cell's embedding by its L2 norm to remove library-size effects.

### Model Details

| Component | Setting |
|-----------|---------|
| Model | `sklearn.linear_model.RidgeCV` |
| Regularisation | L2, α auto-selected over `[0.01, 0.1, 1, 10, 100, 500, 1000]` via `RidgeCV` |
| Multi-output | Single matrix inversion — all 140 proteins solved simultaneously |
| CV | 5-fold `KFold` for diagnostics |
| Complexity | O(d²N + d³), where d = n_svd, N = n_cells |

### Why Ridge?

- **Accuracy/complexity balance**: ~0.8311 PCC with a single matrix solve
- **Biological motivation**: after SVD, cell-type and differentiation stage are approximately linearly encoded in the top components
- **Temporal generalisation**: L2 regularisation prevents day-specific overfitting
- **Multi-output efficiency**: solves all 140 proteins in one inversion instead of 140 separate fits
- **Interpretability**: coefficient matrix B ∈ ℝ^(d×140) maps each SVD direction directly to each protein

### Pipeline Steps

```
[1/4] Data Loading  →  [2/4] Feature Engineering (HVG→SVD→L2)
→  [3/4] RidgeCV Training  →  [4/4] Plotting & Submission
```

---

## 4. Pipeline 2 — LightGBM + BiGRU Ensemble

**File:** `LightGBM_pipeline_optim.py`

### Model

A three-stage ensemble: **LightGBM** predictions are compressed and fed into **NN2**, while all three feature paths feed **NN1**. Final output = `0.5 × NN1 + 0.5 × NN2`, both fine-tuned with pseudo-labelling.

### Feature Engineering (3 parallel paths)

| Path | Steps | Output dim |
|------|-------|-----------|
| **Path 1 — log1p** | HVG → log1p → TruncatedSVD → row-zscore | `n_svd` (default: 64) |
| **Path 2 — Corr** | Top target-correlated genes → row-zscore | `n_corr` (default: 200) |
| **Path 3 — Custom** | HVG → TruncatedSVD + PCA → row-zscore | `n_svd + n_pca` (default: 96) |

All three paths are concatenated to form input `F` for NN1 (`total_dim ≈ 360`). Path 1 alone forms input `F1` for LightGBM.

### Stage 1: LightGBM

| Setting | Value |
|---------|-------|
| Base estimator | `LGBMRegressor` |
| n_estimators | 300 |
| learning_rate | 0.05 |
| num_leaves | 63 |
| subsample / colsample_bytree | 0.8 |
| Strategy | `MultiOutputRegressor` (one model per protein target) |
| Post-processing | Predictions → TruncatedSVD(64) → row-zscore → fed to NN2 |

### Stage 2a: NN1 (BiGRU → Dense → Dense → concat)

| Setting | Value |
|---------|-------|
| Architecture | BiGRU(900) → Dense(1800, elu) × 2 → concat(h1,h2,h3) → output |
| Hidden size | 1800 |
| Dropout | GaussianDropout(0.2) |
| Loss | Cosine similarity (directly optimises the PCC metric) |
| Optimiser | Adam, LR = 1e-3 |
| Speed trick | Reshape input to (√dim × √dim) so GRU has √dim steps, not dim steps (~12× faster) |

### Stage 2b: NN2 (Dense → BiGRU)

| Setting | Value |
|---------|-------|
| Architecture | Dense(1500, swish) × 3 → Reshape(150,10) → BiGRU(750) → output |
| Hidden size | 1500 |
| Dropout | GaussianDropout(0.1) |
| Loss | MSE on z-scored targets (inverse-transformed at inference) |
| Optimiser | AdamW, LR = 5e-4, weight_decay = 1e-5 |
| Input | LightGBM prediction features (L_tr / L_te) |

### Pseudo-Labelling

After full training, both NNs produce predictions on the test set. These "pseudo-labels" are stacked with the training targets and both models are fine-tuned for `epochs // 3` additional epochs on the augmented dataset. This leverages unlabelled test-cell distribution information.

### Pipeline Steps

```
[1/5] Data Loading  →  [2/5] 3-Path Feature Engineering
→  [3/5] LightGBM Stage  →  [4/5] NN1+NN2 Training + Pseudo-labelling
→  [5/5] Plotting & Submission
```

---

## 5. Performance Comparison

| Metric | Ridge Regression | LightGBM + BiGRU Ensemble |
|--------|:----------------:|:-------------------------:|
| **Test PCC (approx.)** | ~0.831 | ~0.831 (5 epochs) |
| **Train time (CPU)** | < 5 min | 30–120 min (GPU recommended) |
| **Memory** | Low (~2–4 GB) | High (~8–16 GB) |
| **Dependencies** | sklearn, scipy, numpy | + lightgbm, tensorflow |
| **Interpretable** | ✅ Yes (coefficient matrix) | ❌ No |
| **GPU required** | ❌ No | Recommended |
| **Pseudo-labelling** | ❌ No | ✅ Yes |
| **Hyperparameter tuning** | Auto (RidgeCV) | Manual |

### Pros & Cons

**Ridge Regression**

| ✅ Pros | ❌ Cons |
|--------|--------|
| Extremely fast (< 5 min end-to-end) | Linear model — misses non-linear interactions |
| Low memory footprint | Fixed feature engineering pipeline |
| Closed-form, fully reproducible | Cannot leverage pseudo-labels |
| Interpretable coefficients | Limited accuracy ceiling |
| Auto-tunes α via `RidgeCV` | |
| No GPU required | |

**LightGBM + BiGRU Ensemble**

| ✅ Pros | ❌ Cons |
|--------|--------|
| Higher accuracy (non-linear + sequential modelling) | Much longer training time |
| Three diverse feature paths reduce variance | Large memory footprint |
| Pseudo-labelling improves test-domain generalisation | Requires TensorFlow + LightGBM |
| NN1 cosine loss directly optimises the PCC metric | Complex pipeline (harder to debug) |
| Ensemble reduces individual model variance | Many hyperparameters to tune |

---

## 6. Installation & Dependencies

### Pipeline 1 (Ridge Regression)

```bash
pip install numpy pandas scikit-learn scipy matplotlib h5py
```

### Pipeline 2 (LightGBM + BiGRU Ensemble)

```bash
pip install numpy pandas scikit-learn scipy matplotlib h5py lightgbm tensorflow
```

> **GPU note:** TensorFlow will use a GPU automatically if one is available. On CPU the NN training stages are slow — reduce `--epochs` to 5 for a quick test.

### Python version

Python 3.8 or higher is recommended.

---

## 7. Usage Examples

### Pipeline 1 — Ridge Regression

**Minimal (Kaggle submission):**
```bash
python CITEseq_pipeline.py \
    --train_inputs  data/train_cite_inputs.h5 \
    --train_targets data/train_cite_targets.h5 \
    --test_inputs   data/test_cite_inputs.h5 \
    --eval_ids      data/evaluation_ids.csv \
    --output_dir    ./outputs_ridge
```

**With test targets (unlocks all diagnostic plots):**
```bash
python CITEseq_pipeline.py \
    --train_inputs  data/train_cite_inputs.h5 \
    --train_targets data/train_cite_targets.h5 \
    --test_inputs   data/test_cite_inputs.h5 \
    --test_targets  data/test_cite_targets.h5 \
    --metadata      data/metadata.csv \
    --eval_ids      data/evaluation_ids.csv \
    --output_dir    ./outputs_ridge \
    --n_hvg 4000 \
    --n_svd 512 \
    --seed 42
```

**CSV / NumPy inputs:**
```bash
python CITEseq_pipeline.py \
    --train_inputs  data/X_train.csv \
    --train_targets data/y_train.csv \
    --test_inputs   data/X_test.csv \
    --output_dir    ./outputs_ridge
```

### Pipeline 2 — LightGBM + BiGRU Ensemble

**Minimal:**
```bash
python LightGBM_pipeline_optim.py \
    --train_inputs  data/train_cite_inputs.h5 \
    --train_targets data/train_cite_targets.h5 \
    --test_inputs   data/test_cite_inputs.h5 \
    --eval_ids      data/evaluation_ids.csv \
    --output_dir    ./outputs_ensemble
```

**Full with diagnostics:**
```bash
python LightGBM_pipeline_optim.py \
    --train_inputs  data/train_cite_inputs.h5 \
    --train_targets data/train_cite_targets.h5 \
    --test_inputs   data/test_cite_inputs.h5 \
    --test_targets  data/test_cite_targets.h5 \
    --metadata      data/metadata.csv \
    --eval_ids      data/evaluation_ids.csv \
    --output_dir    ./outputs_ensemble \
    --n_hvg 4000 \
    --n_svd 64 \
    --n_corr 200 \
    --n_pca 32 \
    --epochs 15 \
    --batch_size 256 \
    --seed 42
```

**Quick CPU test (reduced epochs):**
```bash
python LightGBM_pipeline_optim.py \
    --train_inputs  data/X_train.npz \
    --train_targets data/y_train.npy \
    --test_inputs   data/X_test.npz \
    --epochs 5 \
    --output_dir    ./outputs_ensemble_quick
```

### CLI Arguments Reference

#### Shared arguments (both pipelines)

| Argument | Required | Default | Description |
|----------|----------|---------|-------------|
| `--train_inputs` | ✅ | — | Training gene expression matrix |
| `--train_targets` | ✅ | — | Training protein target matrix |
| `--test_inputs` | ✅ | — | Test gene expression matrix |
| `--test_targets` | ❌ | None | Test targets (unlocks diagnostic plots) |
| `--metadata` | ❌ | None | CSV with `cell_id` column |
| `--eval_ids` | ❌ | None | Kaggle `evaluation_ids.csv` for submission filtering |
| `--output_dir` | ❌ | `./citeseq_outputs` | Output directory (auto-created) |
| `--n_hvg` | ❌ | 4000 | Number of highly variable genes to select |
| `--n_svd` | ❌ | 512 / 64 | SVD components (Ridge: 512, Ensemble: 64) |
| `--seed` | ❌ | 42 | Random seed |

#### Ensemble-only arguments (`LightGBM_pipeline_optim.py`)

| Argument | Default | Description |
|----------|---------|-------------|
| `--n_corr` | 200 | Top target-correlated genes (Path 2) |
| `--n_pca` | 32 | PCA components (Path 3) |
| `--epochs` | 15 | Training epochs for NN1 and NN2 |
| `--batch_size` | 256 | Mini-batch size |

### Supported Input Formats

Both scripts auto-detect the file format from the extension:

| Extension | Format |
|-----------|--------|
| `.h5`, `.hdf5` | Kaggle HDF5 (CSR sparse) or plain HDF5 DataFrame |
| `.csv` | Dense CSV (rows = cells, columns = features, with header + index) |
| `.tsv` | Tab-separated equivalent of CSV |
| `.npz` | `scipy.sparse.save_npz` output |
| `.npy` | `numpy.save` dense array |

---

## 8. Output Files

### Pipeline 1 (always generated)

| File | Description |
|------|-------------|
| `submission.csv` | Predictions in long format (`row_id`, `target`) |
| `plot_cv_mse_pcc.png` | K-fold cross-validation MSE and PCC per fold |
| `plot_alpha_cv_sensitivity.png` | Per-fold CV PCC and mean CV MSE vs Ridge α |

### Pipeline 1 (with `--test_targets`)

| File | Description |
|------|-------------|
| `plot_per_protein_pcc.png` | Per-target PCC distribution across 140 proteins |
| `plot_prediction_scatter.png` | True vs predicted scatter for best/worst targets |
| `plot_residuals.png` | Residual distribution with fitted normal curve |
| `plot_alpha_sensitivity.png` | Ridge α sensitivity vs true test PCC |

### Pipeline 2 (always generated)

| File | Description |
|------|-------------|
| `submission.csv` | Ensemble predictions in long format |
| `plot_cv_mse_pcc.png` | CV MSE and PCC (5k diagnostic subsample) |
| `plot_nn_training_curves.png` | NN1 and NN2 training/validation loss curves |

### Pipeline 2 (with `--test_targets`)

| File | Description |
|------|-------------|
| `plot_per_protein_pcc.png` | Per-target PCC distribution |
| `plot_prediction_scatter.png` | True vs predicted scatter |
| `plot_residuals.png` | Residual distribution |
| `plot_model_comparison.png` | LightGBM / NN1 / NN2 individual PCC comparison |

---

## Citation

```
1. NeurIPS 2022 – Open Problems in Single-Cell Biology: Multimodal Single-Cell Integration. https://www.kaggle.com/competitions/open-problems-multimodal/
2. senkin13, tmp. Open-Problems-Multimodal-Single-Cell-Integration-2nd-Place-Solution [Internet]. GitHub; 2022 [cited 2026 Mar 17]. Available from: https://github.com/senkin13/kaggle/tree/master/Open-Problems-Multimodal-Single-Cell-Integration-2nd-Place-Solution
```
