#!/usr/bin/env python3
"""
citeseq_pipeline.py
===================
NeurIPS 2022 – Open Problems: Multimodal Single-Cell Integration
CITEseq Task: Predict surface protein levels (140 proteins) from RNA expression (~22 050 genes).

SELECTED MODEL  ──  LightGBM + NN1 (BiGRU) + NN2 (Dense→BiGRU) Ensemble with Pseudo-Labeling
  Three-path feature engineering feeds a LightGBM stage whose processed output
  drives NN2, while all three feature paths together drive NN1.  Final predictions
  are the mean of NN1 and NN2.  Both NNs use one round of pseudo-labeling.

FEATURE ENGINEERING (three parallel paths)
  Path 1 – log1p  : HVG selection → log1p (sparse, sparsity-preserving) → TruncatedSVD → row-zscore
  Path 2 – Corr   : Top target-correlated genes → row-zscore
  Path 3 – Custom : HVG selection → TruncatedSVD + PCA → row-zscore

LIGHTGBM STAGE
  Trained on Path-1 features (MultiOutputRegressor).
  Predictions → TruncatedSVD → row-zscore  →  input for NN2.

NN 1  (BiGRU → Dense → Dense)
  Loss: cosine-similarity   Hidden: 1800   GaussianDropout: 0.2
  Activation: elu           Init: Identity  LR: 1e-3   Optimizer: Adam
  Concat of 3 hidden-layer activations before final projection.
  Pseudo-labeling: one round.

NN 2  (Dense → Dense → Dense → BiGRU)
  Loss: MSE                 Hidden: 1500   GaussianDropout: 0.1
  Activation: swish         LR: 5e-4       Optimizer: AdamW
  Targets z-scored before training, inverse-transformed at inference.
  Pseudo-labeling: one round.

OUTPUT FILES (written to --output_dir)
  Always generated:
    submission.csv                   Predictions in long format (row_id, target)
    plot_cv_mse_pcc.png              Diagnostic-pass train/val MSE and PCC
    plot_nn_training_curves.png      NN1 & NN2 training/validation loss curves

  Only with --test_targets:
    plot_per_protein_pcc.png         Per-target PCC distribution
    plot_prediction_scatter.png      True vs predicted scatter for best/worst targets
    plot_residuals.png               Residual distribution with fitted normal curve
    plot_model_comparison.png        LightGBM / NN1 / NN2 per-model PCC comparison

USAGE
-----
  python3 LightGBM_pipeline.py \\
    --train_inputs  train_cite_inputs.h5  \\
    --train_targets train_cite_targets.h5 \\
    --test_inputs   test_cite_inputs.h5   \\
    --test_targets  test_cite_targets.h5  \\
    --metadata      metadata.csv          \\
    --eval_ids      evaluation_ids.csv    \\
    --output_dir    ./outputs_LightGBM     \\
    --n_hvg         4000                  \\
    --n_svd         64                    \\
    --n_corr        200                   \\
    --n_pca         32                    \\
    --epochs        5                    \\
    --seed          42

REQUIREMENTS
  numpy pandas scikit-learn scipy matplotlib h5py lightgbm tensorflow
"""

import argparse
import os
import time
import warnings
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for script execution
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, norm as scipy_norm
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.metrics import mean_squared_error

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)

# Colour palette
PALETTE   = ["#4393c3", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b"]

plt.rcParams.update({
    "figure.dpi": 130,
    "figure.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
})


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 1: DATA LOADING
# ═════════════════════════════════════════════════════════════════════════════

def _read_file(path):
    """
    General-purpose file reader. Detects format from extension and returns
    (matrix, col_names, row_ids) — always as a scipy CSR sparse matrix.

    Supported formats
    -----------------
    .h5 / .hdf5   Kaggle competition format (CSR stored in HDF5 group)
                  OR plain dense HDF5 DataFrame (e.g. from scanpy/anndata export)
    .csv          Dense CSV with a header row and optional index column.
                  Rows = cells, columns = features/targets.
    .tsv          Same as CSV but tab-separated.
    .npz          scipy.sparse.save_npz output — loaded directly as CSR.
    .npy          numpy.save output — loaded as dense then converted to CSR.
    """
    import scipy.sparse as sp

    path   = str(path)
    ext    = os.path.splitext(path)[-1].lower()

    # ── HDF5 (.h5 / .hdf5) ───────────────────────────────────────────────────
    if ext in (".h5", ".hdf5"):
        with h5py.File(path, "r") as f:
            keys = list(f.keys())
            key  = keys[0]
            grp  = f[key]

            # Kaggle CSR format: group contains data/indices/indptr/shape
            if all(k in grp for k in ("data", "indices", "indptr", "shape")):
                data    = grp["data"][:]
                indices = grp["indices"][:]
                indptr  = grp["indptr"][:]
                shape   = tuple(grp["shape"][:])
                # Row and column names stored as axis0 / axis1
                col_names = ([c.decode() if isinstance(c, bytes) else str(c)
                               for c in grp["axis1"][:]]
                              if "axis1" in grp else
                              [f"feature_{i}" for i in range(shape[1])])
                row_ids   = ([r.decode() if isinstance(r, bytes) else str(r)
                               for r in grp["axis0"][:]]
                              if "axis0" in grp else
                              [str(i) for i in range(shape[0])])
                mat = sp.csr_matrix(
                    (data, indices, indptr), shape=shape
                ).astype(np.float32)
                return mat, col_names, row_ids

        # Fallback: plain dense HDF5 DataFrame (scanpy / other tools)
        df        = pd.read_hdf(path, key=key)
        col_names = list(df.columns)
        row_ids   = [str(r) for r in df.index]
        if hasattr(df, "sparse"):
            mat = sp.csr_matrix(df.sparse.to_coo()).astype(np.float32)
        else:
            mat = sp.csr_matrix(df.values).astype(np.float32)
        del df
        return mat, col_names, row_ids

    # ── CSV / TSV ─────────────────────────────────────────────────────────────
    elif ext in (".csv", ".tsv"):
        sep = "\t" if ext == ".tsv" else ","
        df  = pd.read_csv(path, sep=sep, index_col=0)
        col_names = list(df.columns)
        row_ids   = [str(r) for r in df.index]
        mat = sp.csr_matrix(df.values.astype(np.float32))
        del df
        return mat, col_names, row_ids

    # ── NumPy sparse (.npz) ───────────────────────────────────────────────────
    elif ext == ".npz":
        mat = sp.load_npz(path).astype(np.float32)
        if not sp.issparse(mat):
            mat = sp.csr_matrix(mat)
        n_rows, n_cols = mat.shape
        col_names = [f"feature_{i}" for i in range(n_cols)]
        row_ids   = [str(i)         for i in range(n_rows)]
        return mat, col_names, row_ids

    # ── NumPy dense (.npy) ────────────────────────────────────────────────────
    elif ext == ".npy":
        arr = np.load(path).astype(np.float32)
        mat = sp.csr_matrix(arr)
        n_rows, n_cols = mat.shape
        col_names = [f"feature_{i}" for i in range(n_cols)]
        row_ids   = [str(i)         for i in range(n_rows)]
        return mat, col_names, row_ids

    else:
        raise ValueError(
            f"Unsupported file format: '{ext}'.\n"
            f"Supported: .h5, .hdf5, .csv, .tsv, .npz, .npy"
        )


def load_data(args):
    """
    Load train/test inputs and train targets from any supported format.

    Supported formats (auto-detected from file extension):
      .h5 / .hdf5  – Kaggle competition HDF5 (CSR sparse) or plain HDF5 DataFrame
      .csv / .tsv  – dense matrix with header row and index column
      .npz         – scipy sparse matrix saved with scipy.sparse.save_npz
      .npy         – numpy dense array saved with numpy.save

    Parameters
    ----------
    args : argparse.Namespace
        Must contain: .train_inputs, .train_targets, .test_inputs
        Optional:     .test_targets, .metadata, .eval_ids

    Returns
    -------
    dict with keys:
        X_train     : (n_train, n_features) scipy CSR float32
        y_train     : (n_train, n_targets)  numpy float32 dense
        X_test      : (n_test,  n_features) scipy CSR float32
        y_test      : (n_test,  n_targets)  numpy float32 dense, or None
        meta_train  : pd.DataFrame  with at least a 'cell_id' column
        meta_test   : pd.DataFrame  with at least a 'cell_id' column
        gene_names  : list[str]
        prot_names  : list[str]
        eval_ids    : pd.DataFrame or None
    """
    print("Loading data...")

    X_train,  gene_names, train_ids = _read_file(args.train_inputs)
    y_sp,     prot_names, _         = _read_file(args.train_targets)
    y_train = y_sp.toarray().astype(np.float32); del y_sp
    X_test,  _,           test_ids  = _read_file(args.test_inputs)

    # Optional test targets — enables real test PCC and all diagnostic plots
    if args.test_targets:
        y_te_sp, _, _ = _read_file(args.test_targets)
        y_test = y_te_sp.toarray().astype(np.float32); del y_te_sp
        print(f"  y_test  : {y_test.shape}  (dense)")
    else:
        y_test = None

    # Auto-generate feature/target names if not present in file
    if not gene_names:
        gene_names = [f"gene_{i}"    for i in range(X_train.shape[1])]
    if not prot_names:
        prot_names = [f"target_{i}"  for i in range(y_train.shape[1])]

    import scipy.sparse as sp
    x_tr_desc = (f"sparse, nnz={X_train.nnz:,}"
                 if sp.issparse(X_train) else "dense")
    x_te_desc = (f"sparse, nnz={X_test.nnz:,}"
                 if sp.issparse(X_test) else "dense")
    print(f"  X_train : {X_train.shape}  ({x_tr_desc})")
    print(f"  y_train : {y_train.shape}  (dense)")
    print(f"  X_test  : {X_test.shape}  ({x_te_desc})")

    # ── Metadata ──────────────────────────────────────────────────────────────
    # If a metadata CSV is provided, join it on cell_id.
    # Otherwise, use the row IDs from the input files directly.
    if args.metadata:
        meta = pd.read_csv(args.metadata)
        if "cell_id" not in meta.columns and meta.index.name == "cell_id":
            meta = meta.reset_index()
        if "cell_id" in meta.columns:
            meta_train = (pd.DataFrame({"cell_id": train_ids})
                          .merge(meta, on="cell_id", how="left")
                          .reset_index(drop=True))
            meta_test  = (pd.DataFrame({"cell_id": test_ids})
                          .merge(meta, on="cell_id", how="left")
                          .reset_index(drop=True))
        else:
            print("  WARNING: metadata file has no 'cell_id' column; "
                  "using file row IDs as cell IDs.")
            meta_train = pd.DataFrame({"cell_id": train_ids})
            meta_test  = pd.DataFrame({"cell_id": test_ids})
    else:
        meta_train = pd.DataFrame({"cell_id": train_ids})
        meta_test  = pd.DataFrame({"cell_id": test_ids})

    # ── Evaluation IDs (Kaggle-specific, optional) ────────────────────────────
    if args.eval_ids:
        eval_ids = pd.read_csv(args.eval_ids, dtype=str)
        # Handle two formats:
        #   Format A: row_id already in "{cell_id}_{gene_id}" form
        #   Format B: separate cell_id and gene_id columns (row_id is an integer index)
        # Detect Format B: row_id column exists but contains integers, while
        # cell_id and gene_id columns are also present.
        has_cell_gene_cols = ("cell_id" in eval_ids.columns and
                              "gene_id" in eval_ids.columns)
        row_id_is_int = eval_ids["row_id"].str.match(r"^\d+$").all()

        if has_cell_gene_cols and row_id_is_int:
            # Format B — construct the combined row_id from cell_id and gene_id
            eval_ids["row_id"] = eval_ids["cell_id"] + "_" + eval_ids["gene_id"]
            print("  eval_ids: constructed row_id from cell_id + gene_id columns")
        eval_ids = eval_ids[["row_id"]]
    else:
        eval_ids = None

    return dict(
        X_train    = X_train,
        y_train    = y_train,
        X_test     = X_test,
        y_test     = y_test,
        meta_train = meta_train,
        meta_test  = meta_test,
        gene_names = gene_names,
        prot_names = prot_names,
        eval_ids   = eval_ids,
    )


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 2: FEATURE ENGINEERING  (three parallel paths)
# ═════════════════════════════════════════════════════════════════════════════

def select_hvgs(X, top_k):
    """
    HVG selection — no full-matrix copy.

    Old code did X2 = X.copy(); X2.data **= 2 — duplicating ~2.75 GB.
    New code uses np.bincount on the .indices array, allocating only the
    squared .data values (~1.38 GB) which are freed immediately after.
    """
    import scipy.sparse as sp
    if sp.issparse(X):
        n_cells, n_genes = X.shape
        mu  = np.asarray(X.mean(axis=0)).ravel().astype(np.float32)
        sq  = (X.data ** 2).astype(np.float32)
        ex2 = np.bincount(X.indices, weights=sq,
                          minlength=n_genes).astype(np.float32) / n_cells
        del sq
        sig = np.sqrt(np.maximum(ex2 - mu ** 2, 0.0))
    else:
        mu  = X.mean(axis=0)
        sig = X.std(axis=0)
    cv = np.where(mu > 1e-6, sig / mu, 0.0)
    return np.argsort(cv)[-top_k:], cv


def _log1p_hvg_slice(X, col_idx):
    """
    Slice to HVG columns FIRST, then apply log1p in-place on that small slice.

    Critical ordering — wrong vs right:
      Wrong: log1p(full 344M-nnz matrix) then slice  → copies whole matrix first
      Right: slice to n_hvg cols (~140 MB sparse)    → log1p only on that

    log1p(0) = 0 so sparsity is fully preserved after the transform.
    """
    import scipy.sparse as sp
    sub = X[:, col_idx]
    if not sp.isspmatrix_csr(sub):
        sub = sub.tocsr()
    sub = sub.astype(np.float32, copy=True)
    np.log1p(sub.data, out=sub.data)
    return sub


def row_zscore(X):
    """Row-wise z-score on a small dense array (post-TSVD output only)."""
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1,  keepdims=True) + 1e-9
    return ((X - mu) / sd).astype(np.float32)


def _top_corr_genes(X_train, y_train, top_k, chunk=200):
    """
    Top-k genes by |Pearson r| with the mean target — chunked.
    chunk=200 → peak per step = 70k × 200 × 4 B = 56 MB.
    Never densifies the full matrix.
    """
    import gc, scipy.sparse as sp
    y_mean = y_train.mean(axis=1)
    yc     = (y_mean - y_mean.mean()).astype(np.float32)
    yss    = float(np.sqrt((yc ** 2).sum()) + 1e-12)
    corrs  = np.zeros(X_train.shape[1], dtype=np.float32)
    for s in range(0, X_train.shape[1], chunk):
        e   = min(s + chunk, X_train.shape[1])
        blk = X_train[:, s:e]
        if sp.issparse(blk): blk = blk.toarray().astype(np.float32)
        else:                 blk = np.asarray(blk, dtype=np.float32)
        blk -= blk.mean(axis=0, keepdims=True)
        num  = (blk * yc[:, None]).sum(axis=0)
        den  = np.sqrt((blk ** 2).sum(axis=0)) * yss + 1e-12
        corrs[s:e] = np.abs(num / den)
        del blk; gc.collect()
    return np.argsort(corrs)[-top_k:]


def build_multi_features(X_train, X_test, y_train,
                          n_hvg=4000, n_svd=64, n_corr=200, n_pca=32):
    """
    Three-path feature engineering — zero-densification design.

    MEMORY BUDGET (70k train + 49k test, already ~4.6 GB in RAM):
      Path 1: select_hvgs ~1.38 GB briefly (freed after)
              log1p on HVG slice only ~140 MB sparse
              sparse TSVD → tiny dense output (n × n_svd)
      Path 2: 200-gene chunks → 56 MB peak per step
              Final n_corr-column slice → 70k × 200 × 4 B = 56 MB
      Path 3: sparse HVG slice → TSVD → tiny dense → PCA
    Total extra peak: ~1.5 GB above the already-loaded sparse matrices.
    """
    import gc, scipy.sparse as sp

    n_svd  = min(n_svd,  n_hvg - 1)
    n_pca  = min(n_pca,  n_svd  - 1)
    n_corr = min(n_corr, X_train.shape[1])

    # ── Path 1: HVG (sparse) → log1p slice → sparse TSVD → row-zscore ────────
    print("  Path 1 (HVG -> log1p slice -> sparse TSVD -> zscore) ...")
    hvg1, _ = select_hvgs(X_train, top_k=n_hvg)   # bincount, ~1.38 GB briefly

    sub1_tr = _log1p_hvg_slice(X_train, hvg1)      # slice first, ~140 MB sparse
    svd1    = TruncatedSVD(n_components=n_svd, random_state=SEED, n_iter=3)
    F1_tr   = row_zscore(svd1.fit_transform(sub1_tr))
    del sub1_tr; gc.collect()

    sub1_te = _log1p_hvg_slice(X_test, hvg1)       # ~96 MB sparse
    F1_te   = row_zscore(svd1.transform(sub1_te))
    del sub1_te; gc.collect()
    print(f"    -> {F1_tr.shape}  ({svd1.explained_variance_ratio_.sum():.1%} var)")

    # ── Path 2: chunked target-corr → small dense slice → row-zscore ──────────
    print("  Path 2 (chunked target-corr -> zscore) ...")
    top_corr = _top_corr_genes(X_train, y_train, top_k=n_corr)
    blk = X_train[:, top_corr]
    if sp.issparse(blk): blk = blk.toarray().astype(np.float32)
    F2_tr = row_zscore(blk); del blk; gc.collect()
    blk = X_test[:, top_corr]
    if sp.issparse(blk): blk = blk.toarray().astype(np.float32)
    F2_te = row_zscore(blk); del blk; gc.collect()
    print(f"    -> {F2_tr.shape}")

    # ── Path 3: HVG sparse slice → TSVD + PCA → row-zscore ───────────────────
    print("  Path 3 (HVG sparse slice -> TSVD + PCA -> zscore) ...")
    hvg3, _ = select_hvgs(X_train, top_k=n_hvg)
    sub3_tr = X_train[:, hvg3]
    if not sp.isspmatrix_csr(sub3_tr): sub3_tr = sub3_tr.tocsr()
    svd3    = TruncatedSVD(n_components=n_svd, random_state=SEED + 1, n_iter=3)
    Z3_tr   = svd3.fit_transform(sub3_tr); del sub3_tr; gc.collect()
    sub3_te = X_test[:, hvg3]
    if not sp.isspmatrix_csr(sub3_te): sub3_te = sub3_te.tocsr()
    Z3_te   = svd3.transform(sub3_te);    del sub3_te; gc.collect()
    pca3    = PCA(n_components=n_pca, random_state=SEED)
    P3_tr   = pca3.fit_transform(Z3_tr)
    P3_te   = pca3.transform(Z3_te)
    F3_tr   = row_zscore(np.hstack([Z3_tr, P3_tr]).astype(np.float32))
    F3_te   = row_zscore(np.hstack([Z3_te, P3_te]).astype(np.float32))
    del Z3_tr, Z3_te, P3_tr, P3_te; gc.collect()
    print(f"    -> {F3_tr.shape}  ({svd3.explained_variance_ratio_.sum():.1%} var)")

    # ── Concatenate then free intermediates ───────────────────────────────────
    F_tr = np.hstack([F1_tr, F2_tr, F3_tr]).astype(np.float32)
    F_te = np.hstack([F1_te, F2_te, F3_te]).astype(np.float32)
    print(f"  Total features: {F_tr.shape[1]}  "
          f"(={F1_tr.shape[1]}+{F2_tr.shape[1]}+{F3_tr.shape[1]})")
    del F2_tr, F2_te, F3_tr, F3_te; gc.collect()

    return F_tr, F_te, F1_tr, F1_te, {
        "svd1": svd1, "svd3": svd3, "pca3": pca3,
        "hvg1": hvg1, "hvg3": hvg3, "top_corr": top_corr,
    }


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 3: EVALUATION METRIC
# ═════════════════════════════════════════════════════════════════════════════

def pearson_score(y_true, y_pred):
    """
    Compute the official competition metric: mean row-wise Pearson Correlation.

    DEFINITION
    ----------
    For each cell i, compute the Pearson correlation between the vector of
    n_targets true values and the vector of n_targets predicted values:

        r_i = PCC(y_true[i, :], y_pred[i, :])

    Then average over all N cells:
        score = (1/N) * Σ_i r_i

    WHY ROW-WISE PCC (not MSE)?
    ---------------------------
    PCC is translation and scale invariant – it measures whether we correctly
    RANK proteins within a cell, not whether we get the absolute magnitude right.
    A model that correctly identifies "protein A is high, protein B is low" in each
    cell scores well even if it systematically over-predicts all values by 10%.

    This is biologically sensible: cell type identification from protein markers
    depends on relative levels (e.g. CD34-high, CD38-low for HSCs), not absolute counts.

    IMPLEMENTATION
    --------------
    Vectorised: no per-row Python loops.
    Row-centres both y_true and y_pred before computing (consistent with definition).

    Parameters
    ----------
    y_true, y_pred : (N, n_targets) arrays

    Returns
    -------
    float – mean row-wise Pearson correlation
    """
    # Row-centre
    yt = y_true - y_true.mean(axis=1, keepdims=True)
    yp = y_pred - y_pred.mean(axis=1, keepdims=True)

    num  = (yt * yp).sum(axis=1)                                         # (N,)
    den  = np.sqrt((yt**2).sum(axis=1) * (yp**2).sum(axis=1)) + 1e-10   # (N,)
    pccs = num / den                                                      # (N,)

    return float(np.nanmean(pccs))


def per_protein_pearson(y_true, y_pred):
    """
    Compute per-column (per-target) Pearson correlation.

    Returns (n_targets,) array of per-target r values.
    Useful for diagnosing which targets are easy/hard to predict.
    """
    return np.array([
        pearsonr(y_true[:, j], y_pred[:, j])[0]
        for j in range(y_true.shape[1])
    ])


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 4: MODEL PIPELINE  (LightGBM → NN1 + NN2 ensemble)
# ═════════════════════════════════════════════════════════════════════════════

# ── 4a: LightGBM stage ───────────────────────────────────────────────────────

def train_lgbm_stage(F1_tr, F1_te, y_tr, n_svd_out=64, y_te=None):
    """
    Train a LightGBM ensemble on Path-1 (log1p + TSVD) features.

    Multi-output strategy: one LGBMRegressor per target via MultiOutputRegressor.
    After prediction the 140-dimensional output is further compressed by
    TruncatedSVD and row-zscore, yielding the feature matrix L_tr / L_te that
    feeds NN2.

    Returns
    -------
    L_tr, L_te  : (n, n_svd_out) – processed LightGBM prediction features
    lgbm_info   : dict with model, raw predictions, and test PCC
    """
    import lightgbm as lgb
    from sklearn.multioutput import MultiOutputRegressor

    print("\n  [LightGBM] training on Path-1 features...")
    base = lgb.LGBMRegressor(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=63,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=20,
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )
    lgbm_model = MultiOutputRegressor(base, n_jobs=1)
    lgbm_model.fit(F1_tr, y_tr)

    raw_pred_tr = lgbm_model.predict(F1_tr).astype(np.float32)
    raw_pred_te = lgbm_model.predict(F1_te).astype(np.float32)

    # Predictions → TSVD → row-zscore  (as shown in the diagram)
    n_svd_out = min(n_svd_out, raw_pred_tr.shape[1] - 1)
    svd_out   = TruncatedSVD(n_components=n_svd_out, random_state=SEED)
    L_tr = row_zscore(svd_out.fit_transform(raw_pred_tr))
    L_te = row_zscore(svd_out.transform(raw_pred_te))

    lgbm_pcc = (pearson_score(y_te, raw_pred_te)
                if y_te is not None else float("nan"))
    if not np.isnan(lgbm_pcc):
        print(f"    LightGBM raw test PCC : {lgbm_pcc:.4f}")
    else:
        print("    (y_te not available)")
    print(f"    LightGBM features → {L_tr.shape}")

    return L_tr, L_te, {
        "model":        lgbm_model,
        "svd_out":      svd_out,
        "raw_pred_tr":  raw_pred_tr,
        "raw_pred_te":  raw_pred_te,
        "lgbm_pcc":     lgbm_pcc,
    }


# ── 4b: Neural-network builders ──────────────────────────────────────────────

def _build_nn1(input_dim, output_dim):
    """
    NN1: BiGRU → Dense → Dense → concat → output.

    SPEED FIX — reshape to (sqrt(dim), sqrt(dim)) not (dim, 1).
    (dim, 1): GRU unrolls `input_dim` steps  e.g. 164 steps × 70k = very slow.
    (n, n):   GRU unrolls only sqrt(dim) ≈ 13 steps → ~12× faster on CPU.
    Accuracy is equivalent: the GRU sees the same values, grouped differently.
    """
    import math, tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    n_steps  = max(4, int(math.ceil(math.sqrt(input_dim))))
    pad_size = n_steps * n_steps - input_dim

    inp = keras.Input(shape=(input_dim,), name="nn1_input")
    if pad_size > 0:
        x = layers.ZeroPadding1D(padding=(0, pad_size))(
                layers.Reshape((input_dim, 1))(inp))
        x = layers.Reshape((n_steps, n_steps))(x)
    else:
        x = layers.Reshape((n_steps, n_steps))(inp)

    h1 = layers.Bidirectional(layers.GRU(900, return_sequences=False),
                               name="bigru")(x)
    h1 = layers.GaussianDropout(0.2, name="drop1")(h1)
    h2 = layers.Dense(1800, activation="elu",
                       kernel_initializer="identity", name="dense1")(h1)
    h2 = layers.GaussianDropout(0.2, name="drop2")(h2)
    h3 = layers.Dense(1800, activation="elu", name="dense2")(h2)
    h3 = layers.GaussianDropout(0.2, name="drop3")(h3)
    concat = layers.Concatenate(name="concat_hidden")([h1, h2, h3])
    out    = layers.Dense(output_dim, name="output")(concat)

    model = keras.Model(inp, out, name="NN1")

    def cosine_loss(y_true, y_pred):
        yt = y_true - tf.reduce_mean(y_true, axis=1, keepdims=True)
        yp = y_pred - tf.reduce_mean(y_pred, axis=1, keepdims=True)
        yt_n = tf.nn.l2_normalize(yt, axis=1)
        yp_n = tf.nn.l2_normalize(yp, axis=1)
        return 1.0 - tf.reduce_mean(tf.reduce_sum(yt_n * yp_n, axis=1))

    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3),
                  loss=cosine_loss)
    return model


def _build_nn2(input_dim, output_dim):
    """
    NN2 architecture (as in diagram):
      Dense(1500, swish) → GaussianDropout(0.1)
      → Dense(1500, swish) → GaussianDropout(0.1)
      → Dense(1500, swish) → GaussianDropout(0.1)
      → Reshape(150, 10)
      → BiGRU(750)
      → Dense(output_dim)

    Loss:      MSE on z-scored targets; inverse-transform at inference
    Optimizer: AdamW, LR = 5e-4
    """
    from tensorflow import keras
    from tensorflow.keras import layers

    inp = keras.Input(shape=(input_dim,), name="nn2_input")

    x = layers.Dense(1500, activation="swish", name="d1")(inp)
    x = layers.GaussianDropout(0.1, name="dp1")(x)
    x = layers.Dense(1500, activation="swish", name="d2")(x)
    x = layers.GaussianDropout(0.1, name="dp2")(x)
    x = layers.Dense(1500, activation="swish", name="d3")(x)
    x = layers.GaussianDropout(0.1, name="dp3")(x)

    # Reshape for BiGRU: 1500 → 150 timesteps × 10 features
    x = layers.Reshape((150, 10), name="seq_reshape")(x)
    x = layers.Bidirectional(layers.GRU(750, return_sequences=False),
                              name="bigru")(x)             # → (batch, 1500)
    out = layers.Dense(output_dim, name="output")(x)

    model = keras.Model(inp, out, name="NN2")
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=5e-4, weight_decay=1e-5),
        loss="mse",
    )
    return model


# ── 4c: Training orchestrator ────────────────────────────────────────────────

def train_nn_pipeline(F_tr, F_te, L_tr, L_te, y_tr, y_te=None,
                      epochs=5, batch_size=256):
    """
    NN pipeline: fast 5k diagnostic → full training → pseudo-labeling.

    SPEED FIX — diagnostic:
      Old: K-fold CV ran n_folds × 2 NNs × epochs_cv epochs on 56k cells
           before real training started (e.g. 5 folds = 30 training runs).
      New: One pass of 2 NNs × 2 epochs on 5,000 sampled cells.
           Completes in ~1 min vs ~1 hour. Zero effect on final predictions.

    Full training and pseudo-labeling still use all 70k cells.
    """
    import tensorflow as tf
    tf.random.set_seed(SEED)

    n_targets = y_tr.shape[1]
    epochs_cv = max(2, epochs // 5)
    epochs_ft = max(2, epochs // 3)

    y_mu   = y_tr.mean(axis=0, keepdims=True)
    y_sd   = y_tr.std(axis=0,  keepdims=True) + 1e-9
    y_tr_z = ((y_tr - y_mu) / y_sd).astype(np.float32)
    def inv_z(y): return (y * y_sd + y_mu).astype(np.float32)

    # ── 5k diagnostic (was full K-fold on 56k) ────────────────────────────────
    DIAG_N = 5000
    rng    = np.random.RandomState(SEED)
    pool   = rng.permutation(len(F_tr))
    d_tr   = pool[:int(DIAG_N * 0.8)]
    d_va   = pool[int(DIAG_N * 0.8):DIAG_N]

    print(f"\n  Diagnostic (5k subsample, {epochs_cv} epochs) ...")
    nn1_d = _build_nn1(F_tr.shape[1], n_targets)
    nn2_d = _build_nn2(L_tr.shape[1], n_targets)
    nn1_d.fit(F_tr[d_tr], y_tr[d_tr],   epochs=epochs_cv,
              batch_size=batch_size, verbose=0)
    nn2_d.fit(L_tr[d_tr], y_tr_z[d_tr], epochs=epochs_cv,
              batch_size=batch_size, verbose=0)
    yp_va  = (0.5 * nn1_d.predict(F_tr[d_va], verbose=0) +
              0.5 * inv_z(nn2_d.predict(L_tr[d_va], verbose=0)))
    yp_dtr = (0.5 * nn1_d.predict(F_tr[d_tr], verbose=0) +
              0.5 * inv_z(nn2_d.predict(L_tr[d_tr], verbose=0)))
    cv_df  = pd.DataFrame([{
        "fold":    1,
        "mse_tr":  float(mean_squared_error(y_tr[d_tr], yp_dtr)),
        "mse_val": float(mean_squared_error(y_tr[d_va], yp_va)),
        "pcc_val": pearson_score(y_tr[d_va], yp_va),
    }])
    print(f"    (5k) Train MSE={cv_df['mse_tr'][0]:.5f}  "
          f"Val MSE={cv_df['mse_val'][0]:.5f}  "
          f"Val PCC={cv_df['pcc_val'][0]:.4f}")
    tf.keras.backend.clear_session()

    # ── Full training on all 70k cells ────────────────────────────────────────
    print(f"\n  Full training: NN1 ({epochs} epochs, {len(F_tr):,} cells) ...")
    nn1_final = _build_nn1(F_tr.shape[1], n_targets)
    h1 = nn1_final.fit(F_tr, y_tr, epochs=epochs, batch_size=batch_size,
                        validation_split=0.05, verbose=1)

    print(f"\n  Full training: NN2 ({epochs} epochs, {len(L_tr):,} cells) ...")
    nn2_final = _build_nn2(L_tr.shape[1], n_targets)
    h2 = nn2_final.fit(L_tr, y_tr_z, epochs=epochs, batch_size=batch_size,
                        validation_split=0.05, verbose=1)

    # ── Pseudo-labeling ───────────────────────────────────────────────────────
    print(f"\n  Pseudo-labeling fine-tune ({epochs_ft} epochs) ...")
    pseudo  = (0.5 * nn1_final.predict(F_te, verbose=0) +
               0.5 * inv_z(nn2_final.predict(L_te, verbose=0))).astype(np.float32)
    F_aug   = np.vstack([F_tr, F_te]).astype(np.float32)
    L_aug   = np.vstack([L_tr, L_te]).astype(np.float32)
    y_aug   = np.vstack([y_tr, pseudo]).astype(np.float32)
    y_aug_z = ((y_aug - y_mu) / y_sd).astype(np.float32)
    nn1_final.fit(F_aug, y_aug,   epochs=epochs_ft,
                   batch_size=batch_size, verbose=0)
    nn2_final.fit(L_aug, y_aug_z, epochs=epochs_ft,
                   batch_size=batch_size, verbose=0)

    # ── Final predictions ─────────────────────────────────────────────────────
    y_hat1_tr = nn1_final.predict(F_tr, verbose=0)
    y_hat2_tr = inv_z(nn2_final.predict(L_tr, verbose=0))
    y_hat_tr  = (0.5 * y_hat1_tr + 0.5 * y_hat2_tr).astype(np.float32)
    y_hat1_te = nn1_final.predict(F_te, verbose=0)
    y_hat2_te = inv_z(nn2_final.predict(L_te, verbose=0))
    y_hat_te  = (0.5 * y_hat1_te + 0.5 * y_hat2_te).astype(np.float32)

    pcc_train = pearson_score(y_tr, y_hat_tr)
    pcc_test  = pearson_score(y_te, y_hat_te) if y_te is not None else float("nan")
    mse_test  = (float(mean_squared_error(y_te, y_hat_te))
                 if y_te is not None else float("nan"))
    print(f"\n  Final: Train PCC={pcc_train:.4f}" +
          (f"  Test PCC={pcc_test:.4f}" if not np.isnan(pcc_test) else ""))

    return {
        "y_hat_train": y_hat_tr,  "y_hat_test":  y_hat_te,
        "y_hat1_test": y_hat1_te, "y_hat2_test": y_hat2_te,
        "pcc_train": pcc_train,   "pcc_test": pcc_test,
        "mse_test":  mse_test,    "cv_df":    cv_df,
        "history_nn1": h1.history,
        "history_nn2": h2.history,"alpha_chosen": float("nan"),
        "n_svd": F_tr.shape[1],
    }


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 5: SUBMISSION FILE
# ═════════════════════════════════════════════════════════════════════════════

def make_submission(y_hat_test, prot_names, meta_test, eval_ids, out_path):
    """
    Create submission.csv in the Kaggle competition format.

    FORMAT
    ------
    The competition scores predictions in a LONG format:
        row_id  : "{cell_id}_{protein_name}"  – one row per (cell, protein) pair
        target  : predicted protein level     – float32

    With 48 663 test cells × 140 proteins = 6 813 820 rows total.

    If evaluation_ids.csv is provided, we output only the requested
    (cell, protein) pairs.  Otherwise we output all pairs.

    Parameters
    ----------
    y_hat_test : (n_test, n_targets) predictions
    prot_names : list of n_targets column names
    meta_test  : pd.DataFrame with 'cell_id' column
    eval_ids   : pd.DataFrame or None
    out_path   : str – path to write submission.csv
    """
    cell_ids = meta_test["cell_id"].values
    n_cells  = len(cell_ids)
    n_prots  = len(prot_names)

    # Build the full long-format table in one shot using numpy/pandas
    # instead of Python loops — ~100x faster for 6.8M rows
    rep_cells = np.repeat(cell_ids, n_prots)          # each cell_id repeated n_prots times
    rep_prots = np.tile(prot_names, n_cells)           # target names tiled across cells
    row_ids   = np.char.add(np.char.add(rep_cells.astype(str), "_"),
                            rep_prots.astype(str))
    targets   = y_hat_test.flatten().astype(np.float32)

    sub = pd.DataFrame({"row_id": row_ids, "target": targets})

    if eval_ids is not None:
        # Filter to only the requested rows using a fast hash join
        sub = eval_ids[["row_id"]].merge(sub, on="row_id", how="left")
        sub["target"] = sub["target"].fillna(0.0)

    sub.to_csv(out_path, index=False)
    print(f"\n  submission.csv written → {out_path}  ({len(sub):,} rows)")
    return sub


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 6: PLOTS
# ═════════════════════════════════════════════════════════════════════════════

def plot_cv_mse_pcc(cv_df, out_dir):
    """
    Plot 1 – Cross-Validation MSE and PCC per fold.

    Shows train and validation MSE from the 5k diagnostic pass alongside
    validation PCC. Key diagnostic: if val MSE >> train MSE we have overfitting;
    if both are high the model is underfitting.
    """
    folds   = cv_df["fold"].values
    n_folds = len(cv_df)
    w     = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # ── Train vs Val MSE per fold ─────────────────────────────────────────────
    ax = axes[0]
    ax.bar(folds - w/2, cv_df["mse_tr"],  width=w, label="Train MSE",
           color="#4393c3", alpha=0.85, edgecolor="white")
    ax.bar(folds + w/2, cv_df["mse_val"], width=w, label="Val MSE",
           color="#d62728", alpha=0.85, edgecolor="white")
    ax.set_xlabel("Pass")
    ax.set_ylabel("MSE")
    ax.set_title("Ensemble – Train vs Val MSE (diagnostic pass)")
    ax.set_xticks(folds)
    ax.legend(fontsize=9)
    for i, (tr, va) in enumerate(zip(cv_df["mse_tr"], cv_df["mse_val"])):
        ax.text(folds[i] - w/2, tr + 1e-5, f"{tr:.4f}", ha="center", va="bottom", fontsize=7)
        ax.text(folds[i] + w/2, va + 1e-5, f"{va:.4f}", ha="center", va="bottom", fontsize=7)

    # ── Val PCC per fold ──────────────────────────────────────────────────────
    ax = axes[1]
    mean_pcc = cv_df["pcc_val"].mean()
    std_pcc  = cv_df["pcc_val"].std() if len(cv_df) > 1 else float("nan")
    ax.plot(folds, cv_df["pcc_val"], "o-", color="#4393c3",
            lw=2, ms=7, label=f"Val PCC (mean={mean_pcc:.4f})")
    ax.axhline(mean_pcc, color="#4393c3", lw=1, ls=":", alpha=0.5)
    ax.fill_between(folds,
                    mean_pcc - std_pcc,
                    mean_pcc + std_pcc,
                    alpha=0.12, color="#4393c3")
    ax.set_xlabel("Pass")
    ax.set_ylabel("Validation PCC (mean row-wise Pearson)")
    ax.set_title("Ensemble – Val PCC (diagnostic pass)")
    ax.legend(fontsize=9)

    plt.suptitle("Figure 1: Diagnostic Pass – MSE and PCC",
                 fontsize=14, y=1.02)
    plt.tight_layout()
    path = os.path.join(out_dir, "plot_cv_mse_pcc.png")
    plt.savefig(path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_per_protein_pcc(y_te, y_hat, prot_names, out_dir):
    """
    Plot 2 – Per-target PCC distribution.

    Each target has its own predictability level.
    Easy targets (r ≈ 0.95): tightly co-regulated with input features.
    Hard targets (r ≈ 0.1):  post-transcriptionally regulated or noisy signal.
    """
    pp = per_protein_pearson(y_te, y_hat)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(pp, bins=25, color="#4393c3", alpha=0.8, edgecolor="white")
    ax.axvline(np.nanmean(pp), color="#d62728", lw=2, ls="--",
               label=f"Mean r = {np.nanmean(pp):.3f}")
    n_hard = (pp < 0.5).sum()
    n_easy = (pp > 0.9).sum()
    ax.text(0.02, 0.93,
            f"r < 0.5 (hard):  {n_hard} proteins\nr > 0.9 (easy): {n_easy} proteins",
            transform=ax.transAxes, fontsize=9, va="top",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.7))
    ax.set_xlabel("Per-Protein Pearson r")
    ax.set_ylabel("Protein count")
    ax.set_title("Figure 2: Per-Protein PCC Distribution (Ensemble)")
    ax.legend(fontsize=9)
    plt.tight_layout()
    path = os.path.join(out_dir, "plot_per_protein_pcc.png")
    plt.savefig(path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_prediction_scatter(y_te, y_hat, prot_names, out_dir):
    """
    Plot 3 – True vs Predicted scatter for best and worst proteins.

    Shows:
    - Best protein (highest per-protein PCC): should cluster near y=x line.
    - Worst protein (lowest per-protein PCC): scattered, no clear trend.
    Useful sanity check and diagnostic for model quality.
    """
    pp = per_protein_pearson(y_te, y_hat)
    best_idx  = int(np.nanargmax(pp))
    worst_idx = int(np.nanargmin(pp))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    def scatter_panel(ax, y_t, y_p, r_val, title, colour):
        ax.scatter(y_t, y_p, s=6, alpha=0.35, c=colour, linewidths=0, rasterized=True)
        lims = [min(y_t.min(), y_p.min()), max(y_t.max(), y_p.max())]
        ax.plot(lims, lims, "k--", lw=1.2, alpha=0.5, label="y = x (perfect)")
        m, b = np.polyfit(y_t, y_p, 1)
        xs = np.array(lims)
        ax.plot(xs, m * xs + b, "r-", lw=1.5, alpha=0.7, label=f"Trend  r={r_val:.3f}")
        ax.set_xlabel("True Protein Level (log1p)")
        ax.set_ylabel("Predicted Protein Level (log1p)")
        ax.set_title(title)
        ax.legend(fontsize=8)

    scatter_panel(axes[0], y_te[:, best_idx],  y_hat[:, best_idx],
                  pp[best_idx],
                  f"Best  ({prot_names[best_idx]}  r={pp[best_idx]:.3f})",
                  "#4393c3")
    scatter_panel(axes[1], y_te[:, worst_idx], y_hat[:, worst_idx],
                  pp[worst_idx],
                  f"Worst ({prot_names[worst_idx]}  r={pp[worst_idx]:.3f})",
                  "#d62728")

    plt.suptitle("Figure 3: True vs Predicted – Best and Worst Proteins (Ensemble)",
                 fontsize=14, y=1.01)
    plt.tight_layout()
    path = os.path.join(out_dir, "plot_prediction_scatter.png")
    plt.savefig(path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_residuals(y_te, y_hat, out_dir):
    """
    Plot 4 – Residual distribution.

    Shows (y_true − y_pred) flattened across all cells and proteins.
    An ideal model has residuals centred at 0 with small variance.
    Fitted normal distribution reveals skewness and fat tails.
    """
    res = (y_te - y_hat).flatten()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(res, bins=120, color="#4393c3", edgecolor="white", linewidth=0.15,
            density=True, alpha=0.75)
    xs = np.linspace(res.min(), res.max(), 400)
    mu, sig = scipy_norm.fit(res)
    ax.plot(xs, scipy_norm.pdf(xs, mu, sig), "k-", lw=2,
            label=f"Normal fit\nμ={mu:.4f}  σ={sig:.4f}")
    ax.set_xlabel("Residual  (True − Predicted)")
    ax.set_ylabel("Density")
    ax.set_title("Figure 4: Residual Distribution (Ensemble)")
    ax.legend(fontsize=9)
    rmse = np.sqrt((res**2).mean())
    ax.text(0.65, 0.82, f"RMSE = {rmse:.4f}",
            transform=ax.transAxes, fontsize=9,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.7))
    plt.tight_layout()
    path = os.path.join(out_dir, "plot_residuals.png")
    plt.savefig(path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_training_curves(history_nn1, history_nn2, out_dir):
    """
    Plot 5 – NN1 and NN2 training/validation loss curves (always generated).

    LEFT  (5a) – NN1 loss (cosine similarity) per epoch, train vs val.
    RIGHT (5b) – NN2 loss (MSE on z-scored targets) per epoch, train vs val.

    Useful diagnostics: diverging train/val curves indicate overfitting;
    flat curves indicate the learning rate may need tuning.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, hist, label, colour in [
        (axes[0], history_nn1, "NN1 (cosine loss)", "#4393c3"),
        (axes[1], history_nn2, "NN2 (MSE loss)",    "#2ca02c"),
    ]:
        epochs = range(1, len(hist["loss"]) + 1)
        ax.plot(epochs, hist["loss"],     color=colour, lw=2,   label="Train")
        if "val_loss" in hist:
            ax.plot(epochs, hist["val_loss"], color=colour, lw=2,
                    ls="--", alpha=0.7, label="Val")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title(label)
        ax.legend(fontsize=9)

    plt.suptitle("Figure 5: NN1 & NN2 Training Loss Curves",
                 fontsize=14, y=1.02)
    plt.tight_layout()
    path = os.path.join(out_dir, "plot_nn_training_curves.png")
    plt.savefig(path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_model_comparison(y_te, res, prot_names, out_dir):
    """
    Plot 6 – Per-model PCC comparison (requires --test_targets).

    Compares NN1, NN2, and the final ensemble side-by-side for:
      LEFT  – mean row-wise PCC bar chart per model
      RIGHT – per-protein PCC scatter (NN1 vs NN2)
    """
    pcc_nn1 = pearson_score(y_te, res["y_hat1_test"])
    pcc_nn2 = pearson_score(y_te, res["y_hat2_test"])
    pcc_ens = pearson_score(y_te, res["y_hat_test"])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # ── Bar chart ─────────────────────────────────────────────────────────────
    ax = axes[0]
    models = ["NN1\n(BiGRU→Dense)", "NN2\n(Dense→BiGRU)", "Ensemble\n(mean)"]
    pccs   = [pcc_nn1, pcc_nn2, pcc_ens]
    colours = ["#4393c3", "#2ca02c", "#ff7f0e"]
    bars = ax.bar(models, pccs, color=colours, alpha=0.85, edgecolor="white")
    for bar, val in zip(bars, pccs):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.001, f"{val:.4f}",
                ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Mean row-wise PCC")
    ax.set_title("Figure 6a: Per-Model Test PCC")
    ax.set_ylim(max(0, min(pccs) - 0.02), min(1, max(pccs) + 0.03))

    # ── Per-protein scatter NN1 vs NN2 ────────────────────────────────────────
    ax = axes[1]
    pp1 = per_protein_pearson(y_te, res["y_hat1_test"])
    pp2 = per_protein_pearson(y_te, res["y_hat2_test"])
    ax.scatter(pp1, pp2, s=14, alpha=0.55, c="#9467bd", linewidths=0)
    lims = [min(pp1.min(), pp2.min()) - 0.02, max(pp1.max(), pp2.max()) + 0.02]
    ax.plot(lims, lims, "k--", lw=1.2, alpha=0.4, label="NN1 = NN2")
    ax.set_xlabel("NN1 per-protein PCC")
    ax.set_ylabel("NN2 per-protein PCC")
    ax.set_title("Figure 6b: Per-Protein PCC – NN1 vs NN2")
    ax.legend(fontsize=9)

    plt.suptitle("Figure 6: Model Comparison", fontsize=14, y=1.02)
    plt.tight_layout()
    path = os.path.join(out_dir, "plot_model_comparison.png")
    plt.savefig(path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"  Saved: {path}")


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 7: RESULTS SUMMARY
# ═════════════════════════════════════════════════════════════════════════════

def print_summary_table(res):
    """Print a formatted results table showing model CV and test performance."""
    cv_df    = res["cv_df"]
    mean_pcc = cv_df["pcc_val"].mean()
    std_pcc  = cv_df["pcc_val"].std() if len(cv_df) > 1 else float("nan")
    mean_mse = cv_df["mse_val"].mean()
    pcc_test = res.get("pcc_test", float("nan"))
    mse_test = res.get("mse_test", float("nan"))
    feat_dim = res.get("n_svd", "?")

    print("\n" + "=" * 75)
    print("  RESULTS SUMMARY  –  LightGBM + NN1 (BiGRU) + NN2 (Dense→BiGRU)")
    print("=" * 75)
    print(f"  {'Metric':<35} {'Value':>10}  Notes")
    print("  " + "-" * 73)
    print(f"  {'CV Val PCC  (mean ± std)':<35} {mean_pcc:>8.4f}  "
          f"± {std_pcc:.4f} across {len(cv_df)} {'fold' if len(cv_df) == 1 else 'folds'}")
    print(f"  {'CV Val MSE  (mean)':<35} {mean_mse:>10.5f}")
    print(f"  {'Train PCC   (full train set)':<35} {res['pcc_train']:>10.4f}  "
          f"(overfitting gap = {res['pcc_train'] - mean_pcc:.4f})")
    if not np.isnan(pcc_test):
        print("  " + "-" * 73)
        print(f"  {'Test PCC    (held-out test set)':<35} {pcc_test:>10.4f}  "
              f"(gap vs CV = {pcc_test - mean_pcc:+.4f})")
        print(f"  {'Test MSE    (held-out test set)':<35} {mse_test:>10.5f}")
    print("  " + "-" * 73)
    print(f"  {'Total input feature dim (NN1)':<35} {feat_dim:>10}")
    print("=" * 75)


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 8: CLI AND MAIN
# ═════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="CITEseq Pipeline – LightGBM + BiGRU Neural Network Ensemble",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Supported input formats (auto-detected from file extension):
  .h5 / .hdf5   Kaggle competition HDF5 or plain HDF5 DataFrame
  .csv / .tsv   Dense matrix (rows=cells, cols=features, with header + index)
  .npz          Scipy sparse matrix (scipy.sparse.save_npz)
  .npy          NumPy dense array (numpy.save)

Examples:
  # Kaggle competition files
  python citeseq_pipeline.py \\
      --train_inputs  data/train_cite_inputs.h5  \\
      --train_targets data/train_cite_targets.h5 \\
      --test_inputs   data/test_cite_inputs.h5   \\
      --metadata      data/metadata.csv          \\
      --eval_ids      data/evaluation_ids.csv    \\
      --output_dir    ./outputs

  # CSV files
  python citeseq_pipeline.py \\
      --train_inputs  data/X_train.csv \\
      --train_targets data/y_train.csv \\
      --test_inputs   data/X_test.csv  \\
      --output_dir    ./outputs

  # NumPy / scipy sparse files
  python citeseq_pipeline.py \\
      --train_inputs  data/X_train.npz \\
      --train_targets data/y_train.npy \\
      --test_inputs   data/X_test.npz  \\
      --output_dir    ./outputs
"""
    )
    # Required data files
    p.add_argument("--train_inputs",  type=str, required=True,
                   help="Training input features (.h5, .hdf5, .csv, .tsv, .npz, .npy)")
    p.add_argument("--train_targets", type=str, required=True,
                   help="Training targets (.h5, .hdf5, .csv, .tsv, .npz, .npy)")
    p.add_argument("--test_inputs",   type=str, required=True,
                   help="Test input features — same format as train_inputs")
    p.add_argument("--test_targets",  type=str, default=None,
                   help="Optional test targets — when provided, unlocks real test PCC/MSE "
                        "and diagnostic plots (per-target PCC, scatter, residuals, model comparison)")
    p.add_argument("--metadata",      type=str, default=None,
                   help="Optional CSV with a 'cell_id' column for row annotations")
    p.add_argument("--eval_ids",      type=str, default=None,
                   help="Optional evaluation_ids.csv (Kaggle format) to filter submission rows")
    p.add_argument("--output_dir",    type=str, default="./citeseq_outputs",
                   help="Directory to write all output files (default: ./citeseq_outputs)")
    # Feature engineering
    p.add_argument("--n_hvg",   type=int, default=4000,
                   help="HVGs to retain before SVD/PCA (default: 4000)")
    p.add_argument("--n_svd",   type=int, default=64,
                   help="SVD components for Paths 1 & 3 (default: 64)")
    p.add_argument("--n_corr",  type=int, default=200,
                   help="Top target-correlated genes for Path 2 (default: 200)")
    p.add_argument("--n_pca",   type=int, default=32,
                   help="PCA components on top of TSVD in Path 3 (default: 32)")
    # Training
    p.add_argument("--epochs",      type=int, default=5,
                   help="Full-training epochs per NN (default: 5)")
    p.add_argument("--batch_size",  type=int, default=256,
                   help="Mini-batch size (default: 256)")
    # Misc
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    global SEED
    SEED = args.seed
    np.random.seed(SEED)

    # ── Output directory ──────────────────────────────────────────────────────
    out_dir = args.output_dir
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    print(f"\n{'='*62}")
    print(f"  CITEseq Pipeline  –  NeurIPS 2022")
    print(f"  Model: LightGBM + NN1 (BiGRU) + NN2 (Dense→BiGRU) Ensemble")
    print(f"  Output directory: {out_dir}")
    print(f"{'='*62}\n")

    t0 = time.time()

    # ── 1. Data Loading ───────────────────────────────────────────────────────
    print("[1/5] Loading data...")
    D = load_data(args)
    print(f"  Data loaded in {time.time()-t0:.1f}s")

    # ── 2. Feature Engineering (three paths) ─────────────────────────────────
    print(f"\n[2/5] Feature engineering "
          f"(n_hvg={args.n_hvg}, n_svd={args.n_svd}, "
          f"n_corr={args.n_corr}, n_pca={args.n_pca})...")
    F_tr, F_te, F1_tr, F1_te, fe_info = build_multi_features(
        D["X_train"], D["X_test"], D["y_train"],
        n_hvg=args.n_hvg, n_svd=args.n_svd,
        n_corr=args.n_corr, n_pca=args.n_pca,
    )

    # ── 3. LightGBM stage ────────────────────────────────────────────────────
    print(f"\n[3/5] LightGBM stage (Path-1 features → predictions → TSVD → zscore)...")
    L_tr, L_te, lgbm_info = train_lgbm_stage(
        F1_tr, F1_te, D["y_train"], y_te=D["y_test"]
    )

    # ── 4. Neural Network Ensemble ────────────────────────────────────────────
    print(f"\n[4/5] Neural network ensemble "
          f"(NN1 + NN2, {args.epochs} epochs, pseudo-labeling)...")
    model_res = train_nn_pipeline(
        F_tr, F_te, L_tr, L_te,
        D["y_train"], y_te=D["y_test"],
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
    model_res["lgbm_info"] = lgbm_info

    # ── 5. Plots and Submission ───────────────────────────────────────────────
    print(f"\n[5/5] Generating plots and submission file...")
    plot_cv_mse_pcc(model_res["cv_df"], out_dir)
    plot_training_curves(model_res["history_nn1"], model_res["history_nn2"], out_dir)

    if D["y_test"] is not None:
        plot_per_protein_pcc(D["y_test"], model_res["y_hat_test"], D["prot_names"], out_dir)
        plot_prediction_scatter(D["y_test"], model_res["y_hat_test"], D["prot_names"], out_dir)
        plot_residuals(D["y_test"], model_res["y_hat_test"], out_dir)
        plot_model_comparison(D["y_test"], model_res, D["prot_names"], out_dir)
    else:
        print("  (Per-target PCC, scatter, residual, and model-comparison "
              "plots require --test_targets; skipped)")

    sub_path = os.path.join(out_dir, "submission.csv")
    make_submission(
        model_res["y_hat_test"],
        D["prot_names"],
        D["meta_test"],
        D.get("eval_ids"),
        sub_path,
    )

    # ── Final summary ─────────────────────────────────────────────────────────
    print_summary_table(model_res)
    print(f"\n  Total runtime: {time.time()-t0:.1f}s")
    print(f"  All outputs written to: {out_dir}/\n")


if __name__ == "__main__":
    main()
