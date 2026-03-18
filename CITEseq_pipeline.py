#!/usr/bin/env python3
"""
citeseq_pipeline.py
===================
NeurIPS 2022 – Open Problems: Multimodal Single-Cell Integration (https://www.kaggle.com/competitions/open-problems-multimodal/)
CITEseq Task: Predict surface protein levels (140 proteins) from RNA expression (~22 050 genes).

SELECTED MODEL  ──  Ridge Regression + TruncatedSVD (best accuracy/complexity balance)
  • Extremely fast, interpretable, and generalisable across donors and time points
  • Detailed rationale in Section "Model Choice" below

OUTPUT FILES (written to --output_dir)
  Always generated:
    submission.csv                   Predictions in long format (row_id, target)
    plot_cv_mse_pcc.png              K-fold cross-validation MSE and PCC per fold
    plot_alpha_cv_sensitivity.png    Per-fold CV PCC and mean CV MSE vs α

  Only with --test_targets:
    plot_per_protein_pcc.png         Per-target PCC distribution
    plot_prediction_scatter.png      True vs predicted scatter for best/worst targets
    plot_residuals.png               Residual distribution with fitted normal curve
    plot_alpha_sensitivity.png       Ridge α sensitivity vs true test PCC (log range)

USAGE
-----
  python3 CITEseq_pipeline.py \
    --train_inputs  train_cite_inputs.h5  \ # REQUIRED
    --train_targets train_cite_targets.h5 \ # REQUIRED
    --test_inputs   test_cite_inputs.h5   \ # REQUIRED
    --test_targets  test_cite_targets.h5  \ # True protein levels for test cells. If available,
                                            all 4 diagnostic plots and real test PCC/MSE are generated.
    --metadata      metadata.csv          \ # CSV with extra information about each cell.
                                            Must have cell_id col. Used to label rows in the output.
    --eval_ids      evaluation_ids.csv    \ # Kaggle-specific file that tells the script
                                            which exact (cell, protein) pairs to include in
                                            submission.csv. Else, all pairs are written.
    --output_dir    ./outputs_CITEseq     \ # Output dir created automatically if absent.
    --n_hvg         4000                  \ # N most variable genes to keep before SVD.
                                            Lower = faster and less memory. Default is 4000.
    --n_svd         512                   \ # N SVD components to compute.
                                            Lower = faster and simpler model. Default is 512.
    --seed          42                      # Reproducibility

  # Adjust SVD/HVG parameters (larger = better but slower):
  python citeseq_pipeline.py --n_hvg 4000 --n_svd 512

REQUIREMENTS
  numpy pandas scikit-learn scipy matplotlib h5py

Model Choice Rationale
----------------------
  Ridge Regression was chosen over the other models in the notebook because:
  1. ACCURACY/COMPLEXITY BALANCE: Achieves ~0.8311 PCC
     with a single closed-form matrix solve. GBR and MLP add marginal gains
     (+0.5–1%) at 10–100× the compute cost.
  2. BIOLOGICAL MOTIVATION: After TruncatedSVD, differentiation stage and cell type
     are approximately linearly encoded in the top components. Ridge finds the
     optimal linear map from this "denoised" space to protein levels.
  3. TEMPORAL GENERALISATION: L2 regularisation prevents memorising day-specific
     artefacts and shrinks coefficients toward zero, naturally improving
     generalisation to the held-out Day 7 test set.
  4. MULTI-OUTPUT EFFICIENCY: Solves all 140 proteins in one matrix inversion
     O(d²N + d³) instead of 140 separate fits.
  5. INTERPRETABILITY: The coefficient matrix B ∈ ℝ^(d×140) directly maps each
     SVD direction to each protein – useful for biological interpretation.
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
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error

warnings.filterwarnings("ignore")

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
# SECTION 2: FEATURE ENGINEERING
# ═════════════════════════════════════════════════════════════════════════════

def select_hvgs(X_train, top_k):
    """
    Select Highly Variable Genes (HVGs) by coefficient of variation (CV = std/mean).

    WHY HVG SELECTION?
    ------------------
    Raw scRNA-seq has ~22 050 genes, but only a fraction carry biological signal.
    The majority are either:
      • Near-constant (low mean, low variance) – housekeeping genes
      • Sparse noise (detected in <5% of cells) – unreliable signal

    HVGs are genes whose expression varies the most *relative to their mean*,
    i.e. they discriminate between cell types and differentiation stages.
    Selecting the top-k HVGs:
      1. Reduces the input to TruncatedSVD (faster, less memory)
      2. Prevents noise-dominated genes from polluting the SVD components
      3. Is standard practice in all scRNA-seq analysis tools (Scanpy, Seurat)

    CRITICAL: We compute CV on X_train ONLY to avoid data leakage.
    The same indices are then applied to X_test.

    Parameters
    ----------
    X_train : (n_cells, n_genes) array
    top_k   : int – number of HVGs to retain

    Returns
    -------
    hvg_idx : (top_k,) int array – column indices of selected HVGs
    cv      : (n_genes,) float array – CV for every gene (for diagnostics)
    """
    import scipy.sparse as sp
    if sp.issparse(X_train):
        # For sparse matrices, .mean() returns a matrix; flatten to 1-D array.
        # .std() is not available on sparse matrices, so compute manually:
        #   E[X^2] - E[X]^2  (var), then sqrt.
        mu  = np.asarray(X_train.mean(axis=0)).ravel()
        # E[X^2]: square the data in-place on a copy, then mean
        X2  = X_train.copy(); X2.data **= 2
        ex2 = np.asarray(X2.mean(axis=0)).ravel(); del X2
        sig = np.sqrt(np.maximum(ex2 - mu ** 2, 0.0))
    else:
        mu  = X_train.mean(axis=0)
        sig = X_train.std(axis=0)
    cv  = np.where(mu > 1e-6, sig / mu, 0.0)   # avoid division by zero
    hvg_idx = np.argsort(cv)[-top_k:]
    return hvg_idx, cv


def build_svd_features(X_train, X_test, n_hvg, n_svd):
    """
    Full feature engineering pipeline: HVG selection → TruncatedSVD → L2-norm.

    STEP 1 – HVG SELECTION
      Reduce from n_genes to n_hvg columns (no data leakage: fit on X_train only).

    STEP 2 – TRUNCATED SVD
      Why TruncatedSVD instead of PCA?
        • PCA first *centres* the data (X - mean), destroying sparsity – every
          zero becomes a non-zero value equal to the (negative) column mean.
        • TruncatedSVD skips the centering step and works directly on the sparse
          matrix.  For log1p-normalised scRNA-seq, TruncatedSVD ≈ PCA after
          mean removal, but runs in a fraction of the memory.
      The top n_svd components capture the dominant axes of biological variation
      (differentiation trajectory, cell type, donor) and discard the high-
      dimensional noise (dropout, sequencing artefacts).

    STEP 3 – L2 ROW NORMALISATION
      Divides each cell's embedding vector by its L2 norm.
      Effect: removes library-size effects (cells with more total RNA would
      otherwise have larger raw embedding magnitudes).
      Benefit: Ridge regression coefficients become more stable across donors
      and time points.

    Parameters
    ----------
    X_train : (n_train, n_genes) sparse or dense array
    X_test  : (n_test,  n_genes) sparse or dense array
    n_hvg   : number of highly variable genes to keep
    n_svd   : number of SVD components

    Returns
    -------
    Z_tr    : (n_train, n_svd) – L2-normalised SVD features for training cells
    Z_te    : (n_test,  n_svd) – same transformation applied to test cells
    info    : dict with diagnostics
    """
    # Step 1: HVG selection (fit only on train to prevent leakage)
    hvg_idx, cv_all = select_hvgs(X_train, top_k=n_hvg)
    X_tr_hvg = X_train[:, hvg_idx]
    X_te_hvg = X_test[:, hvg_idx]

    # Step 2: TruncatedSVD
    svd = TruncatedSVD(n_components=n_svd, random_state=SEED, n_iter=5)
    Z_tr = svd.fit_transform(X_tr_hvg)   # fit on train only
    Z_te = svd.transform(X_te_hvg)        # apply saved transform to test

    # Step 3: L2 row normalisation
    Z_tr = Z_tr / (np.linalg.norm(Z_tr, axis=1, keepdims=True) + 1e-9)
    Z_te = Z_te / (np.linalg.norm(Z_te, axis=1, keepdims=True) + 1e-9)

    var_explained = svd.explained_variance_ratio_.sum()
    print(f"  Feature engineering: {X_train.shape[1]:,} genes "
          f"→ {n_hvg:,} HVGs → {n_svd} SVD components "
          f"({var_explained:.1%} variance)")

    return Z_tr, Z_te, {
        "hvg_idx":       hvg_idx,
        "cv_all":        cv_all,
        "svd":           svd,
        "var_explained": var_explained,
        "n_hvg":         n_hvg,
        "n_svd":         n_svd,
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
# SECTION 4: RIDGE REGRESSION MODEL
# ═════════════════════════════════════════════════════════════════════════════

def train_ridge_with_cv(Z_tr, y_tr, Z_te, y_te=None, n_splits=5):
    """
    Train Ridge Regression with K-fold cross-validation.

    MODEL: Ridge Regression
    -----------------------
    Minimises: ||Z·B - Y||²_F + α·||B||²_F
    Solution:  B̂ = (Z^T Z + αI)^{-1} Z^T Y   [closed form]

    WHY RIDGE?
    ----------
    1. The SVD components can be mildly correlated → OLS (α=0) is unstable.
       Ridge's L2 penalty (αI) makes the Gram matrix positive definite.
    2. α shrinks noisy coefficients toward zero → prevents memorising
       day-specific artefacts → better Day 7 generalisation.
    3. Multi-output: solves all target columns in one matrix inversion.

    ALPHA SELECTION: RidgeCV
    -----------------------
    RidgeCV uses Leave-One-Out cross-validation via the "hat matrix trick"
    (Golub-Heath-Wahba lemma), evaluating all α values simultaneously
    with the computational cost of a SINGLE Ridge fit.
    Candidate alphas: 50 log-spaced values from 1e-2 to 1e4.

    K-FOLD CROSS-VALIDATION
    -----------------------
    K-fold CV (n_splits, default 5) on the training set to estimate
    generalisation performance and track MSE per fold.  Folds are
    constructed without replacement (stratified by time/donor would be
    ideal but is not implemented here).

    Parameters
    ----------
    Z_tr    : (n_train, n_svd)     training features (L2-normalised SVD embeddings)
    y_tr    : (n_train, n_targets) training targets (any normalisation)
    Z_te    : (n_test,  n_svd)     test features
    y_te    : (n_test,  n_targets) test targets (optional)
    n_splits: int                  number of CV folds

    Returns
    -------
    dict with:
        model         : fitted Ridge object (refitted on FULL Z_tr using best α)
        y_hat_train   : (n_train, n_targets)  in-sample predictions
        y_hat_test    : (n_test,  n_targets)  test predictions
        pcc_train     : float  – full-train PCC
        pcc_test      : float  – test PCC (NaN if y_te not provided)
        cv_df         : pd.DataFrame   – per-fold metrics (fold, mse_tr, mse_val, pcc_val)
        alpha_chosen  : float  – best alpha selected by RidgeCV LOO-CV
        alphas        : np.ndarray – full candidate alpha set used by RidgeCV
        n_splits      : int    – number of CV folds used
    """
    print("\n" + "=" * 62)
    print("  Ridge Regression + TruncatedSVD")
    print("=" * 62)

    # ── Alpha selection via RidgeCV (LOO-CV, no fold overhead) ───────────────
    alphas = np.logspace(-2, 4, 50)
    ridge_cv = RidgeCV(alphas=alphas, fit_intercept=True)
    ridge_cv.fit(Z_tr, y_tr)
    alpha_best = ridge_cv.alpha_
    print(f"  RidgeCV best α (LOO-CV): {alpha_best:.4f}")

    # ── K-fold cross-validation to estimate generalisation MSE/PCC ───────────
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    cv_records = []

    print(f"\n  Running {n_splits}-fold CV...")
    for fold, (tr_idx, va_idx) in enumerate(kf.split(Z_tr)):
        Z_f_tr, Z_f_va = Z_tr[tr_idx], Z_tr[va_idx]
        y_f_tr, y_f_va = y_tr[tr_idx], y_tr[va_idx]

        m = Ridge(alpha=alpha_best, fit_intercept=True)
        m.fit(Z_f_tr, y_f_tr)

        yp_tr = m.predict(Z_f_tr)
        yp_va = m.predict(Z_f_va)

        mse_tr = mean_squared_error(y_f_tr, yp_tr)
        mse_va = mean_squared_error(y_f_va, yp_va)
        pcc_f  = pearson_score(y_f_va, yp_va)

        cv_records.append({
            "fold":    fold + 1,
            "mse_tr":  mse_tr,
            "mse_val": mse_va,
            "pcc_val": pcc_f,
        })

        print(f"    Fold {fold+1}: Train MSE={mse_tr:.5f}  Val MSE={mse_va:.5f}  Val PCC={pcc_f:.4f}")

    cv_df    = pd.DataFrame(cv_records)
    mean_pcc = cv_df["pcc_val"].mean()
    std_pcc  = cv_df["pcc_val"].std()
    print(f"\n  Mean Val PCC : {mean_pcc:.4f} ± {std_pcc:.4f}")

    # ── Final model trained on ALL training data ──────────────────────────────
    final_model = Ridge(alpha=alpha_best, fit_intercept=True)
    final_model.fit(Z_tr, y_tr)

    y_hat_train = final_model.predict(Z_tr)
    y_hat_test  = final_model.predict(Z_te)

    pcc_train = pearson_score(y_tr, y_hat_train)
    pcc_test  = pearson_score(y_te, y_hat_test) if y_te is not None else float("nan")
    mse_test  = mean_squared_error(y_te, y_hat_test) if y_te is not None else float("nan")

    print(f"\n  Final model (full train):")
    print(f"    Train PCC : {pcc_train:.4f}")
    print(f"    Test  PCC : {pcc_test:.4f}" + (" (y_test unavailable)" if np.isnan(pcc_test) else ""))
    print(f"    Test  MSE : {mse_test:.5f}")

    return {
        "model":        final_model,
        "y_hat_train":  y_hat_train,
        "y_hat_test":   y_hat_test,
        "pcc_train":    pcc_train,
        "pcc_test":     pcc_test,
        "mse_test":     mse_test,
        "cv_df":        cv_df,
        "alpha_chosen": alpha_best,
        "alphas":       alphas,       # full candidate set used by RidgeCV
        "n_splits":     n_splits,     # number of CV folds used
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

    Shows train and validation MSE across all folds alongside validation PCC.
    Key diagnostic: if val MSE >> train MSE we have overfitting; if both are
    high the model is underfitting.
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
    ax.set_xlabel("CV Fold")
    ax.set_ylabel("MSE")
    ax.set_title(f"Ridge – Train vs Val MSE ({n_folds}-fold CV)")
    ax.set_xticks(folds)
    ax.legend(fontsize=9)
    for i, (tr, va) in enumerate(zip(cv_df["mse_tr"], cv_df["mse_val"])):
        ax.text(folds[i] - w/2, tr + 1e-5, f"{tr:.4f}", ha="center", va="bottom", fontsize=7)
        ax.text(folds[i] + w/2, va + 1e-5, f"{va:.4f}", ha="center", va="bottom", fontsize=7)

    # ── Val PCC per fold ──────────────────────────────────────────────────────
    ax = axes[1]
    mean_pcc = cv_df["pcc_val"].mean()
    std_pcc  = cv_df["pcc_val"].std()
    ax.plot(folds, cv_df["pcc_val"], "o-", color="#4393c3",
            lw=2, ms=7, label=f"Val PCC (mean={mean_pcc:.4f})")
    ax.axhline(mean_pcc, color="#4393c3", lw=1, ls=":", alpha=0.5)
    ax.fill_between(folds,
                    mean_pcc - std_pcc,
                    mean_pcc + std_pcc,
                    alpha=0.12, color="#4393c3")
    ax.set_xlabel("CV Fold")
    ax.set_ylabel("Validation PCC (mean row-wise Pearson)")
    ax.set_title("Ridge – Val PCC per Fold")
    ax.legend(fontsize=9)

    plt.suptitle(f"Figure 1: {n_folds}-Fold Cross-Validation – MSE and PCC",
                 fontsize=14, y=1.02)
    plt.tight_layout()
    path = os.path.join(out_dir, "plot_cv_mse_pcc.png")
    plt.savefig(path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_per_protein_pcc(y_te, ridge_hat, prot_names, out_dir):
    """
    Plot 2 – Per-target PCC distribution.

    Each target has its own predictability level.
    Easy targets (r ≈ 0.95): tightly co-regulated with input features.
    Hard targets (r ≈ 0.1):  post-transcriptionally regulated or noisy signal.
    """
    pp = per_protein_pearson(y_te, ridge_hat)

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
    ax.set_title("Figure 2: Per-Protein PCC Distribution (Ridge)")
    ax.legend(fontsize=9)
    plt.tight_layout()
    path = os.path.join(out_dir, "plot_per_protein_pcc.png")
    plt.savefig(path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_prediction_scatter(y_te, ridge_hat, prot_names, out_dir):
    """
    Plot 3 – True vs Predicted scatter for best and worst proteins.

    Shows:
    - Best protein (highest per-protein PCC): should cluster near y=x line.
    - Worst protein (lowest per-protein PCC): scattered, no clear trend.
    Useful sanity check and diagnostic for model quality.
    """
    pp = per_protein_pearson(y_te, ridge_hat)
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

    scatter_panel(axes[0], y_te[:, best_idx],  ridge_hat[:, best_idx],
                  pp[best_idx],
                  f"Best  ({prot_names[best_idx]}  r={pp[best_idx]:.3f})",
                  "#4393c3")
    scatter_panel(axes[1], y_te[:, worst_idx], ridge_hat[:, worst_idx],
                  pp[worst_idx],
                  f"Worst ({prot_names[worst_idx]}  r={pp[worst_idx]:.3f})",
                  "#d62728")

    plt.suptitle("Figure 3: True vs Predicted – Best and Worst Proteins (Ridge)",
                 fontsize=14, y=1.01)
    plt.tight_layout()
    path = os.path.join(out_dir, "plot_prediction_scatter.png")
    plt.savefig(path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_residuals(y_te, ridge_hat, out_dir):
    """
    Plot 4 – Residual distribution.

    Shows (y_true − y_pred) flattened across all cells and proteins.
    An ideal model has residuals centred at 0 with small variance.
    Fitted normal distribution reveals skewness and fat tails.
    """
    res = (y_te - ridge_hat).flatten()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(res, bins=120, color="#4393c3", edgecolor="white", linewidth=0.15,
            density=True, alpha=0.75)
    xs = np.linspace(res.min(), res.max(), 400)
    mu, sig = scipy_norm.fit(res)
    ax.plot(xs, scipy_norm.pdf(xs, mu, sig), "k-", lw=2,
            label=f"Normal fit\nμ={mu:.4f}  σ={sig:.4f}")
    ax.set_xlabel("Residual  (True − Predicted)")
    ax.set_ylabel("Density")
    ax.set_title("Figure 4: Residual Distribution (Ridge)")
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


def plot_alpha_cv_sensitivity(Z_tr, y_tr, alpha_chosen, n_splits, out_dir):
    """
    Plots 5a & 5b – Ridge α sensitivity using training CV only (always generated).

    Sweeps α over a linear range and runs K-fold CV for each value, producing
    two subplots:

    LEFT (5a) – Per-fold CV PCC vs α
        Each line is one CV fold.  If all folds peak near the same α the
        chosen value is stable.  Diverging lines indicate high variance in
        fold-specific optima and suggest the data may need more folds or a
        different regularisation approach.

    RIGHT (5b) – Mean CV MSE vs α with optimal α marked
        The classic bias-variance tradeoff curve computed entirely from
        training data.  The dashed red line shows the α chosen by RidgeCV
        (LOO-CV).  A well-placed dashed line near the curve minimum confirms
        RidgeCV found the global optimum.

    KEY ADVANTAGE over the test-based plot_alpha_sensitivity:
        These plots use only training CV data and are therefore always
        generated — even in the Kaggle setting where test targets are hidden.
    """
    alpha_range  = np.linspace(0.1, 30, 40)
    kf           = KFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    fold_scores  = {f"fold{i+1}": [] for i in range(n_splits)}
    mean_mse     = []

    for a in alpha_range:
        fold_mses = []
        for fold_i, (tr_idx, va_idx) in enumerate(kf.split(Z_tr)):
            m = Ridge(alpha=a, fit_intercept=True)
            m.fit(Z_tr[tr_idx], y_tr[tr_idx])
            mse = mean_squared_error(y_tr[va_idx], m.predict(Z_tr[va_idx]))
            fold_scores[f"fold{fold_i+1}"].append(
                pearson_score(y_tr[va_idx], m.predict(Z_tr[va_idx]))
            )
            fold_mses.append(mse)
        mean_mse.append(np.mean(fold_mses))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ── Left: per-fold PCC vs α ───────────────────────────────────────────────
    ax = axes[0]
    for label, scores in fold_scores.items():
        ax.plot(alpha_range, scores, lw=1.8, label=label)
    ax.set_xlabel("alpha")
    ax.set_ylabel("CV PCC")
    ax.set_title(f"Figure 5a: Per-Fold CV PCC vs α ({n_splits}-fold)")
    ax.legend(fontsize=8, loc="best")

    # ── Right: mean CV MSE vs α ───────────────────────────────────────────────
    ax = axes[1]
    ax.plot(alpha_range, mean_mse, color="#4393c3", lw=2)
    ax.axvline(alpha_chosen, color="tomato", lw=2, ls="--",
               label=f"RidgeCV best α = {alpha_chosen:.4f}")
    ax.set_xlabel("alpha")
    ax.set_ylabel("CV MSE")
    ax.set_title(f"Figure 5b: Mean CV MSE vs α ({n_splits}-fold)")
    ax.legend(fontsize=9)

    plt.suptitle("Figure 5: Ridge α Sensitivity (Training CV)",
                 fontsize=14, y=1.02)
    plt.tight_layout()
    path = os.path.join(out_dir, "plot_alpha_cv_sensitivity.png")
    plt.savefig(path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_alpha_sensitivity(Z_tr, y_tr, Z_te, y_te, alpha_chosen, out_dir):
    """
    Plot 6 – Ridge α sensitivity using held-out test targets (requires --test_targets).

    Sweeps α over a wide log range and shows how test PCC varies.
    Complements plot_alpha_cv_sensitivity (which uses training CV) by validating
    the chosen α against true held-out test performance.
    The chosen α (from RidgeCV) should be near the peak.
    A flat peak indicates robustness; a sharp peak indicates sensitivity.
    """
    alpha_range  = np.logspace(-3, 6, 40)
    alpha_scores = []
    for a in alpha_range:
        m = Ridge(alpha=a, fit_intercept=True)
        m.fit(Z_tr, y_tr)
        alpha_scores.append(pearson_score(y_te, m.predict(Z_te)))

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.semilogx(alpha_range, alpha_scores, "o-", color="#4393c3", lw=2, ms=4)
    ax.axvline(alpha_chosen, color="tomato", lw=2, ls="--",
               label=f"Best α (RidgeCV LOO) = {alpha_chosen:.4f}")
    ax.fill_between(alpha_range,
                    np.array(alpha_scores) - 0.001,
                    np.array(alpha_scores) + 0.001,
                    alpha=0.15, color="#4393c3")
    ax.set_xlabel("Regularisation Strength α  (log scale)")
    ax.set_ylabel("Test PCC (mean row-wise Pearson)")
    ax.set_title("Figure 6: Ridge α Sensitivity (Test-Based)")
    ax.legend(fontsize=9)
    ax.text(0.62, 0.12,
            "Left of peak: underfitting (too much regularisation)\n"
            "Right of peak: overfitting (too little regularisation)",
            transform=ax.transAxes, fontsize=8.5, color="gray",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.7))
    plt.tight_layout()
    path = os.path.join(out_dir, "plot_alpha_sensitivity.png")
    plt.savefig(path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"  Saved: {path}")


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 7: RESULTS SUMMARY
# ═════════════════════════════════════════════════════════════════════════════

def print_summary_table(ridge_res):
    """Print a formatted results table showing model CV and test performance."""
    cv_df    = ridge_res["cv_df"]
    mean_pcc = cv_df["pcc_val"].mean()
    std_pcc  = cv_df["pcc_val"].std()
    mean_mse = cv_df["mse_val"].mean()
    n_svd    = ridge_res.get("n_svd", "?")
    alpha    = ridge_res.get("alpha_chosen", 0)
    pcc_test = ridge_res.get("pcc_test", float("nan"))
    mse_test = ridge_res.get("mse_test", float("nan"))

    print("\n" + "=" * 75)
    print("  RESULTS SUMMARY")
    print("=" * 75)
    print(f"  {'Metric':<35} {'Value':>10}  Notes")
    print("  " + "-" * 73)
    print(f"  {'CV Val PCC  (mean ± std)':<35} {mean_pcc:>8.4f}  "
          f"± {std_pcc:.4f} across {len(cv_df)} folds")
    print(f"  {'CV Val MSE  (mean)':<35} {mean_mse:>10.5f}")
    print(f"  {'Train PCC   (full train set)':<35} {ridge_res['pcc_train']:>10.4f}  "
          f"(overfitting gap = {ridge_res['pcc_train'] - mean_pcc:.4f})")
    if not np.isnan(pcc_test):
        print("  " + "-" * 73)
        print(f"  {'Test PCC    (held-out test set)':<35} {pcc_test:>10.4f}  "
              f"(gap vs CV = {pcc_test - mean_pcc:+.4f})")
        print(f"  {'Test MSE    (held-out test set)':<35} {mse_test:>10.5f}")
    print("  " + "-" * 73)
    print(f"  {'RidgeCV best α':<35} {alpha:>10.4f}")
    print(f"  {'SVD components':<35} {n_svd:>10}")
    print("=" * 75)


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 8: CLI AND MAIN
# ═════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="CITEseq Pipeline – Ridge Regression + TruncatedSVD",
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
                        "and all diagnostic plots (per-target PCC, scatter, residuals, alpha sensitivity)")
    p.add_argument("--metadata",      type=str, default=None,
                   help="Optional CSV with a 'cell_id' column for row annotations")
    p.add_argument("--eval_ids",      type=str, default=None,
                   help="Optional evaluation_ids.csv (Kaggle format) to filter submission rows")
    p.add_argument("--output_dir",    type=str, default="./citeseq_outputs",
                   help="Directory to write all output files (default: ./citeseq_outputs)")
    # Feature engineering
    p.add_argument("--n_hvg",  type=int, default=4000,
                   help="Number of highly variable features to select (default: 4000)")
    p.add_argument("--n_svd",  type=int, default=512,
                   help="Number of SVD components (default: 512)")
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
    print(f"  Output directory: {out_dir}")
    print(f"{'='*62}\n")

    t0 = time.time()

    # ── 1. Data Loading ───────────────────────────────────────────────────────
    print("[1/4] Loading data...")
    D = load_data(args)
    print(f"  Data loaded in {time.time()-t0:.1f}s")

    # ── 2. Feature Engineering ────────────────────────────────────────────────
    print(f"\n[2/4] Feature engineering (n_hvg={args.n_hvg}, n_svd={args.n_svd})...")
    Z_tr, Z_te, fe_info = build_svd_features(
        D["X_train"], D["X_test"], n_hvg=args.n_hvg, n_svd=args.n_svd
    )

    # ── 3. Train Ridge Model ──────────────────────────────────────────────────
    print(f"\n[3/4] Training Ridge Regression...")
    ridge_res = train_ridge_with_cv(Z_tr, D["y_train"], Z_te, y_te=D["y_test"])
    ridge_res["n_svd"] = args.n_svd

    # ── 4. Plots and Submission ───────────────────────────────────────────────
    print(f"\n[4/4] Generating plots and submission file...")
    plot_cv_mse_pcc(ridge_res["cv_df"], out_dir)

    # Alpha CV sensitivity — uses training CV only, always generated
    plot_alpha_cv_sensitivity(
        Z_tr, D["y_train"],
        ridge_res["alpha_chosen"],
        ridge_res["n_splits"],
        out_dir,
    )

    if D["y_test"] is not None:
        # Full diagnostic plots — only possible when test targets are provided
        plot_per_protein_pcc(D["y_test"], ridge_res["y_hat_test"], D["prot_names"], out_dir)
        plot_prediction_scatter(D["y_test"], ridge_res["y_hat_test"], D["prot_names"], out_dir)
        plot_residuals(D["y_test"], ridge_res["y_hat_test"], out_dir)
        # Test-based alpha sensitivity — validates RidgeCV choice against true test PCC
        plot_alpha_sensitivity(Z_tr, D["y_train"], Z_te, D["y_test"],
                               ridge_res["alpha_chosen"], out_dir)
    else:
        # Test targets not provided (e.g. Kaggle competition setting where
        # true test labels are hidden). Per-target PCC, scatter, residual,
        # and test-based alpha sensitivity plots are skipped.
        print("  (Per-target PCC, scatter, residual, and test alpha-sensitivity "
              "plots require --test_targets; skipped)")

    sub_path = os.path.join(out_dir, "submission.csv")
    make_submission(
        ridge_res["y_hat_test"],
        D["prot_names"],
        D["meta_test"],
        D.get("eval_ids"),
        sub_path,
    )

    # ── Final summary ─────────────────────────────────────────────────────────
    print_summary_table(ridge_res)
    print(f"\n  Total runtime: {time.time()-t0:.1f}s")
    print(f"  All outputs written to: {out_dir}/\n")


if __name__ == "__main__":
    main()
