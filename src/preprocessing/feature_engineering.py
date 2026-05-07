"""
Feature scaling and engineering for CIC-MalMem2022.
Saves scaler to disk for use during inference.

Design principles
-----------------
* No per-column statistical transforms (log/zscore/percentile for every column
  explodes dimensionality and causes overfitting).
* Domain-driven ratio, anomaly, interaction and domain features only.
* RobustScaler — handles memory-forensics outliers better than StandardScaler.
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.preprocessing import RobustScaler


# ── Constants ────────────────────────────────────────────────────────────────
MODELS_DIR  = Path(__file__).resolve().parents[2] / "models"
SCALER_PATH = MODELS_DIR / "scaler.pkl"


# ── Feature groups ────────────────────────────────────────────────────────────

def add_ratio_features(X: pd.DataFrame) -> pd.DataFrame:
    """Normalise counts by process count to capture per-process anomalies."""
    X = X.copy()
    nproc        = X.get("pslist.nproc", pd.Series(1, index=X.index)) + 1e-6
    avg_threads  = X.get("pslist.avg_threads", pd.Series(1, index=X.index)) + 1e-6

    if "dlllist.ndlls" in X.columns:
        X["dlls_per_proc"]     = X["dlllist.ndlls"] / nproc
    if "dlllist.avg_dlls_per_proc" in X.columns:
        X["dlls_per_thread"]   = X["dlllist.avg_dlls_per_proc"] / avg_threads

    if "handles.nhandles" in X.columns:
        X["handles_per_proc"]  = X["handles.nhandles"] / nproc
    if "handles.avg_handles_per_proc" in X.columns:
        X["handles_per_thread"]= X["handles.avg_handles_per_proc"] / avg_threads

    if "svcscan.nservices" in X.columns:
        X["services_per_proc"] = X["svcscan.nservices"] / nproc

    if "modules.nmodules" in X.columns:
        X["modules_per_proc"]  = X["modules.nmodules"] / nproc

    if "callbacks.ncallbacks" in X.columns:
        X["callbacks_per_proc"]= X["callbacks.ncallbacks"] / nproc

    return X


def add_anomaly_features(X: pd.DataFrame) -> pd.DataFrame:
    """
    Binary/score features that flag statistical outliers.
    Thresholds are computed from the passed-in data (train-time) so they are
    consistent; during inference the same transformed column is used directly.
    """
    X = X.copy()

    for col, name in [
        ("handles.nhandles",    "high_handle_count"),
        ("pslist.avg_threads",  "high_thread_count"),
        ("dlllist.ndlls",       "high_dll_count"),
    ]:
        if col in X.columns:
            threshold = X[col].quantile(0.95)
            X[name] = (X[col] > threshold).astype(np.int8)

    if "malfind.ninjections" in X.columns:
        X["has_injections"] = (X["malfind.ninjections"] > 0).astype(np.int8)

    # Hidden-process score: sum of all psxview "not_in_*" columns
    psxview_cols = [c for c in X.columns if c.startswith("psxview.not_in_")]
    if psxview_cols:
        X["hidden_process_score"] = X[psxview_cols].sum(axis=1)

    # LDR module anomaly score
    ldr_cols = [c for c in X.columns if c.startswith("ldrmodules.not_in_")]
    if ldr_cols:
        X["ldr_anomaly_score"] = X[ldr_cols].sum(axis=1)

    return X


def add_interaction_features(X: pd.DataFrame) -> pd.DataFrame:
    """Pairwise/multiplicative interactions between key behavioural signals."""
    X = X.copy()

    nproc       = X.get("pslist.nproc")
    avg_threads = X.get("pslist.avg_threads")
    nhandles    = X.get("handles.nhandles")
    ndlls       = X.get("dlllist.ndlls")
    nmodules    = X.get("modules.nmodules")

    if nproc is not None and avg_threads is not None and nhandles is not None:
        X["process_complexity"] = nproc * avg_threads * np.log1p(nhandles)

    if ndlls is not None and nhandles is not None and nmodules is not None:
        X["memory_footprint"] = np.log1p(ndlls + nhandles + nmodules)

    if "svcscan.nservices" in X.columns and "svcscan.process_services" in X.columns:
        X["service_interaction"] = (
            X["svcscan.nservices"] * X["svcscan.process_services"]
        )

    # Handle-type diversity: fraction of total handles held by non-standard types
    handle_type_cols = [
        c for c in X.columns
        if c.startswith("handles.n") and c != "handles.nhandles"
    ]
    if handle_type_cols and "handles.nhandles" in X.columns:
        X["handle_diversity"] = (
            X[handle_type_cols].sum(axis=1) / (X["handles.nhandles"] + 1e-6)
        )

    return X


def add_log_features(X: pd.DataFrame) -> pd.DataFrame:
    """
    Log-transform a curated set of high-skew count columns.
    Much narrower than transforming every numeric column.
    """
    X = X.copy()
    skewed_cols = [
        "handles.nhandles", "dlllist.ndlls", "modules.nmodules",
        "svcscan.nservices", "callbacks.ncallbacks",
        "malfind.ninjections", "pslist.nproc",
    ]
    for col in skewed_cols:
        if col in X.columns:
            X[f"{col}_log"] = np.log1p(X[col].clip(lower=0))
    return X


def add_domain_features(X: pd.DataFrame) -> pd.DataFrame:
    """Domain-specific signals known to correlate with fileless malware."""
    X = X.copy()

    # Injection uniqueness ratio
    if "malfind.ninjections" in X.columns and "malfind.uniqueInjections" in X.columns:
        X["injection_ratio"] = (
            X["malfind.uniqueInjections"] / (X["malfind.ninjections"] + 1e-6)
        )

    # Process hiding composite score
    hide_cols = ["psxview.not_in_pslist", "psxview.not_in_eprocess_pool"]
    present   = [c for c in hide_cols if c in X.columns]
    if present:
        X["process_hiding_score"] = X[present].sum(axis=1)

    # Suspicious kernel/FS drivers
    drv_cols = ["svcscan.kernel_drivers", "svcscan.fs_drivers"]
    present  = [c for c in drv_cols if c in X.columns]
    if present:
        X["suspicious_drivers"] = X[present].sum(axis=1)

    # Handle-leakage proxy (mutants + sections are typical IoCs)
    leak_cols = ["handles.nmutant", "handles.nsection"]
    present   = [c for c in leak_cols if c in X.columns]
    if present:
        X["handle_leakage"] = X[present].sum(axis=1)

    # Thread anomaly ratio
    if "handles.nthread" in X.columns and "pslist.avg_threads" in X.columns:
        X["thread_anomaly"] = X["handles.nthread"] / (X["pslist.avg_threads"] + 1e-6)

    return X


# ── Pipeline ──────────────────────────────────────────────────────────────────

def engineer_features(X: pd.DataFrame) -> pd.DataFrame:
    """Apply all feature engineering transformations in sequence."""
    print(f"[engineer_features] Starting with {X.shape[1]} features")

    X = add_ratio_features(X)
    print(f"[engineer_features] After ratios        : {X.shape[1]} features")

    X = add_anomaly_features(X)
    print(f"[engineer_features] After anomalies     : {X.shape[1]} features")

    X = add_interaction_features(X)
    print(f"[engineer_features] After interactions  : {X.shape[1]} features")

    X = add_log_features(X)
    print(f"[engineer_features] After log transforms: {X.shape[1]} features")

    X = add_domain_features(X)
    print(f"[engineer_features] After domain feats  : {X.shape[1]} features")

    # Sanitise
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

    print(f"[engineer_features] Final feature count : {X.shape[1]}")
    return X


def fit_scaler(X_train: pd.DataFrame) -> RobustScaler:
    """Fit RobustScaler on training data."""
    scaler = RobustScaler()
    scaler.fit(X_train)
    print(f"[fit_scaler] Scaler fitted on {X_train.shape[0]:,} samples ✓")
    return scaler


def transform(scaler: RobustScaler, X: pd.DataFrame) -> np.ndarray:
    """Apply fitted scaler to a feature matrix."""
    return scaler.transform(X)


def save_scaler(scaler: RobustScaler, path: Path = SCALER_PATH) -> None:
    """Persist scaler to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, path)
    print(f"[save_scaler] Saved to {path} ✓")


def load_scaler(path: Path = SCALER_PATH) -> RobustScaler:
    """Load scaler from disk."""
    if not path.exists():
        raise FileNotFoundError(f"Scaler not found at: {path}")
    scaler = joblib.load(path)
    print(f"[load_scaler] Loaded from {path} ✓")
    return scaler


def fit_transform_save(X_train: pd.DataFrame,
                       X_test:  pd.DataFrame):
    """
    Full pipeline: engineer → fit scaler on train → transform both splits → save.
    Returns (X_train_scaled, X_test_scaled, scaler).
    """
    X_train_eng = engineer_features(X_train)
    X_test_eng  = engineer_features(X_test)

    scaler         = fit_scaler(X_train_eng)
    X_train_scaled = transform(scaler, X_train_eng)
    X_test_scaled  = transform(scaler, X_test_eng)
    save_scaler(scaler)

    print(f"[fit_transform_save] Train scaled: {X_train_scaled.shape}")
    print(f"[fit_transform_save] Test  scaled: {X_test_scaled.shape}")
    return X_train_scaled, X_test_scaled, scaler


# ── Quick test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from src.preprocessing.data_loader import run_pipeline
    X_train, X_test, y_train, y_test = run_pipeline()
    X_train_sc, X_test_sc, scaler = fit_transform_save(X_train, X_test)
    print("\n=== Feature engineering complete ===")
    print(f"Train mean (should be ~0): {X_train_sc.mean():.4f}")
    print(f"Train std  (should be ~1): {X_train_sc.std():.4f}")