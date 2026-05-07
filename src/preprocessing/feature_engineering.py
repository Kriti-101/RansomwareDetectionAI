"""
Feature scaling and engineering for CIC-MalMem2022.
Saves scaler to disk for use during inference.
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.preprocessing import RobustScaler


# ── Constants ────────────────────────────────────────────────────────────────
MODELS_DIR  = Path(__file__).resolve().parents[2] / "models"
SCALER_PATH = MODELS_DIR / "scaler.pkl"


def fit_scaler(X_train: pd.DataFrame) -> RobustScaler:
    """
    Fit RobustScaler on training data.
    RobustScaler is preferred over StandardScaler for security data
    because memory forensics features often have outliers.
    """
    scaler = RobustScaler()
    scaler.fit(X_train)
    print(f"[fit_scaler] Scaler fitted on {X_train.shape[0]:,} samples ✓")
    return scaler


def transform(scaler: RobustScaler,
              X: pd.DataFrame) -> np.ndarray:
    """Apply fitted scaler to a feature matrix."""
    return scaler.transform(X)


def save_scaler(scaler: RobustScaler,
                path: Path = SCALER_PATH) -> None:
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
                       X_test: pd.DataFrame):
    """
    Full pipeline: fit on train, transform both splits, save scaler.
    Returns scaled numpy arrays.
    """
    scaler = fit_scaler(X_train)
    X_train_scaled = transform(scaler, X_train)
    X_test_scaled  = transform(scaler, X_test)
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
    