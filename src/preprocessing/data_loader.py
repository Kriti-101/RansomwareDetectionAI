"""
Data loader for CIC-MalMem2022 dataset.
Handles loading, validation, and train/test splitting.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split


# ── Constants ────────────────────────────────────────────────────────────────
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RAW_CSV  = DATA_DIR / "Obfuscated-MalMem2022.csv"

TARGET_COL   = "Class"
DROP_COLS    = ["Category"]   # redundant with Class, leaks label info
RANDOM_STATE = 42
TEST_SIZE    = 0.20


# ── Main loader ──────────────────────────────────────────────────────────────
def load_data(csv_path: Path = RAW_CSV) -> pd.DataFrame:
    """Load raw CSV and return as DataFrame."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"[load_data] Loaded {df.shape[0]:,} rows × {df.shape[1]} cols")
    return df


def validate_data(df: pd.DataFrame) -> None:
    """Basic sanity checks on the raw dataframe."""
    assert TARGET_COL in df.columns, f"Missing target column: {TARGET_COL}"
    missing = df.isnull().sum().sum()
    if missing > 0:
        print(f"[validate_data] WARNING: {missing} missing values found")
    else:
        print(f"[validate_data] No missing values ✓")
    print(f"[validate_data] Class distribution:\n{df[TARGET_COL].value_counts()}")


def encode_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Encode Class column: Benign=0, Malware=1"""
    df = df.copy()
    df[TARGET_COL] = df[TARGET_COL].map({"Benign": 0, "Malware": 1})
    assert df[TARGET_COL].isnull().sum() == 0, "Encoding failed — unexpected label values"
    print(f"[encode_labels] Benign=0, Malware=1 ✓")
    return df


def split_features_target(df: pd.DataFrame):
    """Split into feature matrix X and label vector y."""
    df = df.drop(columns=DROP_COLS, errors="ignore")
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    print(f"[split_features_target] X: {X.shape}, y: {y.shape}")
    return X, y


def get_train_test_split(X: pd.DataFrame, y: pd.Series):
    """Stratified 80/20 train-test split."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )
    print(f"[get_train_test_split] Train: {X_train.shape[0]:,} | Test: {X_test.shape[0]:,}")
    return X_train, X_test, y_train, y_test


def run_pipeline(csv_path: Path = RAW_CSV):
    """Run full preprocessing pipeline and return splits."""
    df = load_data(csv_path)
    validate_data(df)
    df = encode_labels(df)
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = get_train_test_split(X, y)
    return X_train, X_test, y_train, y_test


# ── Quick test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    X_train, X_test, y_train, y_test = run_pipeline()
    print("\n=== Pipeline complete ===")
    print(f"Features : {X_train.columns.tolist()[:5]} ... ({X_train.shape[1]} total)")
    print(f"Train pos: {y_train.sum()} malware / {(y_train==0).sum()} benign")
    print(f"Test  pos: {y_test.sum()} malware / {(y_test==0).sum()} benign")