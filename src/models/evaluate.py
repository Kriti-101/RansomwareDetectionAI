"""
Comprehensive evaluation for Fileless Malware Detection.
Generates cross-validation results and publication-ready plots:
  - 10-fold stratified cross-validation (all 3 models)
  - ROC curves (all 3 models on one plot)
  - Precision-Recall curves
  - Cross-validation score distribution boxplot
"""

import warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore", message="X does not have valid feature names")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import json
from pathlib import Path
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    roc_curve, auc,
    precision_recall_curve, average_precision_score
)
import xgboost as xgb
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier

from src.preprocessing.data_loader import run_pipeline
from src.preprocessing.feature_engineering import fit_transform_save


# ── Constants ────────────────────────────────────────────────────────────────
MODELS_DIR  = Path(__file__).resolve().parents[2] / "models"
REPORTS_DIR = Path(__file__).resolve().parents[2] / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
CV_FOLDS    = 10
RANDOM_STATE = 42


def setup_dirs():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ── Models ───────────────────────────────────────────────────────────────────
def get_models() -> dict:
    return {
        "XGBoost": xgb.XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            random_state=RANDOM_STATE, n_jobs=-1, verbose=-1
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, max_depth=15, min_samples_split=5,
            random_state=RANDOM_STATE, n_jobs=-1
        )
    }


# ── 1. Cross-Validation ───────────────────────────────────────────────────────
def run_cross_validation(X: np.ndarray,
                         y: pd.Series) -> dict:
    """
    10-fold stratified cross-validation on all 3 models.
    Returns dict of results for JSON export.
    """
    skf     = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True,
                               random_state=RANDOM_STATE)
    models  = get_models()
    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    cv_results = {}

    print(f"\n{'='*55}")
    print(f"  10-Fold Stratified Cross-Validation")
    print(f"{'='*55}")

    for name, model in models.items():
        print(f"\n[cv] Running {name}...")
        scores = cross_validate(
            model, X, y,
            cv=skf, scoring=scoring,
            n_jobs=-1, return_train_score=False
        )
        result = {}
        print(f"\n  {name} Results:")
        for metric in scoring:
            key    = f"test_{metric}"
            mean   = scores[key].mean() * 100
            std    = scores[key].std()  * 100
            result[metric] = {
                "mean"  : round(mean, 4),
                "std"   : round(std,  4),
                "scores": (scores[key] * 100).round(4).tolist()
            }
            print(f"  {metric:<12}: {mean:.2f}% ± {std:.2f}%")
        cv_results[name] = result

    # Save to JSON
    path = REPORTS_DIR / "cv_results.json"
    with open(path, "w") as f:
        json.dump(cv_results, f, indent=2)
    print(f"\n[cv] Results saved → {path}")
    return cv_results


# ── 2. ROC Curves ─────────────────────────────────────────────────────────────
def plot_roc_curves(X_train: np.ndarray, X_test: np.ndarray,
                    y_train: pd.Series, y_test: pd.Series):
    """ROC curves for all 3 models on one publication-ready plot."""
    models = get_models()
    colors = {"XGBoost": "#E63946", "LightGBM": "#2196F3",
              "RandomForest": "#4CAF50"}

    fig, ax = plt.subplots(figsize=(8, 7))

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_proba  = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc  = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=colors[name], lw=2,
                label=f"{name} (AUC = {roc_auc:.4f})")
        print(f"[roc] {name}: AUC = {roc_auc:.4f}")

    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random Classifier")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves — Fileless Malware Detection\n(CIC-MalMem2022)",
                 fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    path = FIGURES_DIR / "roc_curves.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[roc] Saved → {path}")


# ── 3. Precision-Recall Curves ────────────────────────────────────────────────
def plot_precision_recall_curves(X_train: np.ndarray, X_test: np.ndarray,
                                  y_train: pd.Series, y_test: pd.Series):
    """Precision-Recall curves — important for imbalanced datasets."""
    models = get_models()
    colors = {"XGBoost": "#E63946", "LightGBM": "#2196F3",
              "RandomForest": "#4CAF50"}

    fig, ax = plt.subplots(figsize=(8, 7))

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_proba = model.predict_proba(X_test)[:, 1]
        precision, recall, _ = precision_recall_curve(y_test, y_proba)
        ap = average_precision_score(y_test, y_proba)
        ax.plot(recall, precision, color=colors[name], lw=2,
                label=f"{name} (AP = {ap:.4f})")
        print(f"[pr] {name}: AP = {ap:.4f}")

    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("Precision-Recall Curves — Fileless Malware Detection\n(CIC-MalMem2022)",
                 fontsize=13, fontweight="bold")
    ax.legend(loc="lower left", fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    path = FIGURES_DIR / "precision_recall_curves.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[pr] Saved → {path}")


# ── 4. CV Boxplot ─────────────────────────────────────────────────────────────
def plot_cv_boxplot(cv_results: dict):
    """Boxplot of cross-validation F1 scores across folds."""
    fig, ax = plt.subplots(figsize=(8, 5))

    data   = [cv_results[m]["f1"]["scores"] for m in cv_results]
    labels = list(cv_results.keys())
    colors = ["#E63946", "#2196F3", "#4CAF50"]

    bp = ax.boxplot(data, patch_artist=True, notch=False,
                    medianprops=dict(color="black", linewidth=2))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.set_xticklabels(labels, fontsize=12)
    ax.set_ylabel("F1-Score (%)", fontsize=12)
    ax.set_title("10-Fold Cross-Validation F1 Score Distribution",
                 fontsize=13, fontweight="bold")
    ax.set_ylim(98, 101)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()

    path = FIGURES_DIR / "cv_boxplot.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[cv] Boxplot saved → {path}")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=== Comprehensive Evaluation ===\n")
    setup_dirs()

    # Load data
    X_train, X_test, y_train, y_test = run_pipeline()
    X_train_sc, X_test_sc, scaler    = fit_transform_save(X_train, X_test)

    # Combine for cross-validation
    X_all = np.vstack([X_train_sc, X_test_sc])
    y_all = pd.concat([y_train, y_test]).reset_index(drop=True)

    # Run all evaluations
    print("\n--- Cross Validation ---")
    cv_results = run_cross_validation(X_all, y_all)

    print("\n--- ROC Curves ---")
    plot_roc_curves(X_train_sc, X_test_sc, y_train, y_test)

    print("\n--- Precision-Recall Curves ---")
    plot_precision_recall_curves(X_train_sc, X_test_sc, y_train, y_test)

    print("\n--- CV Boxplot ---")
    plot_cv_boxplot(cv_results)

    print("\n=== Evaluation complete ===")
    print(f"Figures saved to: {FIGURES_DIR}")