"""
SHAP-based explainability for Fileless Malware Detection.
Generates feature importance plots and per-sample explanations.
Saves all outputs to reports/ for publication figures.
"""

import warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore", message="X does not have valid feature names")
import matplotlib
matplotlib.use("Agg")          # headless — no GUI popup
import matplotlib.pyplot as plt
import shap
import joblib
from pathlib import Path

from src.preprocessing.data_loader import run_pipeline
from src.preprocessing.feature_engineering import fit_transform_save


# ── Constants ────────────────────────────────────────────────────────────────
MODELS_DIR  = Path(__file__).resolve().parents[2] / "models"
REPORTS_DIR = Path(__file__).resolve().parents[2] / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"


def setup_dirs():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ── SHAP computation ──────────────────────────────────────────────────────────
def compute_shap_values(model, X_test_sc: np.ndarray,
                        feature_names: list):
    """
    Compute SHAP values using TreeExplainer.
    TreeExplainer is exact (not approximate) for tree-based models.
    """
    print("[shap] Initialising TreeExplainer...")
    explainer = shap.TreeExplainer(model)

    # Use a sample of 500 for speed — sufficient for publication plots
    np.random.seed(42)
    idx     = np.random.choice(len(X_test_sc), size=500, replace=False)
    X_sample = X_test_sc[idx]

    print("[shap] Computing SHAP values on 500 test samples...")
    shap_values = explainer.shap_values(X_sample)

    # LightGBM returns list [class0, class1] — take class 1 (Malware)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    print(f"[shap] SHAP values shape: {shap_values.shape} ✓")
    return explainer, shap_values, X_sample


# ── Plot 1: Global feature importance bar chart ───────────────────────────────
def plot_feature_importance(shap_values: np.ndarray,
                            feature_names: list) -> pd.DataFrame:
    """Mean absolute SHAP values — global feature importance."""
    mean_abs = np.abs(shap_values).mean(axis=0)
    importance_df = pd.DataFrame({
        "feature"   : feature_names,
        "importance": mean_abs
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    # Plot top 20
    top20 = importance_df.head(20)
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(top20["feature"][::-1], top20["importance"][::-1],
            color="#E63946")
    ax.set_xlabel("Mean |SHAP Value|", fontsize=12)
    ax.set_title("Top 20 Features for Malware Detection\n(SHAP Global Importance)",
                 fontsize=13, fontweight="bold")
    ax.tick_params(labelsize=9)
    plt.tight_layout()
    path = FIGURES_DIR / "shap_feature_importance.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[shap] Saved → {path}")

    print("\n  Top 10 most important features:")
    for i, row in importance_df.head(10).iterrows():
        print(f"  {i+1:2d}. {row['feature']:<45} {row['importance']:.4f}")

    return importance_df


# ── Plot 2: SHAP summary beeswarm ─────────────────────────────────────────────
def plot_summary_beeswarm(shap_values: np.ndarray,
                          X_sample: np.ndarray,
                          feature_names: list):
    """Beeswarm plot — shows direction + magnitude of each feature."""
    fig, ax = plt.subplots(figsize=(10, 8))
    shap.summary_plot(
        shap_values,
        X_sample,
        feature_names=feature_names,
        max_display=20,
        show=False,
        plot_size=None
    )
    plt.title("SHAP Summary Plot — Malware vs Benign",
              fontsize=13, fontweight="bold", pad=15)
    plt.tight_layout()
    path = FIGURES_DIR / "shap_summary_beeswarm.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[shap] Saved → {path}")


# ── Plot 3: Single prediction explanation ────────────────────────────────────
def plot_single_explanation(explainer, shap_values: np.ndarray,
                            X_sample: np.ndarray,
                            feature_names: list,
                            sample_idx: int = 0):
    """Waterfall plot for one prediction — great for paper Figure."""
    shap_exp = shap.Explanation(
        values        = shap_values[sample_idx],
        base_values   = explainer.expected_value
                        if not isinstance(explainer.expected_value, list)
                        else explainer.expected_value[1],
        data          = X_sample[sample_idx],
        feature_names = feature_names
    )
    fig, ax = plt.subplots(figsize=(10, 7))
    shap.plots.waterfall(shap_exp, max_display=15, show=False)
    plt.title("SHAP Waterfall — Single Sample Explanation",
              fontsize=12, fontweight="bold")
    plt.tight_layout()
    path = FIGURES_DIR / "shap_waterfall_sample.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[shap] Saved → {path}")


# ── Save importance CSV ───────────────────────────────────────────────────────
def save_importance_csv(importance_df: pd.DataFrame):
    path = REPORTS_DIR / "shap_feature_importance.csv"
    importance_df.to_csv(path, index=False)
    print(f"[shap] Importance CSV saved → {path}")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=== SHAP Explainability ===\n")
    setup_dirs()

    # Load data + model
    X_train, X_test, y_train, y_test = run_pipeline()
    feature_names = X_train.columns.tolist()
    X_train_sc, X_test_sc, scaler = fit_transform_save(X_train, X_test)

    model = joblib.load(MODELS_DIR / "best_model.pkl")
    print(f"[shap] Loaded best model: {type(model).__name__} ✓\n")

    # Compute + plot
    explainer, shap_values, X_sample = compute_shap_values(
        model, X_test_sc, feature_names)

    importance_df = plot_feature_importance(shap_values, feature_names)
    plot_summary_beeswarm(shap_values, X_sample, feature_names)
    plot_single_explanation(explainer, shap_values, X_sample, feature_names)
    save_importance_csv(importance_df)

    print("\n=== SHAP analysis complete ===")
    print(f"Figures saved to: {FIGURES_DIR}")