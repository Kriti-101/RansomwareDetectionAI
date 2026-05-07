"""
Ensemble Voting Classifier.
Combines XGBoost + LightGBM + RandomForest using soft voting.
Compares individual model confidence vs ensemble confidence.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json
from pathlib import Path
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import (
    accuracy_score, f1_score,
    roc_auc_score, precision_score, recall_score
)

ROOT        = Path(__file__).resolve().parents[2]
MODELS_DIR  = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"


def load_models():
    xgb = joblib.load(MODELS_DIR / "xgboost.pkl")
    lgb = joblib.load(MODELS_DIR / "lightgbm.pkl")
    rf  = joblib.load(MODELS_DIR / "randomforest.pkl")
    return xgb, lgb, rf


def load_test_data():
    from src.preprocessing.data_loader import run_pipeline
    from src.preprocessing.feature_engineering import load_scaler, transform
    _, X_test, _, y_test = run_pipeline()
    scaler = load_scaler()
    X_test_scaled = transform(scaler, X_test)
    return X_test_scaled, y_test.values


def build_ensemble(xgb, lgb, rf) -> VotingClassifier:
    """Soft voting ensemble — averages predicted probabilities."""
    ensemble = VotingClassifier(
        estimators=[
            ("xgboost",      xgb),
            ("lightgbm",     lgb),
            ("randomforest", rf),
        ],
        voting="soft",
        weights=[1, 1, 1]   # equal weights
    )
    # Mark as fitted without re-training
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    le.fit([0, 1])
    ensemble.estimators_ = [xgb, lgb, rf]
    ensemble.le_          = le
    ensemble.classes_     = np.array([0, 1])
    return ensemble


def evaluate_all(X_test, y_test,
                 xgb, lgb, rf, ensemble) -> dict:
    """Evaluate all 4 models and return metrics dict."""
    models = {
        "XGBoost"     : xgb,
        "LightGBM"    : lgb,
        "RandomForest": rf,
        "Ensemble"    : ensemble,
    }
    results = {}
    print(f"\n{'='*58}")
    print(f"  Model Comparison — Individual vs Ensemble")
    print(f"{'='*58}")

    for name, m in models.items():
        y_pred  = m.predict(X_test)
        y_proba = m.predict_proba(X_test)[:, 1]
        acc     = accuracy_score(y_test, y_pred)  * 100
        prec    = precision_score(y_test, y_pred) * 100
        rec     = recall_score(y_test, y_pred)    * 100
        f1      = f1_score(y_test, y_pred)        * 100
        auc     = roc_auc_score(y_test, y_proba)  * 100
        # Mean confidence = average max probability
        conf    = np.mean(np.max(m.predict_proba(X_test), axis=1)) * 100

        results[name] = {
            "accuracy" : round(acc,  4),
            "precision": round(prec, 4),
            "recall"   : round(rec,  4),
            "f1"       : round(f1,   4),
            "roc_auc"  : round(auc,  4),
            "mean_confidence": round(conf, 4),
        }
        print(f"\n  {name}")
        print(f"  Accuracy   : {acc:.2f}%")
        print(f"  F1-Score   : {f1:.2f}%")
        print(f"  ROC-AUC    : {auc:.2f}%")
        print(f"  Mean Conf  : {conf:.2f}%")

    return results


# ── Plot 1: Metric comparison bar chart ───────────────────────────────────────
def plot_model_comparison(results: dict):
    models  = list(results.keys())
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    labels  = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    colors  = ["#4361EE", "#4CC9F0", "#F72585", "#7209B7", "#3A0CA3"]

    x   = np.arange(len(models))
    w   = 0.15
    fig, ax = plt.subplots(figsize=(12, 6))

    for i, (metric, label, color) in enumerate(zip(metrics, labels, colors)):
        vals = [results[m][metric] for m in models]
        bars = ax.bar(x + i*w, vals, w, label=label,
                      color=color, edgecolor="white")
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.02,
                    f"{val:.1f}",
                    ha="center", va="bottom",
                    fontsize=6, rotation=90)

    ax.set_xticks(x + w*2)
    ax.set_xticklabels(models, fontsize=11)
    ax.set_ylabel("Score (%)", fontsize=12)
    ax.set_ylim(99.9, 100.05)
    ax.set_title("Individual Models vs Ensemble — All Metrics",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    path = FIGURES_DIR / "ensemble_comparison.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[ensemble] Comparison plot saved → {path}")


# ── Plot 2: Confidence distribution ──────────────────────────────────────────
def plot_confidence_distribution(X_test, y_test,
                                  xgb, lgb, rf, ensemble):
    models = {
        "XGBoost": xgb, "LightGBM": lgb,
        "RandomForest": rf, "Ensemble": ensemble
    }
    colors = ["#4361EE", "#F72585", "#4CC9F0", "#FF9800"]

    fig, axes = plt.subplots(1, 4, figsize=(14, 4), sharey=True)

    for ax, (name, m), color in zip(axes, models.items(), colors):
        probas = m.predict_proba(X_test)[:, 1]

        # Separate benign and malware
        ben_prob = probas[y_test == 0]
        mal_prob = probas[y_test == 1]

        ax.hist(ben_prob, bins=30, alpha=0.6, color="#4CAF50",
                label="Benign", density=True)
        ax.hist(mal_prob, bins=30, alpha=0.6, color="#E63946",
                label="Malware", density=True)
        ax.set_title(name, fontsize=10, fontweight="bold", color=color)
        ax.set_xlabel("Malware Probability", fontsize=8)
        ax.axvline(0.5, color="white", linestyle="--", linewidth=1)
        ax.grid(True, alpha=0.2)

    axes[0].set_ylabel("Density", fontsize=10)
    axes[0].legend(fontsize=8)
    fig.suptitle("Confidence Distribution — Benign vs Malware",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = FIGURES_DIR / "ensemble_confidence_dist.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[ensemble] Confidence distribution saved → {path}")


# ── Plot 3: Agreement heatmap ─────────────────────────────────────────────────
def plot_agreement_heatmap(X_test, xgb, lgb, rf):
    """Show how often each pair of models agrees."""
    preds = {
        "XGBoost"     : xgb.predict(X_test),
        "LightGBM"    : lgb.predict(X_test),
        "RandomForest": rf.predict(X_test),
    }
    names   = list(preds.keys())
    n       = len(names)
    matrix  = np.zeros((n, n))

    for i, n1 in enumerate(names):
        for j, n2 in enumerate(names):
            matrix[i, j] = np.mean(
                preds[n1] == preds[n2]) * 100

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        matrix, annot=True, fmt=".2f",
        xticklabels=names, yticklabels=names,
        cmap="Blues", ax=ax, vmin=99, vmax=100,
        linewidths=0.5, annot_kws={"size": 12}
    )
    ax.set_title("Model Agreement Heatmap (%)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = FIGURES_DIR / "ensemble_agreement_heatmap.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[ensemble] Agreement heatmap saved → {path}")


if __name__ == "__main__":
    print("=== Ensemble Voting Classifier ===\n")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Load
    xgb, lgb, rf = load_models()
    X_test, y_test = load_test_data()
    ensemble = build_ensemble(xgb, lgb, rf)

    print(f"[ensemble] Test set: {X_test.shape[0]:,} samples")

    # Evaluate
    results = evaluate_all(X_test, y_test, xgb, lgb, rf, ensemble)

    # Plots
    plot_model_comparison(results)
    plot_confidence_distribution(X_test, y_test, xgb, lgb, rf, ensemble)
    plot_agreement_heatmap(X_test, xgb, lgb, rf)

    # Save ensemble model + results
    joblib.dump(ensemble, MODELS_DIR / "ensemble_model.pkl")
    out = REPORTS_DIR / "ensemble_results.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n[ensemble] Results saved → {out}")
    print(f"[ensemble] Ensemble model saved → {MODELS_DIR / 'ensemble_model.pkl'}")
    print("\n=== Ensemble complete ===")