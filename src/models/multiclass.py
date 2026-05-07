"""
Malware Family Classification — Multi-class classifier.
Identifies specific malware families from memory forensics features.
Classes: Benign + 5 Ransomware + 5 Spyware + 5 Trojan = 16 classes
"""

import warnings
warnings.filterwarnings("ignore", message="X does not have valid feature names")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, RobustScaler
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, f1_score
)
import lightgbm as lgb


# ── Constants ────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).resolve().parents[2]
DATA_DIR    = ROOT / "data"
MODELS_DIR  = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
RANDOM_STATE = 42


def setup_dirs():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ── Data preparation ──────────────────────────────────────────────────────────
def load_multiclass_data():
    """
    Load dataset and extract malware family labels.
    Maps raw Category strings to clean family names.
    """
    df = pd.read_csv(DATA_DIR / "Obfuscated-MalMem2022.csv")

    # Extract clean family name from Category
    df["Family"] = df["Category"].apply(
        lambda x: "-".join(x.split("-")[:2]) if x != "Benign" else "Benign"
    )

    # Features: drop Category, Class, Family
    X = df.drop(columns=["Category", "Class", "Family"])
    y = df["Family"]

    print(f"[multiclass] Dataset: {X.shape[0]:,} samples, {X.shape[1]} features")
    print(f"[multiclass] Classes ({y.nunique()}):")
    for family, count in y.value_counts().items():
        print(f"  {family:<30} {count:>5} samples")

    return X, y


def encode_and_split(X: pd.DataFrame, y: pd.Series):
    """Encode labels, scale features, split 80/20."""
    # Encode family names to integers
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    # Scale
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_enc,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y_enc
    )

    print(f"\n[multiclass] Train: {X_train.shape[0]:,} | Test: {X_test.shape[0]:,}")
    print(f"[multiclass] Classes: {le.classes_.tolist()}")

    return X_train, X_test, y_train, y_test, le, scaler


# ── Training ──────────────────────────────────────────────────────────────────
def train_multiclass(X_train, y_train) -> lgb.LGBMClassifier:
    """Train LightGBM multi-class classifier."""
    model = lgb.LGBMClassifier(
        n_estimators=300,
        max_depth=8,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
        objective="multiclass"
    )
    print("\n[multiclass] Training LightGBM multi-class classifier...")
    model.fit(X_train, y_train)
    print("[multiclass] Training complete ✓")
    return model


# ── Evaluation ────────────────────────────────────────────────────────────────
def evaluate_multiclass(model, X_test, y_test,
                         le: LabelEncoder) -> dict:
    """Full evaluation with per-class metrics."""
    y_pred = model.predict(X_test)

    acc    = accuracy_score(y_test, y_pred) * 100
    f1_mac = f1_score(y_test, y_pred, average="macro")  * 100
    f1_wt  = f1_score(y_test, y_pred, average="weighted") * 100

    print(f"\n{'='*55}")
    print(f"  Multi-Class Classification Results")
    print(f"{'='*55}")
    print(f"  Overall Accuracy  : {acc:.2f}%")
    print(f"  Macro F1-Score    : {f1_mac:.2f}%")
    print(f"  Weighted F1-Score : {f1_wt:.2f}%")

    # Per-class report
    report = classification_report(
        y_test, y_pred,
        target_names=le.classes_,
        output_dict=True
    )
    report_df = pd.DataFrame(report).T.round(4)
    print(f"\n  Per-Class Report:")
    print(report_df[["precision", "recall", "f1-score", "support"]
                    ].to_string())

    results = {
        "accuracy"        : round(acc, 4),
        "macro_f1"        : round(f1_mac, 4),
        "weighted_f1"     : round(f1_wt, 4),
        "per_class_report": report
    }

    # Save results
    path = REPORTS_DIR / "multiclass_results.json"
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[multiclass] Results saved → {path}")

    return results, y_pred


# ── Plot 1: Confusion Matrix ──────────────────────────────────────────────────
def plot_confusion_matrix(y_test, y_pred, le: LabelEncoder):
    """Publication-ready confusion matrix for 16 classes."""
    cm     = confusion_matrix(y_test, y_pred)
    labels = le.classes_

    # Shorten labels for readability
    short_labels = [l.replace("Ransomware-", "RW-")
                     .replace("Spyware-", "SW-")
                     .replace("Trojan-", "TR-")
                    for l in labels]

    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=short_labels,
        yticklabels=short_labels,
        ax=ax, linewidths=0.5,
        annot_kws={"size": 8}
    )
    ax.set_xlabel("Predicted Family", fontsize=12)
    ax.set_ylabel("True Family",      fontsize=12)
    ax.set_title("Confusion Matrix — Malware Family Classification\n(16 Classes)",
                 fontsize=13, fontweight="bold")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0,  fontsize=8)
    plt.tight_layout()

    path = FIGURES_DIR / "multiclass_confusion_matrix.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[multiclass] Confusion matrix saved → {path}")


# ── Plot 2: Per-class F1 bar chart ────────────────────────────────────────────
def plot_per_class_f1(results: dict, le: LabelEncoder):
    """Bar chart of F1 score per malware family."""
    report = results["per_class_report"]
    classes = le.classes_

    f1_scores = [report[c]["f1-score"] * 100
                 for c in classes if c in report]

    # Color by malware type
    colors = []
    for c in classes:
        if "Ransomware" in c:   colors.append("#E63946")
        elif "Spyware"  in c:   colors.append("#FF9800")
        elif "Trojan"   in c:   colors.append("#9C27B0")
        else:                   colors.append("#4CAF50")

    short_labels = [l.replace("Ransomware-", "RW-")
                     .replace("Spyware-", "SW-")
                     .replace("Trojan-", "TR-")
                    for l in classes]

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(short_labels, f1_scores, color=colors, edgecolor="white")

    # Value labels on bars
    for bar, val in zip(bars, f1_scores):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() - 3,
                f"{val:.1f}%",
                ha="center", va="top",
                color="white", fontsize=7, fontweight="bold")

    ax.set_ylim(0, 105)
    ax.set_ylabel("F1-Score (%)", fontsize=12)
    ax.set_title("Per-Family F1 Score — Malware Family Classification",
                 fontsize=13, fontweight="bold")
    plt.xticks(rotation=45, ha="right", fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)

    # Legend
    from matplotlib.patches import Patch
    legend = [
        Patch(color="#E63946", label="Ransomware"),
        Patch(color="#FF9800", label="Spyware"),
        Patch(color="#9C27B0", label="Trojan"),
        Patch(color="#4CAF50", label="Benign"),
    ]
    ax.legend(handles=legend, loc="lower right", fontsize=10)
    plt.tight_layout()

    path = FIGURES_DIR / "multiclass_per_class_f1.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[multiclass] Per-class F1 saved → {path}")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=== Malware Family Classification ===\n")
    setup_dirs()

    X, y                                    = load_multiclass_data()
    X_train, X_test, y_train, y_test, le, scaler = encode_and_split(X, y)
    model                                   = train_multiclass(X_train, y_train)
    results, y_pred                         = evaluate_multiclass(
                                                model, X_test, y_test, le)
    plot_confusion_matrix(y_test, y_pred, le)
    plot_per_class_f1(results, le)

    # Save model + encoder + scaler
    joblib.dump(model,  MODELS_DIR / "multiclass_model.pkl")
    joblib.dump(le,     MODELS_DIR / "multiclass_label_encoder.pkl")
    joblib.dump(scaler, MODELS_DIR / "multiclass_scaler.pkl")
    print(f"\n[multiclass] Models saved to {MODELS_DIR}")

    print("\n=== Multi-class classification complete ===")