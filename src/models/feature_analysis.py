"""
Feature Correlation & Selection Analysis.
Answers: Which features are redundant? What is the minimum
feature set needed to maintain detection accuracy?
Publication-ready analysis for IEEE/Springer submission.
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
from sklearn.metrics import f1_score, accuracy_score
from sklearn.feature_selection import (
    SelectKBest, f_classif, mutual_info_classif
)

ROOT        = Path(__file__).resolve().parents[2]
DATA_DIR    = ROOT / "data"
MODELS_DIR  = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
RANDOM_STATE = 42


def load_data():
    from src.preprocessing.data_loader import run_pipeline
    from src.preprocessing.feature_engineering import load_scaler, transform
    X_train, X_test, y_train, y_test = run_pipeline()
    scaler        = load_scaler()
    X_train_sc    = transform(scaler, X_train)
    X_test_sc     = transform(scaler, X_test)
    feature_names = list(X_train.columns)
    return (X_train, X_test, X_train_sc, X_test_sc,
            y_train.values, y_test.values, feature_names)


# ── Plot 1: Correlation Heatmap (top 20 features) ────────────────────────────
def plot_correlation_heatmap(X_train: pd.DataFrame,
                              feature_names: list,
                              top_n: int = 20):
    """Heatmap of feature correlations — identifies redundant features."""
    imp_path  = REPORTS_DIR / "shap_feature_importance.csv"
    imp_df    = pd.read_csv(imp_path)
    top_feats = imp_df["feature"].head(top_n).tolist()

    corr = X_train[top_feats].corr()

    # Shorten labels
    short = [f.replace("svcscan.", "svc.")
              .replace("handles.", "hnd.")
              .replace("pslist.", "psl.")
              .replace("callbacks.", "cb.")
              .replace("malfind.", "mf.")
              .replace("ldrmodules.", "ldr.")
              .replace("psxview.", "psx.")
              .replace("dlllist.", "dll.")
              .replace("modules.", "mod.")
             for f in top_feats]

    fig, ax = plt.subplots(figsize=(14, 12))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f",
        cmap="RdYlGn", center=0, vmin=-1, vmax=1,
        xticklabels=short, yticklabels=short,
        ax=ax, linewidths=0.3,
        annot_kws={"size": 7},
        cbar_kws={"shrink": 0.8}
    )
    ax.set_title(
        f"Feature Correlation Heatmap — Top {top_n} SHAP Features\n"
        "(Green = positive, Red = negative, White = no correlation)",
        fontsize=12, fontweight="bold"
    )
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()

    path = FIGURES_DIR / "feature_correlation_heatmap.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[feat] Correlation heatmap saved → {path}")

    # Find highly correlated pairs
    high_corr = []
    for i in range(len(corr)):
        for j in range(i+1, len(corr)):
            val = abs(corr.iloc[i, j])
            if val > 0.85:
                high_corr.append({
                    "feature_1"  : top_feats[i],
                    "feature_2"  : top_feats[j],
                    "correlation": round(float(corr.iloc[i, j]), 4)
                })
    high_corr.sort(key=lambda x: abs(x["correlation"]), reverse=True)
    print(f"[feat] High correlation pairs (>0.85): {len(high_corr)}")
    return high_corr


# ── Plot 2: Feature Selection — Accuracy vs N Features ───────────────────────
def plot_feature_selection(X_train_sc, X_test_sc,
                            y_train, y_test,
                            feature_names: list,
                            model) -> dict:
    """
    Train model with top-k features and measure accuracy.
    Shows minimum feature set needed for high performance.
    """
    imp_path  = REPORTS_DIR / "shap_feature_importance.csv"
    imp_df    = pd.read_csv(imp_path)
    top_feats = imp_df["feature"].tolist()  # all 55 ranked by SHAP

    k_values  = [1, 2, 3, 5, 7, 10, 15, 20, 25, 30, 40, 55]
    results   = []

    print(f"\n[feat] Feature selection experiment:")
    print(f"  {'K':>4}  {'Accuracy':>10}  {'F1':>10}")
    print(f"  {'-'*30}")

    for k in k_values:
        # Get indices of top-k features
        top_k  = top_feats[:k]
        idx    = [feature_names.index(f) for f in top_k
                  if f in feature_names][:k]

        X_tr_k = X_train_sc[:, idx]
        X_te_k = X_test_sc[:, idx]

        # Retrain a fresh LightGBM on k features
        import lightgbm as lgb
        m = lgb.LGBMClassifier(
            n_estimators=100, random_state=RANDOM_STATE,
            verbose=-1, n_jobs=-1
        )
        m.fit(X_tr_k, y_train)
        y_pred = m.predict(X_te_k)
        acc    = accuracy_score(y_test, y_pred) * 100
        f1     = f1_score(y_test, y_pred)       * 100

        results.append({"k": k, "accuracy": round(acc, 4),
                         "f1": round(f1, 4)})
        print(f"  {k:>4}  {acc:>9.2f}%  {f1:>9.2f}%")

    # Plot
    ks   = [r["k"]        for r in results]
    accs = [r["accuracy"] for r in results]
    f1s  = [r["f1"]       for r in results]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(ks, accs, "o-", color="#4361EE", linewidth=2.5,
            markersize=7, label="Accuracy")
    ax.plot(ks, f1s,  "s--", color="#F72585", linewidth=2.5,
            markersize=7, label="F1-Score")

    # Mark 99% threshold
    ax.axhline(99.0, color="orange", linestyle=":",
               linewidth=1.5, label="99% threshold")
    ax.axhline(95.0, color="red",    linestyle=":",
               linewidth=1.5, label="95% threshold")

    # Find minimum k for 99%
    k_99 = next((r["k"] for r in results if r["accuracy"] >= 99.0), None)
    if k_99:
        ax.axvline(k_99, color="orange", linestyle="--",
                   linewidth=1.5, alpha=0.7)
        ax.annotate(f"Min k={k_99}\nfor 99%",
                    xy=(k_99, 99.0),
                    xytext=(k_99 + 2, 96),
                    fontsize=9, color="orange",
                    arrowprops=dict(arrowstyle="->", color="orange"))

    ax.set_xlabel("Number of Features (k)", fontsize=12)
    ax.set_ylabel("Score (%)",              fontsize=12)
    ax.set_title("Feature Selection — Accuracy vs Number of Features\n"
                 "(How many features are actually needed?)",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(50, 101)
    plt.tight_layout()

    path = FIGURES_DIR / "feature_selection_curve.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n[feat] Feature selection curve saved → {path}")
    if k_99:
        print(f"[feat] Minimum features for 99% accuracy: {k_99}")

    return {"selection_results": results, "min_k_for_99pct": k_99}


# ── Plot 3: Volatility Plugin Contribution ────────────────────────────────────
def plot_plugin_contribution(feature_names: list):
    """Bar chart showing which Volatility plugin contributes most features."""
    imp_path = REPORTS_DIR / "shap_feature_importance.csv"
    imp_df   = pd.read_csv(imp_path)

    # Group by plugin prefix
    plugins = {}
    for _, row in imp_df.iterrows():
        plugin = row["feature"].split(".")[0]
        plugins[plugin] = plugins.get(plugin, 0) + row["importance"]

    plugins_df = pd.DataFrame(
        list(plugins.items()), columns=["Plugin", "Total SHAP Importance"]
    ).sort_values("Total SHAP Importance", ascending=True)

    colors_map = {
        "svcscan"   : "#E63946",
        "handles"   : "#F72585",
        "pslist"    : "#4361EE",
        "callbacks" : "#7209B7",
        "malfind"   : "#3A0CA3",
        "ldrmodules": "#4CC9F0",
        "psxview"   : "#FF9800",
        "dlllist"   : "#4CAF50",
        "modules"   : "#795548",
    }
    bar_colors = [colors_map.get(p, "#999999")
                  for p in plugins_df["Plugin"]]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(plugins_df["Plugin"],
                   plugins_df["Total SHAP Importance"],
                   color=bar_colors, edgecolor="white")

    for bar, val in zip(bars, plugins_df["Total SHAP Importance"]):
        ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height()/2,
                f"{val:.2f}", va="center", fontsize=9, fontweight="bold")

    ax.set_xlabel("Total SHAP Importance", fontsize=12)
    ax.set_title("Volatility Plugin Contribution to Detection\n"
                 "(Cumulative SHAP importance per plugin)",
                 fontsize=12, fontweight="bold")
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()

    path = FIGURES_DIR / "plugin_contribution.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[feat] Plugin contribution saved → {path}")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=== Feature Correlation & Selection Analysis ===\n")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    (X_train, X_test, X_train_sc, X_test_sc,
     y_train, y_test, feature_names) = load_data()

    model = joblib.load(MODELS_DIR / "best_model.pkl")

    print("[feat] Running correlation analysis...")
    high_corr = plot_correlation_heatmap(X_train, feature_names)

    print("\n[feat] Running feature selection experiment...")
    sel_results = plot_feature_selection(
        X_train_sc, X_test_sc, y_train, y_test,
        feature_names, model
    )

    print("\n[feat] Running plugin contribution analysis...")
    plot_plugin_contribution(feature_names)

    # Save results
    out = {
        "high_correlation_pairs": high_corr,
        "feature_selection"     : sel_results,
    }
    path = REPORTS_DIR / "feature_analysis_results.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[feat] Results saved → {path}")
    print("\n=== Feature analysis complete ===")