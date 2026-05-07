"""
Adversarial Robustness Testing for Fileless Malware Detection.
Tests model resilience against feature perturbation attacks.
Simulates a malware author trying to evade detection by
manipulating Volatility feature values.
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
from sklearn.preprocessing import RobustScaler

ROOT        = Path(__file__).resolve().parents[2]
DATA_DIR    = ROOT / "data"
MODELS_DIR  = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
RANDOM_STATE = 42


def load_malware_samples(n: int = 500) -> tuple:
    """Load n malware samples from dataset."""
    df      = pd.read_csv(DATA_DIR / "Obfuscated-MalMem2022.csv")
    malware = df[df["Class"] == "Malware"].drop(columns=["Category", "Class"])
    sample  = malware.sample(n, random_state=RANDOM_STATE)
    return sample, list(sample.columns)


# ── Attack 1: Gaussian Noise ──────────────────────────────────────────────────
def gaussian_noise_attack(X: np.ndarray, epsilon: float) -> np.ndarray:
    """Add Gaussian noise scaled by epsilon to all features."""
    noise = np.random.normal(0, epsilon, X.shape)
    return X + noise


# ── Attack 2: Feature Zeroing ─────────────────────────────────────────────────
def feature_zeroing_attack(X: np.ndarray,
                            top_features: list,
                            feature_names: list,
                            n_zero: int) -> np.ndarray:
    """
    Zero out the top-n most important features.
    Simulates a malware author hiding key indicators.
    """
    X_adv = X.copy()
    for feat in top_features[:n_zero]:
        if feat in feature_names:
            idx = feature_names.index(feat)
            X_adv[:, idx] = 0.0
    return X_adv


# ── Attack 3: Iterative Perturbation (FGSM-style) ────────────────────────────
def iterative_perturbation(model, scaler,
                            X_raw: np.ndarray,
                            feature_names: list,
                            max_epsilon: float = 2.0,
                            steps: int = 20) -> dict:
    """
    Gradually increase perturbation until model flips prediction.
    Returns evasion rate at each epsilon step.
    """
    epsilons     = np.linspace(0, max_epsilon, steps)
    evasion_rates = []

    for eps in epsilons:
        X_adv    = gaussian_noise_attack(X_raw, eps)
        X_scaled = scaler.transform(X_adv)
        preds    = model.predict(X_scaled)
        # Evasion = model predicts Benign on a Malware sample
        evasion  = np.mean(preds == 0) * 100
        evasion_rates.append(evasion)

    return {"epsilons": epsilons.tolist(),
            "evasion_rates": evasion_rates}


# ── Plot 1: Evasion Rate vs Epsilon ──────────────────────────────────────────
def plot_evasion_curve(results: dict):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(results["epsilons"], results["evasion_rates"],
            color="#E63946", linewidth=2.5, marker="o",
            markersize=4, label="LightGBM (Best Model)")
    ax.axhline(50, color="orange", linestyle="--",
               linewidth=1.5, label="50% evasion threshold")
    ax.axhline(10, color="green",  linestyle="--",
               linewidth=1.5, label="10% evasion threshold")
    ax.fill_between(results["epsilons"], results["evasion_rates"],
                    alpha=0.1, color="#E63946")
    ax.set_xlabel("Perturbation Magnitude (ε)", fontsize=12)
    ax.set_ylabel("Evasion Rate (%)",           fontsize=12)
    ax.set_title("Adversarial Robustness — Evasion Rate vs Perturbation",
                 fontsize=13, fontweight="bold")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = FIGURES_DIR / "adversarial_evasion_curve.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[adv] Evasion curve saved → {path}")


# ── Plot 2: Feature Zeroing Impact ───────────────────────────────────────────
def plot_feature_zeroing(model, scaler,
                          X_raw: np.ndarray,
                          feature_names: list,
                          top_features: list):
    n_zero_range  = list(range(0, 21, 2))
    evasion_rates = []

    for n in n_zero_range:
        X_adv    = feature_zeroing_attack(
                       X_raw, top_features, feature_names, n)
        X_scaled = scaler.transform(X_adv)
        preds    = model.predict(X_scaled)
        evasion  = np.mean(preds == 0) * 100
        evasion_rates.append(evasion)

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(n_zero_range, evasion_rates,
                  color=["#4CAF50" if r < 10 else
                         "#FF9800" if r < 50 else
                         "#E63946" for r in evasion_rates],
                  edgecolor="white", width=1.5)

    for bar, val in zip(bars, evasion_rates):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 1,
                f"{val:.1f}%", ha="center", va="bottom",
                fontsize=8, fontweight="bold")

    ax.set_xlabel("Number of Top Features Zeroed Out", fontsize=12)
    ax.set_ylabel("Evasion Rate (%)",                  fontsize=12)
    ax.set_title("Feature Zeroing Attack — Model Resilience",
                 fontsize=13, fontweight="bold")
    ax.set_ylim(0, 115)
    ax.grid(True, axis="y", alpha=0.3)

    from matplotlib.patches import Patch
    legend = [
        Patch(color="#4CAF50", label="Robust  (<10% evasion)"),
        Patch(color="#FF9800", label="Moderate (10–50%)"),
        Patch(color="#E63946", label="Vulnerable (>50%)"),
    ]
    ax.legend(handles=legend, fontsize=9)
    plt.tight_layout()
    path = FIGURES_DIR / "adversarial_feature_zeroing.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[adv] Feature zeroing plot saved → {path}")

    return dict(zip(n_zero_range, evasion_rates))


# ── Plot 3: Confidence degradation heatmap ────────────────────────────────────
def plot_confidence_heatmap(model, scaler, X_raw: np.ndarray):
    """Show how confidence drops as noise increases."""
    epsilons = np.linspace(0, 2.0, 10)
    n_bins   = 10
    heatmap  = np.zeros((n_bins, len(epsilons)))

    conf_bins = np.linspace(0, 1, n_bins + 1)

    for j, eps in enumerate(epsilons):
        X_adv    = gaussian_noise_attack(X_raw, eps)
        X_scaled = scaler.transform(X_adv)
        probas   = model.predict_proba(X_scaled)[:, 1]
        for i in range(n_bins):
            heatmap[i, j] = np.mean(
                (probas >= conf_bins[i]) &
                (probas <  conf_bins[i + 1])
            ) * 100

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(
        heatmap[::-1], ax=ax,
        xticklabels=[f"{e:.1f}" for e in epsilons],
        yticklabels=[f"{conf_bins[-(i+1)]:.1f}–{conf_bins[-(i+2)]:.1f}"
                     for i in range(n_bins)],
        cmap="YlOrRd", annot=True, fmt=".1f",
        linewidths=0.5, cbar_kws={"label": "% of samples"}
    )
    ax.set_xlabel("Perturbation Magnitude (ε)", fontsize=12)
    ax.set_ylabel("Malware Confidence Range",   fontsize=12)
    ax.set_title("Confidence Distribution Under Adversarial Perturbation",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = FIGURES_DIR / "adversarial_confidence_heatmap.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[adv] Confidence heatmap saved → {path}")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=== Adversarial Robustness Testing ===\n")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Load model + scaler
    model  = joblib.load(MODELS_DIR / "best_model.pkl")
    scaler = joblib.load(MODELS_DIR / "scaler.pkl")

    # Load malware samples
    samples, feature_names = load_malware_samples(500)
    X_raw = samples.values

    # Load top SHAP features
    imp_path = REPORTS_DIR / "shap_feature_importance.csv"
    imp_df   = pd.read_csv(imp_path)
    top_feats = imp_df["feature"].head(20).tolist()

    print(f"[adv] Loaded {X_raw.shape[0]} malware samples")
    print(f"[adv] Top feature: {top_feats[0]}")

    # Run attacks
    print("\n[adv] Running iterative perturbation attack...")
    iter_results = iterative_perturbation(model, scaler, X_raw, feature_names)

    # Find epsilon where evasion first exceeds 10% and 50%
    epsilons     = np.array(iter_results["epsilons"])
    evasion_rates = np.array(iter_results["evasion_rates"])
    eps_10 = next((e for e, r in zip(epsilons, evasion_rates) if r >= 10), None)
    eps_50 = next((e for e, r in zip(epsilons, evasion_rates) if r >= 50), None)

    print(f"  Evasion >10% at ε = {eps_10:.2f}" if eps_10 else "  Never reaches 10% evasion ✓")
    print(f"  Evasion >50% at ε = {eps_50:.2f}" if eps_50 else "  Never reaches 50% evasion ✓")

    print("\n[adv] Running feature zeroing attack...")
    zero_results = plot_feature_zeroing(
        model, scaler, X_raw, feature_names, top_feats)

    print("\n[adv] Generating confidence heatmap...")
    plot_confidence_heatmap(model, scaler, X_raw)

    plot_evasion_curve(iter_results)

    # Save summary
    summary = {
        "iterative_perturbation": iter_results,
        "feature_zeroing"       : {str(k): v for k, v in zero_results.items()},
        "epsilon_10pct_evasion" : float(eps_10) if eps_10 else None,
        "epsilon_50pct_evasion" : float(eps_50) if eps_50 else None,
    }
    out = REPORTS_DIR / "adversarial_results.json"
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[adv] Summary saved → {out}")
    print("\n=== Adversarial testing complete ===")