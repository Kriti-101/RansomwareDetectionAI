"""
Model training for Fileless Malware Detection.
Trains XGBoost, LightGBM, and Random Forest classifiers.
Evaluates each and saves the best model to disk.
"""

import warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore", message="X does not have valid feature names")
import joblib
import json
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report
)
import xgboost as xgb
import lightgbm as lgb

from src.preprocessing.data_loader import run_pipeline
from src.preprocessing.feature_engineering import fit_transform_save


# ── Constants ────────────────────────────────────────────────────────────────
MODELS_DIR   = Path(__file__).resolve().parents[2] / "models"
REPORTS_DIR  = Path(__file__).resolve().parents[2] / "reports"
RANDOM_STATE = 42


# ── Model definitions ────────────────────────────────────────────────────────
def get_models() -> dict:
    return {
        "XGBoost": xgb.XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            max_depth=15,
            min_samples_split=5,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    }


# ── Evaluation ───────────────────────────────────────────────────────────────
def evaluate_model(name: str, model, X_test, y_test) -> dict:
    """Compute all metrics for a trained model."""
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "model"    : name,
        "accuracy" : round(accuracy_score(y_test, y_pred)                  * 100, 4),
        "precision": round(precision_score(y_test, y_pred)                 * 100, 4),
        "recall"   : round(recall_score(y_test, y_pred)                    * 100, 4),
        "f1"       : round(f1_score(y_test, y_pred)                        * 100, 4),
        "roc_auc"  : round(roc_auc_score(y_test, y_proba)                  * 100, 4),
    }

    cm = confusion_matrix(y_test, y_pred)
    metrics["true_neg"]  = int(cm[0, 0])
    metrics["false_pos"] = int(cm[0, 1])
    metrics["false_neg"] = int(cm[1, 0])
    metrics["true_pos"]  = int(cm[1, 1])

    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"{'='*50}")
    print(f"  Accuracy : {metrics['accuracy']:.2f}%")
    print(f"  Precision: {metrics['precision']:.2f}%")
    print(f"  Recall   : {metrics['recall']:.2f}%")
    print(f"  F1-Score : {metrics['f1']:.2f}%")
    print(f"  ROC-AUC  : {metrics['roc_auc']:.2f}%")
    print(f"  Confusion Matrix:")
    print(f"    TN={metrics['true_neg']:,}  FP={metrics['false_pos']:,}")
    print(f"    FN={metrics['false_neg']:,}  TP={metrics['true_pos']:,}")

    return metrics


# ── Training loop ─────────────────────────────────────────────────────────────
def train_all(X_train, X_test, y_train, y_test,
              feature_names: list) -> dict:
    """Train all models, evaluate, save best."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    models   = get_models()
    results  = []
    trained  = {}

    for name, model in models.items():
        print(f"\n[train] Training {name}...")
        if "LGBM" in type(model).__name__:
            model.fit(X_train, y_train,
                      feature_name=[f"f{i}" for i in range(X_train.shape[1])])
        else:
            model.fit(X_train, y_train)
        metrics = evaluate_model(name, model, X_test, y_test)
        results.append(metrics)
        trained[name] = model

        # Save every model
        model_path = MODELS_DIR / f"{name.lower()}.pkl"
        joblib.dump(model, model_path)
        print(f"  Saved → {model_path}")

    # Save results to JSON
    results_path = REPORTS_DIR / "model_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[train] Results saved → {results_path}")

    # Find and highlight best model by F1
    best = max(results, key=lambda x: x["f1"])
    print(f"\n{'*'*50}")
    print(f"  BEST MODEL: {best['model']}")
    print(f"  F1-Score  : {best['f1']:.2f}%")
    print(f"  ROC-AUC   : {best['roc_auc']:.2f}%")
    print(f"{'*'*50}")

    # Save best model separately
    best_model = trained[best["model"]]
    joblib.dump(best_model, MODELS_DIR / "best_model.pkl")
    print(f"  Best model saved → models/best_model.pkl")

    return trained, results


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=== Fileless Malware Detection — Model Training ===\n")

    # Load and preprocess
    X_train, X_test, y_train, y_test = run_pipeline()
    feature_names = X_train.columns.tolist()
    X_train_sc, X_test_sc, scaler = fit_transform_save(X_train, X_test)

    # Train
    trained_models, results = train_all(
        X_train_sc, X_test_sc,
        y_train, y_test,
        feature_names
    )

    print("\n=== Training complete ===")