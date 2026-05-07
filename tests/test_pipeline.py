"""
Tests for Fileless Malware Detection pipeline.
Run with: pytest tests/ -v
"""

import pytest
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT       = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
DATA_DIR   = ROOT / "data"


# ══════════════════════════════════════════════════════════════════════════════
# Data loader tests
# ══════════════════════════════════════════════════════════════════════════════
class TestDataLoader:

    def test_csv_exists(self):
        """Dataset CSV must be present."""
        csv = DATA_DIR / "Obfuscated-MalMem2022.csv"
        assert csv.exists(), f"Dataset not found at {csv}"

    def test_load_returns_dataframe(self):
        from src.preprocessing.data_loader import load_data
        df = load_data()
        assert isinstance(df, pd.DataFrame)

    def test_correct_shape(self):
        from src.preprocessing.data_loader import load_data
        df = load_data()
        assert df.shape == (58596, 57), f"Unexpected shape: {df.shape}"

    def test_no_missing_values(self):
        from src.preprocessing.data_loader import load_data
        df = load_data()
        assert df.isnull().sum().sum() == 0

    def test_class_column_exists(self):
        from src.preprocessing.data_loader import load_data
        df = load_data()
        assert "Class" in df.columns

    def test_balanced_classes(self):
        from src.preprocessing.data_loader import load_data
        df = load_data()
        counts = df["Class"].value_counts()
        assert counts["Benign"]  == 29298
        assert counts["Malware"] == 29298

    def test_label_encoding(self):
        from src.preprocessing.data_loader import load_data, encode_labels
        df = encode_labels(load_data())
        assert set(df["Class"].unique()) == {0, 1}

    def test_train_test_split_sizes(self):
        from src.preprocessing.data_loader import run_pipeline
        X_train, X_test, y_train, y_test = run_pipeline()
        assert X_train.shape[0] == 46876
        assert X_test.shape[0]  == 11720

    def test_split_stratified(self):
        """Both splits must have exactly 50/50 class balance."""
        from src.preprocessing.data_loader import run_pipeline
        _, _, y_train, y_test = run_pipeline()
        assert y_train.sum() == y_train.shape[0] // 2
        assert y_test.sum()  == y_test.shape[0]  // 2

    def test_feature_count(self):
        from src.preprocessing.data_loader import run_pipeline
        X_train, _, _, _ = run_pipeline()
        assert X_train.shape[1] == 55, f"Expected 55 features, got {X_train.shape[1]}"


# ══════════════════════════════════════════════════════════════════════════════
# Feature engineering tests
# ══════════════════════════════════════════════════════════════════════════════
class TestFeatureEngineering:

    def test_scaler_file_exists(self):
        assert (MODELS_DIR / "scaler.pkl").exists()

    def test_scaler_loads(self):
        from src.preprocessing.feature_engineering import load_scaler
        scaler = load_scaler()
        assert scaler is not None

    def test_transform_shape(self):
        from src.preprocessing.data_loader import run_pipeline
        from src.preprocessing.feature_engineering import fit_transform_save
        X_train, X_test, _, _ = run_pipeline()
        X_tr_sc, X_te_sc, _ = fit_transform_save(X_train, X_test)
        assert X_tr_sc.shape == X_train.shape
        assert X_te_sc.shape == X_test.shape

    def test_transform_returns_numpy(self):
        from src.preprocessing.data_loader import run_pipeline
        from src.preprocessing.feature_engineering import fit_transform_save
        X_train, X_test, _, _ = run_pipeline()
        X_tr_sc, _, _ = fit_transform_save(X_train, X_test)
        assert isinstance(X_tr_sc, np.ndarray)


# ══════════════════════════════════════════════════════════════════════════════
# Model tests
# ══════════════════════════════════════════════════════════════════════════════
class TestModels:

    def test_model_files_exist(self):
        for name in ["xgboost", "lightgbm", "randomforest", "best_model"]:
            path = MODELS_DIR / f"{name}.pkl"
            assert path.exists(), f"Missing: {path}"

    def test_best_model_loads(self):
        model = joblib.load(MODELS_DIR / "best_model.pkl")
        assert model is not None

    def test_best_model_predicts(self):
        from src.preprocessing.data_loader import run_pipeline
        from src.preprocessing.feature_engineering import fit_transform_save
        X_train, X_test, y_train, y_test = run_pipeline()
        _, X_test_sc, _ = fit_transform_save(X_train, X_test)
        model = joblib.load(MODELS_DIR / "best_model.pkl")
        preds = model.predict(X_test_sc)
        assert len(preds) == len(y_test)
        assert set(preds).issubset({0, 1})

    def test_best_model_accuracy(self):
        """Best model must achieve at least 99% accuracy."""
        from src.preprocessing.data_loader import run_pipeline
        from src.preprocessing.feature_engineering import fit_transform_save
        from sklearn.metrics import accuracy_score
        X_train, X_test, y_train, y_test = run_pipeline()
        _, X_test_sc, _ = fit_transform_save(X_train, X_test)
        model  = joblib.load(MODELS_DIR / "best_model.pkl")
        preds  = model.predict(X_test_sc)
        acc    = accuracy_score(y_test, preds)
        assert acc >= 0.99, f"Accuracy too low: {acc:.4f}"

    def test_predict_proba_sums_to_one(self):
        from src.preprocessing.data_loader import run_pipeline
        from src.preprocessing.feature_engineering import fit_transform_save
        X_train, X_test, _, _ = run_pipeline()
        _, X_test_sc, _ = fit_transform_save(X_train, X_test)
        model  = joblib.load(MODELS_DIR / "best_model.pkl")
        probas = model.predict_proba(X_test_sc[:10])
        sums   = probas.sum(axis=1)
        np.testing.assert_allclose(sums, np.ones(10), atol=1e-6)


# ══════════════════════════════════════════════════════════════════════════════
# Reports tests
# ══════════════════════════════════════════════════════════════════════════════
class TestReports:

    def test_results_json_exists(self):
        assert (ROOT / "reports" / "model_results.json").exists()

    def test_shap_importance_csv_exists(self):
        assert (ROOT / "reports" / "shap_feature_importance.csv").exists()

    def test_figures_exist(self):
        figures = ROOT / "reports" / "figures"
        for fig in ["shap_feature_importance.png",
                    "shap_summary_beeswarm.png",
                    "shap_waterfall_sample.png"]:
            assert (figures / fig).exists(), f"Missing figure: {fig}"

    def test_shap_csv_has_correct_columns(self):
        df = pd.read_csv(ROOT / "reports" / "shap_feature_importance.csv")
        assert "feature"    in df.columns
        assert "importance" in df.columns
        assert len(df) == 55