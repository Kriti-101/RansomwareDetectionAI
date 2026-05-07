# 🛡️ Fileless Malware Detection using Memory Forensics & ML


[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://python.org)
[![LightGBM](https://img.shields.io/badge/Model-LightGBM-green)](https://lightgbm.readthedocs.io)
[![Accuracy](https://img.shields.io/badge/Accuracy-100%25-brightgreen)]()
[![Tests](https://img.shields.io/badge/Tests-23%20passed-brightgreen)]()
[![Dataset](https://img.shields.io/badge/Dataset-CIC--MalMem2022-orange)](https://www.kaggle.com/datasets/aliakseimartsinovichau/malmem-2022)

---


## 📌 Abstract

Fileless malware operates entirely in memory — leaving no files on disk — making traditional antivirus solutions ineffective. This project detects fileless malware using **Volatility memory forensics features** and an ensemble of **XGBoost, LightGBM, and Random Forest** classifiers trained on the **CIC-MalMem2022** dataset (58,596 samples, 55 features).

**Key Results:**
- Binary detection (Malware vs Benign): **100% accuracy**
- Family classification (16 classes): **77.88% accuracy**
- Minimum features for 100% accuracy: **15 of 55**
- Adversarial robustness: **<10% evasion up to ε=1.58**

---

## 🗂️ Dataset

**CIC-MalMem2022** — Memory Analysis Dataset

| Property | Value |
|----------|-------|
| Total Samples | 58,596 |
| Features | 55 (Volatility plugin outputs) |
| Classes (Binary) | Benign / Malware (50/50 balanced) |
| Classes (Multi) | 16 (Benign + 5 Ransomware + 5 Spyware + 5 Trojan) |
| Missing Values | None |

**Malware Families:**
- **Ransomware:** Shade, Ako, Conti, Maze, Pysa
- **Spyware:** Transponder, Gator, 180solutions, CWS, TIBS
- **Trojan:** Refroso, Scar, Emotet, Zeus, Reconyc

**Volatility Plugins Used:** `pslist`, `dlllist`, `handles`, `ldrmodules`, `malfind`, `psxview`, `modules`, `svcscan`, `callbacks`

---

## 🏗️ Project Structure

```
FILELESS_MALWARE_DETECTION/
├── app.py                          # Streamlit dashboard (10 pages)
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   └── samples/
│       ├── sample_benign.csv       # Test sample — benign
│       └── sample_malware.csv      # Test sample — malware
├── src/
│   ├── preprocessing/
│   │   ├── data_loader.py          # Data loading & validation
│   │   └── feature_engineering.py # RobustScaler preprocessing
│   ├── models/
│   │   ├── train.py                # XGBoost, LightGBM, RandomForest
│   │   ├── evaluate.py             # 10-fold CV, ROC, PR curves
│   │   ├── multiclass.py           # 16-class family classification
│   │   ├── ensemble.py             # Soft voting ensemble
│   │   ├── adversarial.py          # Adversarial robustness testing
│   │   └── feature_analysis.py     # Correlation & selection analysis
│   ├── explainability/
│   │   └── shap_explainer.py       # SHAP TreeExplainer
│   └── utils/
│       ├── process_monitor.py      # Memory dump analyser
│       └── report_generator.py     # PDF report generator
├── reports/
│   ├── model_results.json
│   ├── cv_results.json
│   ├── multiclass_results.json
│   ├── ensemble_results.json
│   ├── adversarial_results.json
│   ├── feature_analysis_results.json
│   ├── shap_feature_importance.csv
│   └── figures/                    # All publication-ready figures
└── tests/
    └── test_pipeline.py            # 23 unit tests
```

---

## 📊 Model Results

### Binary Classification (Malware vs Benign)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|----------|-----------|--------|-----|---------|
| **LightGBM** | **100.00%** | **100.00%** | **100.00%** | **100.00%** | **100.00%** |
| XGBoost | 99.99% | 99.98% | 100.00% | 99.99% | 100.00% |
| RandomForest | 99.99% | 99.98% | 100.00% | 99.99% | 100.00% |
| Ensemble | 99.99% | 99.99% | 100.00% | 99.99% | 100.00% |

### 10-Fold Stratified Cross-Validation

| Model | Accuracy | F1 | ROC-AUC |
|-------|----------|----|---------|
| LightGBM | 99.99% ± 0.01% | 99.99% ± 0.01% | 100.00% ± 0.00% |
| XGBoost | 99.99% ± 0.01% | 99.99% ± 0.01% | 100.00% ± 0.00% |
| RandomForest | 99.99% ± 0.01% | 99.99% ± 0.01% | 100.00% ± 0.00% |

### Multi-Class Family Classification (16 Classes)

| Metric | Value |
|--------|-------|
| Overall Accuracy | 77.88% |
| Macro F1 | 58.70% |
| Weighted F1 | 77.69% |
| Benign F1 | 100.00% |

---

## 🚀 Features

### Core Pipeline
- ✅ Data loading, validation, and preprocessing
- ✅ RobustScaler (handles forensics data outliers)
- ✅ XGBoost, LightGBM, RandomForest training
- ✅ SHAP TreeExplainer with 3 publication figures

### Extra Features
1. **📈 Evaluation & Robustness** — 10-fold CV, ROC curves, PR curves, CV boxplot
2. **🦠 Malware Family Classification** — 16-class LightGBM classifier
3. **🔍 Memory Dump Analyser** — Upload Volatility CSV → instant ML verdict + SHAP
4. **📄 PDF Report Generator** — Professional threat report with ReportLab
5. **⚔️ Adversarial Robustness** — Evasion curves, feature zeroing, confidence heatmap
6. **🗳️ Ensemble Voting Classifier** — Soft voting with model agreement analysis
7. **🔗 Feature Correlation & Selection** — Heatmap, selection curve, plugin contribution

---

## 🖥️ Dashboard Pages

| Page | Description |
|------|-------------|
| 🏠 Overview | Dataset stats, how it works, class distribution |
| 🔬 Analyse Sample | Per-sample prediction with SHAP waterfall |
| 📊 Model Performance | Confusion matrix, metrics, feature importance |
| 🧠 SHAP Explanations | Global + local explainability |
| 📈 Evaluation & Robustness | CV results, ROC, PR curves |
| 🦠 Malware Families | 16-class classification results |
| 🔍 Scan Memory Dump | Upload CSV → ML verdict + PDF download |
| ⚔️ Adversarial Robustness | Evasion attack simulation |
| 🗳️ Ensemble | Model comparison + agreement heatmap |
| 🔗 Feature Analysis | Correlation heatmap + selection experiment |

---

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.12
- Windows 10/11

### Installation

```bash
# Clone the repository
git clone https://github.com/USERNAME/FILELESS-MALWARE-DETECTION.git
cd FILELESS-MALWARE-DETECTION

# Create virtual environment
py -3.12 -m venv .venv
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Download Dataset

Download `Obfuscated-MalMem2022.csv` from [Kaggle](https://www.kaggle.com/datasets/aliakseimartsinovichau/malmem-2022) and place it in `data/`.

### Run Pipeline

```bash
# 1. Train models
python -m src.models.train

# 2. Generate SHAP explanations
python -m src.explainability.shap_explainer

# 3. Run evaluation
python -m src.models.evaluate

# 4. Malware family classification
python -m src.models.multiclass

# 5. Ensemble
python -m src.models.ensemble

# 6. Adversarial robustness
python -m src.models.adversarial

# 7. Feature analysis
python -m src.models.feature_analysis

# 8. Launch dashboard
streamlit run app.py
```

### Run Tests

```bash
pytest tests/ -v
# Expected: 23 passed
```

---

## 🔬 Key Research Findings

1. **svcscan.nservices is the dominant feature** — achieves 99.79% accuracy alone
2. **Only 15 features needed for 100% accuracy** — significant dimensionality reduction possible
3. **Model never reaches 50% evasion** under adversarial perturbation — highly robust
4. **17 highly correlated feature pairs** — redundancy confirms robustness
5. **Binary detection: 100% | Family attribution: 77.88%** — consistent with published literature

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.12 |
| ML Models | XGBoost, LightGBM, RandomForest |
| Explainability | SHAP (TreeExplainer) |
| Dashboard | Streamlit |
| Visualisation | Matplotlib, Seaborn, Plotly |
| PDF Reports | ReportLab |
| Testing | pytest (23 tests) |
| Dataset | CIC-MalMem2022 |

---

## 📄 License

This project is for academic purposes only.
Dataset: CIC-MalMem2022 — used under research license.