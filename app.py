"""
Fileless Malware Detection — Streamlit Dashboard
Real-time detection using memory forensics features + SHAP explanations.
"""
from datetime import datetime
import warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore", message="X does not have valid feature names")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st
import joblib
import shap
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).resolve().parent
MODELS_DIR  = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title = "Fileless Malware Detector",
    page_icon  = "🛡️",
    layout     = "wide"
)

# ── Load model + scaler (cached) ─────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model  = joblib.load(MODELS_DIR / "best_model.pkl")
    scaler = joblib.load(MODELS_DIR / "scaler.pkl")
    return model, scaler

@st.cache_data
def load_dataset():
    from src.preprocessing.data_loader import load_data, encode_labels, split_features_target
    df = load_data()
    df = encode_labels(df)
    X, y = split_features_target(df)
    return X, y

model, scaler = load_artifacts()
X_full, y_full = load_dataset()
FEATURE_NAMES = X_full.columns.tolist()

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.image("https://img.icons8.com/color/96/shield.png", width=80)
st.sidebar.title("🛡️ Malware Detector")
st.sidebar.markdown("---")
mode = st.sidebar.radio (
    "Select Mode",
    ["🏠 Overview", "🔬 Analyse Sample", "📊 Model Performance",
     "🧠 SHAP Explanations", "📈 Evaluation & Robustness",
     "🦠 Malware Families", "🔍 Scan Memory Dump",
     "⚔️ Adversarial Robustness", "🗳️ Ensemble",
     "🔗 Feature Analysis"]
)

st.sidebar.markdown("---")
st.sidebar.caption("CIC-MalMem2022 · LightGBM · SHAP")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Overview
# ══════════════════════════════════════════════════════════════════════════════
if mode == "🏠 Overview":
    st.title("🛡️ Fileless Malware Detection using Memory Forensics & ML")
    st.markdown("""
    > **Fileless malware** operates entirely in memory — no files on disk —
    > making traditional antivirus solutions ineffective.
    > This system detects it using **Volatility memory forensics features**
    > and an ensemble of **XGBoost, LightGBM, and Random Forest** classifiers.
    """)

    st.markdown("---")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Dataset",       "CIC-MalMem2022")
    col2.metric("Total Samples", "58,596")
    col3.metric("Features",      "55")
    col4.metric("Best Accuracy", "100.00%")

    st.markdown("---")
    st.subheader("🔍 How It Works")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("**Step 1 — Memory Forensics**\n\nVolatility plugins extract features from memory dumps: process lists, DLL loads, handle counts, service scans, kernel callbacks.")
    with col2:
        st.info("**Step 2 — ML Detection**\n\nLightGBM ensemble classifier analyses 55 forensic features to detect fileless malware patterns with 100% accuracy.")
    with col3:
        st.info("**Step 3 — Explainability**\n\nSHAP (TreeExplainer) reveals which features drove each decision — providing transparent, auditable detections.")

    st.markdown("---")
    st.subheader("📂 Dataset Distribution")
    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.pie([29298, 29298], labels=["Benign", "Malware"],
               colors=["#2196F3", "#E63946"],
               autopct="%1.1f%%", startangle=90,
               textprops={"fontsize": 12})
        ax.set_title("Class Distribution", fontweight="bold")
        st.pyplot(fig)
        plt.close()
    with col2:
        st.markdown("### Volatility Plugin Features")
        plugins = {
            "pslist"    : "Process list statistics",
            "dlllist"   : "DLL load information",
            "handles"   : "Handle count analysis",
            "ldrmodules": "Loader module checks",
            "malfind"   : "Memory injection detection",
            "psxview"   : "Cross-view process hiding",
            "modules"   : "Kernel module listing",
            "svcscan"   : "Service enumeration",
            "callbacks" : "Kernel callback hooks",
        }
        for plugin, desc in plugins.items():
            st.markdown(f"- **`{plugin}`** — {desc}")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — Analyse Sample
# ══════════════════════════════════════════════════════════════════════════════
elif mode == "🔬 Analyse Sample":
    st.title("🔬 Analyse a Memory Sample")
    st.markdown("Select a sample from the dataset or pick a random one.")

    # Initialise session state
    if "sample_idx" not in st.session_state:
        st.session_state.sample_idx = 0

    col1, col2 = st.columns([3, 1])
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🎲 Random Sample"):
            st.session_state.sample_idx = int(
                np.random.randint(0, len(X_full))
            )
            st.session_state.sample_input = st.session_state.sample_idx

    with col1:
        chosen = st.number_input(
            "Sample index (0 to {})".format(len(X_full) - 1),
            min_value=0,
            max_value=len(X_full) - 1,
            value=st.session_state.sample_idx,
            step=1,
            key="sample_input",
            on_change=lambda: st.session_state.update(
                {"sample_idx": st.session_state.sample_input}
            )
        )

    sample_idx = st.session_state.sample_idx

    sample_idx = st.session_state.sample_idx
    st.info(f"📌 Analysing sample **#{sample_idx:,}** of {len(X_full):,}")

    # Get sample
    X_sample   = X_full.iloc[[sample_idx]]
    true_label = y_full.iloc[sample_idx]
    true_text  = "🔴 Malware" if true_label == 1 else "🟢 Benign"

    # Scale + predict
    X_scaled   = scaler.transform(X_sample.values)
    prediction = model.predict(X_scaled)[0]
    proba      = model.predict_proba(X_scaled)[0]
    pred_text  = "🔴 Malware" if prediction == 1 else "🟢 Benign"
    confidence = proba[int(prediction)] * 100

    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    col1.metric("True Label",  true_text)
    col2.metric("Prediction",  pred_text)
    col3.metric("Confidence",  f"{confidence:.2f}%")

    correct = prediction == true_label
    if correct:
        st.success("✅ Correct prediction!")
    else:
        st.error("❌ Misclassification")

    st.markdown("---")
    st.subheader("📋 Feature Values (Top 20 by SHAP importance)")
    importance_csv = REPORTS_DIR / "shap_feature_importance.csv"
    if importance_csv.exists():
        imp_df    = pd.read_csv(importance_csv)
        top_feats = imp_df["feature"].head(20).tolist()
        feat_vals = X_sample[top_feats].T.reset_index()
        feat_vals.columns = ["Feature", "Value"]
        feat_vals["Value"] = feat_vals["Value"].apply(lambda x: f"{x:.4f}")
        st.dataframe(feat_vals, use_container_width=True, hide_index=True)

    # Live SHAP for THIS specific sample
    st.markdown("---")
    st.subheader(f"🧠 SHAP Explanation — Sample #{sample_idx:,}")
    with st.spinner("Computing SHAP values for this sample..."):
        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X_scaled)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        exp = shap.Explanation(
            values        = shap_vals[0],
            base_values   = explainer.expected_value
                            if not isinstance(explainer.expected_value, list)
                            else explainer.expected_value[1],
            data          = X_scaled[0],
            feature_names = FEATURE_NAMES
        )
        fig, ax = plt.subplots(figsize=(10, 6))
        shap.plots.waterfall(exp, max_display=15, show=False)
        plt.title(f"Sample #{sample_idx:,} — {'Malware' if prediction==1 else 'Benign'} ({confidence:.1f}% confidence)",
                  fontsize=11, fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — Model Performance
# ══════════════════════════════════════════════════════════════════════════════
elif mode == "📊 Model Performance":
    st.title("📊 Model Performance")

    import json
    results_path = REPORTS_DIR / "model_results.json"
    if not results_path.exists():
        st.error("Run training first: python -m src.models.train")
        st.stop()

    with open(results_path) as f:
        results = json.load(f)

    df_results = pd.DataFrame(results)

    st.subheader("📈 Metrics Comparison")
    metrics_cols = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    display_df = df_results[["model"] + metrics_cols].copy()
    for col in metrics_cols:
        display_df[col] = display_df[col].apply(lambda x: f"{x:.2f}%")
    st.dataframe(display_df, use_container_width=True)

    st.markdown("---")
    st.subheader("📊 Performance Bar Chart")
    fig, ax = plt.subplots(figsize=(10, 5))
    x     = np.arange(len(df_results))
    width = 0.15
    colors = ["#2196F3", "#4CAF50", "#E63946", "#FF9800", "#9C27B0"]
    for i, metric in enumerate(metrics_cols):
        ax.bar(x + i * width, df_results[metric],
               width, label=metric.upper(), color=colors[i])
    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(df_results["model"], fontsize=11)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(98, 100.5)
    ax.set_title("Model Comparison — All Metrics", fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown("---")
    st.subheader("🔢 Confusion Matrices")
    cols = st.columns(3)
    for i, row in df_results.iterrows():
        with cols[i]:
            st.markdown(f"**{row['model']}**")
            cm = np.array([
                [row["true_neg"],  row["false_pos"]],
                [row["false_neg"], row["true_pos"]]
            ])
            fig, ax = plt.subplots(figsize=(3.5, 3))
            im = ax.imshow(cm, cmap="Blues")
            ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
            ax.set_xticklabels(["Benign", "Malware"], fontsize=9)
            ax.set_yticklabels(["Benign", "Malware"], fontsize=9)
            for r in range(2):
                for c in range(2):
                    ax.text(c, r, f"{cm[r,c]:,}",
                            ha="center", va="center",
                            color="white" if cm[r,c] > cm.max()/2 else "black",
                            fontsize=11, fontweight="bold")
            ax.set_xlabel("Predicted", fontsize=9)
            ax.set_ylabel("Actual", fontsize=9)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — SHAP Explanations
# ══════════════════════════════════════════════════════════════════════════════
elif mode == "🧠 SHAP Explanations":
    st.title("🧠 SHAP Explainability")
    st.markdown("""
    SHAP (SHapley Additive exPlanations) explains **why** the model
    made each decision — grounded in game theory.
    """)

    tab1, tab2, tab3 = st.tabs([
        "🏆 Global Importance",
        "🐝 Summary Beeswarm",
        "💧 Single Sample Waterfall"
    ])

    with tab1:
        st.subheader("Top 20 Features by Mean |SHAP Value|")
        img_path = FIGURES_DIR / "shap_feature_importance.png"
        if img_path.exists():
            st.image(str(img_path), use_container_width=True)
            imp_df = pd.read_csv(REPORTS_DIR / "shap_feature_importance.csv")
            st.dataframe(imp_df.head(20), use_container_width=True)

    with tab2:
        st.subheader("SHAP Summary — Feature Impact Direction")
        img_path = FIGURES_DIR / "shap_summary_beeswarm.png"
        if img_path.exists():
            st.image(str(img_path), use_container_width=True)
        st.markdown("""
        - **Red** = high feature value · **Blue** = low feature value
        - Right of centre → pushes toward **Malware**
        - Left of centre → pushes toward **Benign**
        """)

    with tab3:
        st.subheader("Single Sample Waterfall Explanation")
        img_path = FIGURES_DIR / "shap_waterfall_sample.png"
        if img_path.exists():
            st.image(str(img_path), use_container_width=True)
        st.markdown("""
        - **Red bars** push the prediction toward Malware
        - **Blue bars** push the prediction toward Benign
        - The final score is the sum of all SHAP values + base value
        """)
# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — Evaluation & Robustness
# ══════════════════════════════════════════════════════════════════════════════
elif mode == "📈 Evaluation & Robustness":
    st.title("📈 Evaluation & Robustness")
    st.markdown("""
    Comprehensive evaluation using **10-fold stratified cross-validation**,
    ROC curves, and Precision-Recall curves — all required for publication.
    """)

    tab1, tab2, tab3, tab4 = st.tabs([
        "🔄 Cross-Validation",
        "📉 ROC Curves",
        "🎯 Precision-Recall",
        "📦 CV Distribution"
    ])

    # ── Tab 1: Cross-Validation Table ────────────────────────────────────────
    with tab1:
        st.subheader("10-Fold Stratified Cross-Validation Results")
        st.markdown("Each model trained and evaluated 10 times on different data splits.")

        cv_path = REPORTS_DIR / "cv_results.json"
        if not cv_path.exists():
            st.error("Run: python -m src.models.evaluate")
            st.stop()

        import json
        with open(cv_path) as f:
            cv_results = json.load(f)

        # Build summary table
        rows = []
        for model_name, metrics in cv_results.items():
            row = {"Model": model_name}
            for metric, vals in metrics.items():
                row[metric.upper()] = f"{vals['mean']:.2f}% ± {vals['std']:.2f}%"
            rows.append(row)

        cv_df = pd.DataFrame(rows)
        st.dataframe(cv_df, use_container_width=True, hide_index=True)

        st.markdown("---")
        st.subheader("Per-Fold F1 Scores")

        # Per-fold detail expander for each model
        for model_name, metrics in cv_results.items():
            with st.expander(f"📊 {model_name} — fold-by-fold breakdown"):
                fold_df = pd.DataFrame({
                    "Fold"     : [f"Fold {i+1}" for i in range(10)],
                    "Accuracy" : [f"{v:.2f}%" for v in metrics["accuracy"]["scores"]],
                    "F1-Score" : [f"{v:.2f}%" for v in metrics["f1"]["scores"]],
                    "ROC-AUC"  : [f"{v:.2f}%" for v in metrics["roc_auc"]["scores"]],
                })
                st.dataframe(fold_df, use_container_width=True, hide_index=True)

        st.markdown("---")

    # ── Tab 2: ROC Curves ────────────────────────────────────────────────────
    with tab2:
        st.subheader("ROC Curves — All Models")
        st.markdown("Area Under Curve (AUC) = 1.0000 for all models.")
        img = FIGURES_DIR / "roc_curves.png"
        if img.exists():
            st.image(str(img), use_container_width=True)
        st.markdown("""
        **Interpretation:**
        - AUC = 1.0 means the model perfectly separates benign from malware
        - All 3 models hug the top-left corner — ideal classifier behaviour
        - The dashed line represents a random classifier (AUC = 0.5)
        """)

    # ── Tab 3: Precision-Recall ───────────────────────────────────────────────
    with tab3:
        st.subheader("Precision-Recall Curves — All Models")
        st.markdown("Average Precision (AP) = 1.0000 for all models.")
        img = FIGURES_DIR / "precision_recall_curves.png"
        if img.exists():
            st.image(str(img), use_container_width=True)
        st.markdown("""
        **Why PR curves matter:**
        - More informative than ROC for security applications
        - A perfect PR curve stays at Precision=1.0 across all Recall values
        - This means zero false positives at any detection threshold
        """)

    # ── Tab 4: CV Boxplot ────────────────────────────────────────────────────
    with tab4:
        st.subheader("Cross-Validation F1 Score Distribution")
        img = FIGURES_DIR / "cv_boxplot.png"
        if img.exists():
            st.image(str(img), use_container_width=True)
        st.markdown("""
        **Interpretation:**
        - Box height = variance across 10 folds (smaller = more stable)
        - All 3 models show near-zero variance — extremely consistent
        - Median line at ~99.99% confirms results are not due to chance
        """)

        # Summary stats
        st.markdown("---")
        st.subheader("📊 Statistical Summary")
        if cv_path.exists():
            summary_rows = []
            for model_name, metrics in cv_results.items():
                f1_scores = metrics["f1"]["scores"]
                summary_rows.append({
                    "Model"  : model_name,
                    "Min F1" : f"{min(f1_scores):.2f}%",
                    "Max F1" : f"{max(f1_scores):.2f}%",
                    "Mean F1": f"{np.mean(f1_scores):.2f}%",
                    "Std F1" : f"{np.std(f1_scores):.4f}%",
                })
            st.dataframe(
                pd.DataFrame(summary_rows),
                use_container_width=True,
                hide_index=True
            )
# ══════════════════════════════════════════════════════════════════════════════
# PAGE 6 — Malware Family Classification
# ══════════════════════════════════════════════════════════════════════════════
elif mode == "🦠 Malware Families":
    st.title("🦠 Malware Family Classification")
    st.markdown("""
    Beyond binary detection, this system identifies the **specific malware family**
    from memory forensics features — classifying across **16 classes**:
    Benign + 5 Ransomware + 5 Spyware + 5 Trojan families.
    """)

    # Load results
    mc_path = REPORTS_DIR / "multiclass_results.json"
    if not mc_path.exists():
        st.error("Run: python -m src.models.multiclass")
        st.stop()

    import json
    with open(mc_path) as f:
        mc_results = json.load(f)

    # Top metrics
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    col1.metric("Overall Accuracy",  f"{mc_results['accuracy']:.2f}%")
    col2.metric("Macro F1-Score",    f"{mc_results['macro_f1']:.2f}%")
    col3.metric("Weighted F1-Score", f"{mc_results['weighted_f1']:.2f}%")

    st.info("""
    **Key insight:** Binary detection (Malware vs Benign) achieves 100% accuracy.
    Family-level attribution reaches 77.88% — reflecting the natural similarity
    between memory signatures of related malware families.
    This is consistent with findings in published memory forensics literature.
    """)

    tab1, tab2, tab3 = st.tabs([
        "📊 Per-Family F1 Scores",
        "🔢 Confusion Matrix",
        "📋 Detailed Report"
    ])

    with tab1:
        st.subheader("F1 Score by Malware Family")
        img = FIGURES_DIR / "multiclass_per_class_f1.png"
        if img.exists():
            st.image(str(img), use_container_width=True)
        st.markdown("""
        - 🟢 **Benign**: 100% — perfect benign detection
        - 🔴 **Ransomware**: 44–56% — similar memory patterns across families
        - 🟠 **Spyware**: 43–81% — TIBS most distinguishable
        - 🟣 **Trojan**: 48–78% — Refroso most distinguishable
        """)

    with tab2:
        st.subheader("Confusion Matrix — 16 Classes")
        img = FIGURES_DIR / "multiclass_confusion_matrix.png"
        if img.exists():
            st.image(str(img), use_container_width=True)
        st.markdown("""
        **Reading the matrix:**
        - Diagonal = correct predictions
        - Off-diagonal = confused families (mostly within same malware type)
        - Notice: almost zero confusion between Benign and any Malware family
        """)

    with tab3:
        st.subheader("Per-Class Detailed Report")
        report = mc_results["per_class_report"]
        rows   = []
        for cls, metrics in report.items():
            if cls in ["accuracy", "macro avg", "weighted avg"]:
                continue
            rows.append({
                "Family"   : cls,
                "Precision": f"{metrics['precision']*100:.2f}%",
                "Recall"   : f"{metrics['recall']*100:.2f}%",
                "F1-Score" : f"{metrics['f1-score']*100:.2f}%",
                "Support"  : int(metrics["support"])
            })
        report_df = pd.DataFrame(rows)
        st.dataframe(report_df, use_container_width=True, hide_index=True)

        st.markdown("---")
        st.subheader("Summary by Malware Type")
        type_data = {
            "Ransomware": [r for r in rows if "Ransomware" in r["Family"]],
            "Spyware"   : [r for r in rows if "Spyware"    in r["Family"]],
            "Trojan"    : [r for r in rows if "Trojan"     in r["Family"]],
        }
        cols = st.columns(3)
        for col, (mtype, families) in zip(cols, type_data.items()):
            with col:
                avg_f1 = np.mean([
                    float(f["F1-Score"].replace("%",""))
                    for f in families
                ])
                st.metric(f"{mtype} Avg F1", f"{avg_f1:.2f}%")
                for f in families:
                    st.markdown(f"- **{f['Family'].split('-')[1]}**: {f['F1-Score']}")
# ══════════════════════════════════════════════════════════════════════════════
# PAGE 7 — Scan Memory Dump
# ══════════════════════════════════════════════════════════════════════════════
elif mode == "🔍 Scan Memory Dump":
    st.title("🔍 Memory Dump Analyser")
    st.markdown("""
    Upload a **Volatility feature CSV** extracted from a memory dump to get
    an instant ML-powered malware verdict with full SHAP explanation.

    This is exactly how the system works in a real SOC workflow:
    **Memory Dump → Volatility → Feature CSV → ML Detection → Report**
    """)

    # ── Download sample files ─────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("📥 Don't have a file? Download a sample to test:")
    col1, col2 = st.columns(2)
    with col1:
        sample_b = ROOT / "data" / "samples" / "sample_benign.csv"
        if sample_b.exists():
            with open(sample_b, "rb") as f:
                st.download_button(
                    label     = "⬇️ Download Benign Sample",
                    data      = f,
                    file_name = "sample_benign.csv",
                    mime      = "text/csv",
                    use_container_width=True
                )
    with col2:
        sample_m = ROOT / "data" / "samples" / "sample_malware.csv"
        if sample_m.exists():
            with open(sample_m, "rb") as f:
                st.download_button(
                    label     = "⬇️ Download Malware Sample",
                    data      = f,
                    file_name = "sample_malware.csv",
                    mime      = "text/csv",
                    use_container_width=True
                )
    st.caption("These are real CIC-MalMem2022 samples. Download, then upload below.")

    # ── File uploader ─────────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("📤 Upload Volatility Feature CSV")
    uploaded = st.file_uploader(
        "Upload a CSV file with 55 Volatility features",
        type=["csv"],
        help="Must contain the same 55 features as CIC-MalMem2022"
    )

    if uploaded is not None:
        try:
            input_df = pd.read_csv(uploaded)

            # Validate features
            missing_cols = [c for c in FEATURE_NAMES
                            if c not in input_df.columns]
            extra_cols   = [c for c in input_df.columns
                            if c not in FEATURE_NAMES]

            if missing_cols:
                st.error(f"❌ Missing {len(missing_cols)} required features: "
                         f"{missing_cols[:5]}...")
                st.stop()

            # Take first row
            sample     = input_df[FEATURE_NAMES].iloc[0]
            X_scaled   = scaler.transform(sample.values.reshape(1, -1))
            prediction = model.predict(X_scaled)[0]
            proba      = model.predict_proba(X_scaled)[0]
            confidence = proba[int(prediction)] * 100

            st.markdown("---")

            # ── Verdict ───────────────────────────────────────────────────────
            if prediction == 1:
                st.error("## 🔴 MALWARE DETECTED")
                verdict_text = "MALWARE"
            else:
                st.success("## 🟢 SYSTEM CLEAN — Benign")
                verdict_text = "BENIGN"

            col1, col2, col3 = st.columns(3)
            col1.metric("Verdict",      verdict_text)
            col2.metric("Confidence",   f"{confidence:.2f}%")
            col3.metric("Malware Prob", f"{proba[1]*100:.2f}%")

            # ── Gauge ─────────────────────────────────────────────────────────
            import plotly.graph_objects as go
            fig = go.Figure(go.Indicator(
                mode  = "gauge+number",
                value = round(proba[1] * 100, 2),
                title = {"text": "Malware Probability (%)"},
                gauge = {
                    "axis" : {"range": [0, 100]},
                    "bar"  : {"color": "#E63946"},
                    "steps": [
                        {"range": [0,  30], "color": "#4CAF50"},
                        {"range": [30, 70], "color": "#FF9800"},
                        {"range": [70, 100],"color": "#E63946"},
                    ],
                    "threshold": {
                        "line" : {"color": "white", "width": 4},
                        "thickness": 0.75,
                        "value": 50
                    }
                }
            ))
            fig.update_layout(height=280, margin=dict(t=50, b=0))
            st.plotly_chart(fig, use_container_width=True)

            # ── Feature values ────────────────────────────────────────────────
            st.markdown("---")
            st.subheader("📋 Top 15 Feature Values")
            imp_df    = pd.read_csv(REPORTS_DIR / "shap_feature_importance.csv")
            top_feats = imp_df["feature"].head(15).tolist()
            feat_vals = pd.DataFrame({
                "Feature": top_feats,
                "Value"  : [round(sample[f], 4) for f in top_feats]
            })
            st.dataframe(feat_vals, use_container_width=True, hide_index=True)

            # ── SHAP explanation ──────────────────────────────────────────────
            st.markdown("---")
            st.subheader("🧠 SHAP Explanation — Why this verdict?")
            with st.spinner("Computing SHAP values..."):
                explainer = shap.TreeExplainer(model)
                shap_vals = explainer.shap_values(X_scaled)
                if isinstance(shap_vals, list):
                    shap_vals = shap_vals[1]
                exp = shap.Explanation(
                    values        = shap_vals[0],
                    base_values   = explainer.expected_value
                                    if not isinstance(explainer.expected_value, list)
                                    else explainer.expected_value[1],
                    data          = X_scaled[0],
                    feature_names = FEATURE_NAMES
                )
                fig2, ax = plt.subplots(figsize=(10, 6))
                shap.plots.waterfall(exp, max_display=15, show=False)
                plt.title(
                    f"SHAP Explanation — {verdict_text} "
                    f"({confidence:.1f}% confidence)",
                    fontsize=11, fontweight="bold"
                )
                plt.tight_layout()
                st.pyplot(fig2)
                plt.close()

            # ── PDF Download ──────────────────────────────────────────────────
            st.markdown("---")
            st.subheader("📄 Download Threat Report")
            with st.spinner("Generating PDF report..."):
                from src.utils.report_generator import generate_report
                pdf_bytes = generate_report(
                    model, scaler, sample,
                    feature_names=FEATURE_NAMES
                )
            st.download_button(
                label     = "⬇️ Download PDF Report",
                data      = pdf_bytes,
                file_name = f"threat_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                mime      = "application/pdf",
                use_container_width=True
            )

            # ── Extra cols warning ────────────────────────────────────────────
            if extra_cols:
                st.caption(f"ℹ️ Ignored {len(extra_cols)} extra columns "
                           f"not in feature set: {extra_cols[:3]}...")

        except Exception as e:
            st.error(f"❌ Error processing file: {e}")

    else:
        st.info("👆 Upload a CSV file above, or download a sample first to try it out.")
        st.markdown("""
        **Expected workflow:**
        1. Run Volatility on a memory dump → export plugin outputs as CSV
        2. Upload the CSV here
        3. Get instant ML verdict + SHAP explanation
        4. Download PDF report *(coming soon)*
        """)
# ══════════════════════════════════════════════════════════════════════════════
# PAGE 8 — Adversarial Robustness
# ══════════════════════════════════════════════════════════════════════════════
elif mode == "⚔️ Adversarial Robustness":
    st.title("⚔️ Adversarial Robustness Testing")
    st.markdown("""
    Tests model resilience against **evasion attacks** — simulating a malware
    author trying to manipulate Volatility feature values to avoid detection.
    """)

    adv_path = REPORTS_DIR / "adversarial_results.json"
    if not adv_path.exists():
        st.error("Run: python -m src.models.adversarial")
        st.stop()

    import json
    with open(adv_path) as f:
        adv = json.load(f)

    # Key findings
    eps_10 = adv.get("epsilon_10pct_evasion")
    eps_50 = adv.get("epsilon_50pct_evasion")

    st.markdown("---")
    st.subheader("🔑 Key Findings")
    col1, col2, col3 = st.columns(3)
    col1.metric("ε for 10% Evasion",
                f"{eps_10:.2f}" if eps_10 else "Never",
                help="Higher = more robust")
    col2.metric("ε for 50% Evasion",
                f"{eps_50:.2f}" if eps_50 else "Never ✓",
                help="Never reached = highly robust")
    col3.metric("Max Evasion Rate",
                f"{max(adv['iterative_perturbation']['evasion_rates']):.1f}%",
                help="Even under maximum noise")

    st.success("""
    **Robustness Conclusion:** The model requires perturbation magnitude ε > 1.58
    before evasion exceeds 10%. It **never reaches 50% evasion** — meaning even
    under extreme feature manipulation, the model correctly identifies malware
    more than half the time. This demonstrates strong adversarial robustness
    suitable for real-world deployment.
    """)

    st.markdown("---")
    tab1, tab2, tab3 = st.tabs([
        "📈 Evasion Curve",
        "🎯 Feature Zeroing",
        "🌡️ Confidence Heatmap"
    ])

    with tab1:
        st.subheader("Evasion Rate vs Perturbation Magnitude")
        st.markdown("""
        Gaussian noise of increasing magnitude added to all 55 features.
        Shows how much an attacker needs to corrupt data to evade detection.
        """)
        img = FIGURES_DIR / "adversarial_evasion_curve.png"
        if img.exists():
            st.image(str(img), use_container_width=True)
        st.markdown("""
        - **ε = 0.0** → 0% evasion (model perfectly detects all malware)
        - **ε = 1.58** → 10% evasion (first significant evasion threshold)
        - **ε = 2.0** → model still never fooled >50% of the time
        """)

    with tab2:
        st.subheader("Feature Zeroing Attack")
        st.markdown("""
        Top SHAP features zeroed out one by one.
        Simulates malware hiding its most distinctive memory indicators.
        """)
        img = FIGURES_DIR / "adversarial_feature_zeroing.png"
        if img.exists():
            st.image(str(img), use_container_width=True)

        # Table
        zero_data = adv["feature_zeroing"]
        zero_df   = pd.DataFrame([
            {"Features Zeroed": int(k),
             "Evasion Rate"   : f"{v:.1f}%",
             "Status"         : "🟢 Robust" if v < 10
                                else "🟠 Moderate" if v < 50
                                else "🔴 Vulnerable"}
            for k, v in zero_data.items()
        ])
        st.dataframe(zero_df, use_container_width=True, hide_index=True)

    with tab3:
        st.subheader("Confidence Distribution Heatmap")
        st.markdown("""
        Shows how malware detection confidence shifts as noise increases.
        High confidence (top rows) should persist even under perturbation.
        """)
        img = FIGURES_DIR / "adversarial_confidence_heatmap.png"
        if img.exists():
            st.image(str(img), use_container_width=True)

    st.markdown("---")
    st.subheader("📚 Research Significance")
    st.markdown("""
    | Attack Type | Method | Finding |
    |-------------|--------|---------|
    | Gaussian Noise | Add random noise ε to all features | Robust until ε=1.58 |
    | Feature Zeroing | Zero top-N SHAP features | Model uses redundant features |
    | Confidence Analysis | Track prediction confidence under attack | Gradual degradation, not sudden collapse |

    These results demonstrate that the model does not rely on a single feature,
    making it **resilient to targeted evasion** — a key requirement for
    production security systems.
    """)
# ══════════════════════════════════════════════════════════════════════════════
# PAGE 10 — Feature Analysis
# ══════════════════════════════════════════════════════════════════════════════
elif mode == "🔗 Feature Analysis":
    st.title("🔗 Feature Correlation & Selection Analysis")
    st.markdown("""
    Answers two key research questions:
    - **Which features are redundant?** (Correlation Analysis)
    - **How many features do we actually need?** (Selection Experiment)
    """)

    fa_path = REPORTS_DIR / "feature_analysis_results.json"
    if not fa_path.exists():
        st.error("Run: python -m src.models.feature_analysis")
        st.stop()

    import json
    with open(fa_path) as f:
        fa = json.load(f)

    # Key findings
    sel = fa["feature_selection"]["selection_results"]
    k99 = fa["feature_selection"]["min_k_for_99pct"]
    k100 = next((r["k"] for r in sel if r["accuracy"] >= 100.0), None)
    n_high_corr = len(fa["high_correlation_pairs"])

    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    col1.metric("Min Features for 99%",  f"{k99} features")
    col2.metric("Min Features for 100%", f"{k100} features")
    col3.metric("Redundant Feature Pairs", f"{n_high_corr} pairs")

    st.success(f"""
    **Key Finding:** Only **{k100} of 55 features** are needed for 100% detection accuracy.
    The top feature alone (`svcscan.nservices`) achieves **99.79% accuracy** —
    confirming it as the dominant memory forensics indicator for fileless malware.
    """)

    st.markdown("---")
    tab1, tab2, tab3, tab4 = st.tabs([
        "📉 Feature Selection Curve",
        "🌡️ Correlation Heatmap",
        "🔌 Plugin Contribution",
        "📋 Correlation Pairs"
    ])

    with tab1:
        st.subheader("Accuracy vs Number of Features")
        st.markdown("""
        Each point shows model accuracy when trained on only the top-k
        most important SHAP features. Reveals the minimum viable feature set.
        """)
        img = FIGURES_DIR / "feature_selection_curve.png"
        if img.exists():
            st.image(str(img), width=750)

        # Table
        sel_df = pd.DataFrame(sel)
        sel_df.columns = ["K Features", "Accuracy (%)", "F1-Score (%)"]
        sel_df["Status"] = sel_df["Accuracy (%)"].apply(
            lambda x: "🟢 100%" if x >= 100 else
                      "🟡 ≥99%" if x >= 99  else "🔴 <99%"
        )
        st.dataframe(sel_df, use_container_width=True, hide_index=True)

    with tab2:
        st.subheader(f"Correlation Heatmap — Top 20 SHAP Features")
        st.markdown("""
        Shows pairwise correlations between the most important features.
        High correlation (green/red) = redundant features that carry similar information.
        """)
        img = FIGURES_DIR / "feature_correlation_heatmap.png"
        if img.exists():
            st.image(str(img), width=750)

    with tab3:
        st.subheader("Volatility Plugin Contribution")
        st.markdown("""
        Total SHAP importance summed per Volatility plugin.
        Shows which memory forensics plugins matter most for detection.
        """)
        img = FIGURES_DIR / "plugin_contribution.png"
        if img.exists():
            st.image(str(img), width=750)
        st.markdown("""
        - **svcscan** dominates — service scanning is the strongest indicator
        - **handles** second — handle counts reveal malware behaviour
        - **pslist** third — process list anomalies are consistently useful
        """)

    with tab4:
        st.subheader(f"Highly Correlated Feature Pairs (>0.85)")
        st.markdown("""
        These feature pairs carry redundant information.
        Removing one from each pair would reduce dimensionality without losing accuracy.
        """)
        if fa["high_correlation_pairs"]:
            corr_df = pd.DataFrame(fa["high_correlation_pairs"])
            corr_df.columns = ["Feature 1", "Feature 2", "Correlation"]
            corr_df["Strength"] = corr_df["Correlation"].apply(
                lambda x: "🔴 Very High" if abs(x) > 0.95 else
                          "🟠 High"      if abs(x) > 0.90 else "🟡 Moderate"
            )
            st.dataframe(corr_df, use_container_width=True, hide_index=True)
        else:
            st.info("No highly correlated pairs found.")

    st.markdown("---")
    st.subheader("📚 Research Implications")
    st.markdown(f"""
    | Finding | Value | Implication |
    |---------|-------|-------------|
    | Min features for 99% accuracy | {k99} | Extremely efficient detection |
    | Min features for 100% accuracy | {k100} | Reduced feature extraction overhead |
    | Redundant feature pairs | {n_high_corr} | Dimensionality reduction opportunity |
    | Strongest single feature | svcscan.nservices | Primary detection indicator |
    | Weakest plugin | ldrmodules/psxview | Can be deprioritized in production |
    """)
    