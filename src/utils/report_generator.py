"""
PDF Report Generator for Fileless Malware Detection.
Generates a professional threat analysis report using ReportLab.
"""

import io
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from datetime import datetime
from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table,
    TableStyle, HRFlowable, Image, PageBreak
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT

ROOT = Path(__file__).resolve().parents[2]

# ── Colour palette ────────────────────────────────────────────────────────────
RED    = colors.HexColor("#E63946")
GREEN  = colors.HexColor("#4CAF50")
ORANGE = colors.HexColor("#FF9800")
DARK   = colors.HexColor("#1a1a2e")
GREY   = colors.HexColor("#f5f5f5")
MID    = colors.HexColor("#cccccc")
WHITE  = colors.white
BLACK  = colors.black


def _styles():
    base = getSampleStyleSheet()
    custom = {
        "title": ParagraphStyle(
            "title", parent=base["Title"],
            fontSize=22, textColor=DARK,
            spaceAfter=4, alignment=TA_CENTER, fontName="Helvetica-Bold"
        ),
        "subtitle": ParagraphStyle(
            "subtitle", parent=base["Normal"],
            fontSize=11, textColor=colors.HexColor("#555555"),
            spaceAfter=2, alignment=TA_CENTER
        ),
        "h1": ParagraphStyle(
            "h1", parent=base["Heading1"],
            fontSize=13, textColor=DARK,
            spaceBefore=14, spaceAfter=5, fontName="Helvetica-Bold",
            borderPad=2
        ),
        "body": ParagraphStyle(
            "body", parent=base["Normal"],
            fontSize=9, textColor=colors.HexColor("#333333"),
            spaceAfter=4, leading=14
        ),
        "small": ParagraphStyle(
            "small", parent=base["Normal"],
            fontSize=8, textColor=colors.HexColor("#666666"),
            spaceAfter=2
        ),
        "verdict_clean": ParagraphStyle(
            "verdict_clean", parent=base["Normal"],
            fontSize=18, textColor=GREEN,
            spaceAfter=6, alignment=TA_CENTER, fontName="Helvetica-Bold"
        ),
        "verdict_mal": ParagraphStyle(
            "verdict_mal", parent=base["Normal"],
            fontSize=18, textColor=RED,
            spaceAfter=6, alignment=TA_CENTER, fontName="Helvetica-Bold"
        ),
        "footer": ParagraphStyle(
            "footer", parent=base["Normal"],
            fontSize=7, textColor=colors.HexColor("#999999"),
            alignment=TA_CENTER
        ),
    }
    return custom


def _shap_figure(model, scaler, sample_values,
                 feature_names, verdict_text, confidence) -> io.BytesIO:
    """Render SHAP waterfall and return as PNG bytes."""
    import warnings
    warnings.filterwarnings("ignore")

    X_scaled  = scaler.transform(sample_values.reshape(1, -1))
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X_scaled)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]

    base_val = (explainer.expected_value
                if not isinstance(explainer.expected_value, list)
                else explainer.expected_value[1])

    exp = shap.Explanation(
        values        = shap_vals[0],
        base_values   = base_val,
        data          = X_scaled[0],
        feature_names = feature_names
    )

    fig, _ = plt.subplots(figsize=(8, 5))
    shap.plots.waterfall(exp, max_display=12, show=False)
    plt.title(f"SHAP Explanation — {verdict_text} ({confidence:.1f}% confidence)",
              fontsize=10, fontweight="bold")
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close()
    buf.seek(0)
    return buf


def generate_report(model, scaler, sample,
                    feature_names: list,
                    filename: str = "threat_report.pdf") -> io.BytesIO:
    """
    Generate a professional PDF threat report.
    Returns PDF bytes ready for Streamlit download.
    """
    import warnings, numpy as np
    warnings.filterwarnings("ignore")

    # ── Prediction ────────────────────────────────────────────────────────────
    X_scaled   = scaler.transform(
                    np.array(sample[feature_names].values).reshape(1, -1))
    prediction = model.predict(X_scaled)[0]
    proba      = model.predict_proba(X_scaled)[0]
    confidence = proba[int(prediction)] * 100
    is_malware = prediction == 1
    verdict    = "MALWARE DETECTED" if is_malware else "SYSTEM CLEAN"
    verdict_color = RED if is_malware else GREEN
    timestamp  = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    st  = _styles()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=letter,
        leftMargin=0.75*inch, rightMargin=0.75*inch,
        topMargin=0.75*inch,  bottomMargin=0.75*inch
    )
    story = []

    # ── Header ────────────────────────────────────────────────────────────────
    story.append(Paragraph("Fileless Malware Detection System", st["title"]))
    story.append(Paragraph("Memory Forensics Threat Analysis Report", st["subtitle"]))
    story.append(Paragraph(f"Generated: {timestamp}", st["subtitle"]))
    story.append(HRFlowable(width="100%", thickness=2,
                             color=DARK, spaceAfter=10))

    # ── Verdict banner ────────────────────────────────────────────────────────
    verdict_style = st["verdict_mal"] if is_malware else st["verdict_clean"]
    story.append(Paragraph(
        f"{'🔴' if is_malware else '🟢'}  VERDICT: {verdict}", verdict_style
    ))

    # Summary metrics table
    metric_data = [
        ["Metric", "Value"],
        ["Verdict",          verdict],
        ["Confidence",       f"{confidence:.2f}%"],
        ["Benign Probability",   f"{proba[0]*100:.2f}%"],
        ["Malware Probability",  f"{proba[1]*100:.2f}%"],
        ["Model Used",       "LightGBM (Best Model)"],
        ["Dataset",          "CIC-MalMem2022"],
        ["Analysis Time",    timestamp],
    ]
    metric_table = Table(metric_data, colWidths=[2.8*inch, 4.2*inch])
    metric_table.setStyle(TableStyle([
        ("BACKGROUND",  (0, 0), (-1, 0), DARK),
        ("TEXTCOLOR",   (0, 0), (-1, 0), WHITE),
        ("FONTNAME",    (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",    (0, 0), (-1, 0), 10),
        ("BACKGROUND",  (0, 1), (-1, 1),
         colors.HexColor("#ffebee") if is_malware else colors.HexColor("#e8f5e9")),
        ("TEXTCOLOR",   (0, 1), (-1, 1), verdict_color),
        ("FONTNAME",    (0, 1), (-1, 1), "Helvetica-Bold"),
        ("ROWBACKGROUNDS", (0, 2), (-1, -1), [WHITE, GREY]),
        ("FONTSIZE",    (0, 1), (-1, -1), 9),
        ("GRID",        (0, 0), (-1, -1), 0.5, MID),
        ("LEFTPADDING",  (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING",   (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 5),
    ]))
    story.append(Spacer(1, 8))
    story.append(metric_table)
    story.append(Spacer(1, 14))

    # ── Top Features ──────────────────────────────────────────────────────────
    story.append(HRFlowable(width="100%", thickness=1, color=MID, spaceAfter=6))
    story.append(Paragraph("Top 15 Forensic Feature Values", st["h1"]))
    story.append(Paragraph(
        "Key Volatility plugin outputs used by the model for this prediction.",
        st["body"]
    ))

    # Load SHAP importance order
    import pandas as pd
    imp_path = ROOT / "reports" / "shap_feature_importance.csv"
    if imp_path.exists():
        imp_df    = pd.read_csv(imp_path)
        top_feats = imp_df["feature"].head(15).tolist()
    else:
        top_feats = feature_names[:15]

    feat_data = [["#", "Feature", "Value", "Importance"]]
    for i, feat in enumerate(top_feats, 1):
        val     = sample.get(feat, 0)
        imp_val = (imp_df[imp_df["feature"] == feat]["importance"].values[0]
                   if imp_path.exists() else "-")
        feat_data.append([
            str(i), feat,
            f"{val:.4f}" if isinstance(val, float) else str(val),
            f"{imp_val:.4f}" if isinstance(imp_val, float) else str(imp_val)
        ])

    feat_table = Table(feat_data,
                       colWidths=[0.3*inch, 3.4*inch, 1.2*inch, 1.1*inch])
    feat_table.setStyle(TableStyle([
        ("BACKGROUND",   (0, 0), (-1, 0), DARK),
        ("TEXTCOLOR",    (0, 0), (-1, 0), WHITE),
        ("FONTNAME",     (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",     (0, 0), (-1, -1), 8),
        ("ROWBACKGROUNDS",(0, 1), (-1, -1), [WHITE, GREY]),
        ("GRID",         (0, 0), (-1, -1), 0.5, MID),
        ("LEFTPADDING",  (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING",   (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 4),
        ("ALIGN",        (2, 0), (-1, -1), "RIGHT"),
    ]))
    story.append(feat_table)

    # ── SHAP Plot ─────────────────────────────────────────────────────────────
    story.append(PageBreak())
    story.append(Paragraph("SHAP Explanation", st["h1"]))
    story.append(Paragraph(
        "SHAP (SHapley Additive exPlanations) shows which features pushed "
        "the prediction toward Malware (red) or Benign (blue).",
        st["body"]
    ))

    try:
        shap_buf = _shap_figure(
            model, scaler,
            np.array(sample[feature_names].values, dtype=float),
            feature_names, verdict, confidence
        )
        shap_img = Image(shap_buf, width=6.5*inch, height=4*inch)
        story.append(Spacer(1, 6))
        story.append(shap_img)
    except Exception as e:
        story.append(Paragraph(f"SHAP plot unavailable: {e}", st["small"]))

    # ── Recommendations ───────────────────────────────────────────────────────
    story.append(Spacer(1, 12))
    story.append(HRFlowable(width="100%", thickness=1, color=MID, spaceAfter=6))
    story.append(Paragraph("Recommendations", st["h1"]))

    if is_malware:
        recs = [
            "1. <b>Isolate</b> the affected system from the network immediately.",
            "2. <b>Preserve</b> the memory dump for forensic investigation.",
            "3. <b>Run</b> a full Volatility analysis to identify injection points.",
            "4. <b>Check</b> svcscan and malfind outputs for suspicious entries.",
            "5. <b>Escalate</b> to incident response team for containment.",
            "6. <b>Review</b> recent process creation and network connections.",
        ]
    else:
        recs = [
            "1. System appears <b>clean</b> based on memory forensics features.",
            "2. <b>Continue</b> regular memory monitoring as per security policy.",
            "3. <b>Maintain</b> endpoint detection and response (EDR) coverage.",
            "4. <b>Schedule</b> next memory dump analysis within 24 hours.",
            "5. <b>Review</b> any anomalous network activity independently.",
        ]

    for rec in recs:
        story.append(Paragraph(rec, st["body"]))

    # ── Footer ────────────────────────────────────────────────────────────────
    story.append(Spacer(1, 20))
    story.append(HRFlowable(width="100%", thickness=1, color=MID, spaceAfter=4))
    story.append(Paragraph(
        "Fileless Malware Detection System | "
        "Sreenidhi Institute of Science and Technology | "
        "CIC-MalMem2022 Dataset | LightGBM + SHAP",
        st["footer"]
    ))
    story.append(Paragraph(
        "This report is generated automatically by an ML model. "
        "Always validate findings with a qualified security analyst.",
        st["footer"]
    ))

    doc.build(story)
    buf.seek(0)
    return buf