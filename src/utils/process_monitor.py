"""
Real-time System Monitor.
Combines live psutil process inspection with dataset-based
threat simulation for accurate ML-powered demonstration.
"""

import warnings
warnings.filterwarnings("ignore", message="X does not have valid feature names")

import numpy as np
import pandas as pd
import psutil
import joblib
from pathlib import Path
from datetime import datetime


ROOT       = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"
DATA_DIR   = ROOT / "data"


# ── Live process stats (display only — not fed to model) ─────────────────────
def get_process_list() -> list:
    """Get top 20 processes with basic stats for display."""
    procs = []
    for p in psutil.process_iter(['pid', 'name', 'num_threads',
                                   'num_handles', 'status', 'cpu_percent']):
        try:
            procs.append({
                'pid'    : p.info['pid'],
                'name'   : p.info['name'] or 'Unknown',
                'threads': p.info.get('num_threads') or 0,
                'handles': p.info.get('num_handles') or 0,
                'status' : p.info.get('status') or 'unknown',
            })
        except Exception:
            pass
    return sorted(procs, key=lambda x: x['handles'], reverse=True)[:20]


def get_system_stats() -> dict:
    """Get real system stats for display panel."""
    try:
        procs    = list(psutil.process_iter())
        services = list(psutil.win_service_iter())
        conns    = psutil.net_connections()
        nactive  = sum(1 for s in services if s.status() == 'running')
        cpu      = psutil.cpu_percent(interval=0.5)
        mem      = psutil.virtual_memory()
        return {
            'nproc'    : len(procs),
            'nservices': len(services),
            'nactive'  : nactive,
            'nconns'   : len(conns),
            'cpu_pct'  : cpu,
            'mem_pct'  : mem.percent,
            'mem_used' : f"{mem.used / 1e9:.1f} GB",
            'timestamp': datetime.now().strftime("%H:%M:%S"),
        }
    except Exception as e:
        return {'error': str(e), 'timestamp': datetime.now().strftime("%H:%M:%S")}


# ── Dataset-based scoring (accurate ML prediction) ───────────────────────────
def load_random_sample(label: str = "Benign") -> pd.Series:
    """
    Load a random real sample from the dataset.
    label: 'Benign' or 'Malware'
    """
    df  = pd.read_csv(DATA_DIR / "Obfuscated-MalMem2022.csv")
    sub = df[df['Class'] == label].drop(columns=['Category', 'Class'])
    return sub.sample(1, random_state=np.random.randint(0, 10000)).iloc[0]


def score_sample(model, scaler,
                 sample: pd.Series) -> dict:
    """Score a real dataset sample with the ML model."""
    feat_df     = pd.DataFrame([sample])
    feat_scaled = scaler.transform(feat_df.values)
    prediction  = model.predict(feat_scaled)[0]
    proba       = model.predict_proba(feat_scaled)[0]
    confidence  = proba[int(prediction)] * 100
    label       = "🔴 MALWARE DETECTED" if prediction == 1 else "🟢 SYSTEM CLEAN"

    return {
        'prediction'  : int(prediction),
        'label'       : label,
        'confidence'  : round(confidence, 2),
        'benign_prob' : round(proba[0] * 100, 2),
        'malware_prob': round(proba[1] * 100, 2),
        'timestamp'   : datetime.now().strftime("%H:%M:%S"),
        'features'    : sample.to_dict(),
    }


if __name__ == "__main__":
    print("=== System Monitor Test ===\n")
    model  = joblib.load(MODELS_DIR / "best_model.pkl")
    scaler = joblib.load(MODELS_DIR / "scaler.pkl")

    print("--- Scoring a BENIGN sample ---")
    sample = load_random_sample("Benign")
    result = score_sample(model, scaler, sample)
    print(f"Status    : {result['label']}")
    print(f"Confidence: {result['confidence']:.2f}%")

    print("\n--- Scoring a MALWARE sample ---")
    sample = load_random_sample("Malware")
    result = score_sample(model, scaler, sample)
    print(f"Status    : {result['label']}")
    print(f"Confidence: {result['confidence']:.2f}%")

    print("\n--- Live System Stats ---")
    stats = get_system_stats()
    for k, v in stats.items():
        print(f"  {k}: {v}")