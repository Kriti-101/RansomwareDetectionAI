import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings('ignore')

# --- Load your dataset ---
df = pd.read_csv('Obfuscated-MalMem2022.csv')
df = df.drop(columns=['Category'], errors='ignore')
df['Class'] = (df['Class'] == 'Malware').astype(int)

X = df.drop(columns=['Class'])
y = df['Class']

# Drop non-numeric / constant columns
X = X.select_dtypes(include=[np.number])
X = X.loc[:, X.std() > 0]

# Remove correlated features (|r| > 0.85)
corr = X.corr().abs()
upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
to_drop = [col for col in upper.columns if any(upper[col] > 0.85)]
X = X.drop(columns=to_drop)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

scaler = RobustScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# --- Train models ---
lgbm = LGBMClassifier(n_estimators=100, random_state=42)
xgb = XGBClassifier(n_estimators=100, random_state=42,
                     use_label_encoder=False, eval_metric='logloss')
rf = RandomForestClassifier(n_estimators=100, random_state=42)

lgbm.fit(X_train_s, y_train)
xgb.fit(X_train_s, y_train)
rf.fit(X_train_s, y_train)

# --- Soft voting ensemble predict ---
def ensemble_predict(X):
    p = (lgbm.predict_proba(X)[:,1] +
         xgb.predict_proba(X)[:,1] +
         rf.predict_proba(X)[:,1]) / 3
    return (p > 0.5).astype(int)

# --- Get malicious test samples only ---
mal_idx = y_test == 1
X_mal = X_test_s[mal_idx]
y_mal = y_test[mal_idx].values

print(f"Malicious test samples: {len(X_mal)}")
print(f"Baseline accuracy on malicious: {(ensemble_predict(X_mal) == y_mal).mean():.4f}")
print()

# --- FGSM attack (sign-based gradient approximation for tabular) ---
def fgsm_attack(X, epsilon, n_features_perturb=None):
    X_adv = X.copy()
    # Approximate gradient: perturb each feature slightly, 
    # observe probability change, use sign
    base_prob = (lgbm.predict_proba(X)[:,1] +
                 xgb.predict_proba(X)[:,1] +
                 rf.predict_proba(X)[:,1]) / 3
    
    grad_sign = np.zeros_like(X)
    delta = 0.01
    for i in range(X.shape[1]):
        X_pert = X.copy()
        X_pert[:, i] += delta
        new_prob = (lgbm.predict_proba(X_pert)[:,1] +
                    xgb.predict_proba(X_pert)[:,1] +
                    rf.predict_proba(X_pert)[:,1]) / 3
        grad_sign[:, i] = np.sign(new_prob - base_prob)
    
    # Apply perturbation in direction that DECREASES malware probability
    X_adv = X - epsilon * grad_sign
    return X_adv

# --- PGD attack (iterative FGSM) ---
def pgd_attack(X, epsilon, alpha=0.1, num_iter=10):
    X_adv = X.copy()
    for _ in range(num_iter):
        base_prob = (lgbm.predict_proba(X_adv)[:,1] +
                     xgb.predict_proba(X_adv)[:,1] +
                     rf.predict_proba(X_adv)[:,1]) / 3
        grad_sign = np.zeros_like(X_adv)
        delta = 0.01
        for i in range(X_adv.shape[1]):
            X_pert = X_adv.copy()
            X_pert[:, i] += delta
            new_prob = (lgbm.predict_proba(X_pert)[:,1] +
                        xgb.predict_proba(X_pert)[:,1] +
                        rf.predict_proba(X_pert)[:,1]) / 3
            grad_sign[:, i] = np.sign(new_prob - base_prob)
        X_adv = X_adv - alpha * grad_sign
        # Project back to epsilon ball
        X_adv = np.clip(X_adv, X - epsilon, X + epsilon)
    return X_adv

# --- Run experiments ---
epsilons = [0.1, 0.5, 1.0, 1.5, 2.0]

print("=" * 55)
print(f"{'ε':<8} {'FGSM Evasion%':<20} {'PGD Evasion%':<20}")
print("=" * 55)

results = []
for eps in epsilons:
    # FGSM
    X_fgsm = fgsm_attack(X_mal, eps)
    fgsm_preds = ensemble_predict(X_fgsm)
    fgsm_evasion = (fgsm_preds == 0).mean() * 100

    # PGD
    X_pgd = pgd_attack(X_mal, eps)
    pgd_preds = ensemble_predict(X_pgd)
    pgd_evasion = (pgd_preds == 0).mean() * 100

    results.append((eps, fgsm_evasion, pgd_evasion))
    print(f"{eps:<8} {fgsm_evasion:<20.2f} {pgd_evasion:<20.2f}")

print("=" * 55)
