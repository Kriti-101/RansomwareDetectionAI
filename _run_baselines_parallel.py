import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import RobustScaler
import lightgbm as lgb

print('Loading dataset...', flush=True)
df = pd.read_csv('data/Obfuscated-MalMem2022.csv')
df = df.drop(columns=['Category'])
df['Class'] = (df['Class'] == 'Malware').astype(int)
X = df.drop(columns=['Class'])
y = df['Class'].to_numpy()

print('Dropping correlated features...', flush=True)
corr_matrix = X.corr().abs()
upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
to_drop = [col for col in upper.columns if any(upper[col] > 0.85)]
X = X.drop(columns=to_drop)

print(f'Features after correlation filter: {X.shape[1]}', flush=True)
scaler = RobustScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
X_values = X_scaled.to_numpy()

baselines = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Naive Bayes': GaussianNB(),
    'SVM (RBF)': SVC(kernel='rbf', probability=True, random_state=42),
    'MLP (1-layer)': MLPClassifier(hidden_layer_sizes=(64,), max_iter=300, random_state=42),
    'LightGBM (standalone)': lgb.LGBMClassifier(random_state=42, verbose=-1),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}

for name, model in baselines.items():
    print(f'Running: {name}', flush=True)
    y_pred = cross_val_predict(model, X_values, y, cv=cv, method='predict', n_jobs=-1)
    y_prob = cross_val_predict(model, X_values, y, cv=cv, method='predict_proba', n_jobs=-1)[:, 1]
    results[name] = {
        'Accuracy': round(accuracy_score(y, y_pred) * 100, 2),
        'Precision': round(precision_score(y, y_pred) * 100, 2),
        'Recall': round(recall_score(y, y_pred) * 100, 2),
        'F1': round(f1_score(y, y_pred) * 100, 2),
        'ROC-AUC': round(roc_auc_score(y, y_prob) * 100, 2),
    }
    print(f"Completed: {name} -> {results[name]}", flush=True)

print('\n{:<28} {:>10} {:>11} {:>9} {:>8} {:>10}'.format(
    'Model', 'Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC'), flush=True)
print('-' * 75, flush=True)
for name, r in results.items():
    print('{:<28} {:>9}% {:>10}% {:>8}% {:>7}% {:>9}%'.format(
        name, r['Accuracy'], r['Precision'], r['Recall'], r['F1'], r['ROC-AUC']), flush=True)
