import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import RobustScaler
import lightgbm as lgb

print('Loading dataset...')
df = pd.read_csv('data/Obfuscated-MalMem2022.csv')
df = df.drop(columns=['Category'])
df['Class'] = (df['Class'] == 'Malware').astype(int)
X = df.drop(columns=['Class'])
y = df['Class'].to_numpy()

print('Dropping correlated features...')
corr_matrix = X.corr().abs()
upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
to_drop = [col for col in upper.columns if any(upper[col] > 0.85)]
X = X.drop(columns=to_drop)

print(f'Features after correlation filter: {X.shape[1]}')
scaler = RobustScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
X_values = X_scaled.to_numpy()

baselines = [
    ('Logistic Regression', LogisticRegression(max_iter=1000, random_state=42)),
    ('Naive Bayes', GaussianNB()),
    ('SVM (RBF)', SVC(kernel='rbf', probability=True, random_state=42)),
    ('MLP (1-layer)', MLPClassifier(hidden_layer_sizes=(64,), max_iter=300, random_state=42)),
    ('LightGBM (standalone)', lgb.LGBMClassifier(random_state=42, verbose=-1)),
]

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}

for name, model in baselines:
    print(f'Running: {name}')
    y_pred_all = np.empty_like(y)
    y_prob_all = np.empty_like(y, dtype=float)
    fold = 0
    for train_idx, test_idx in cv.split(X_values, y):
        fold += 1
        print(f'  Fold {fold}/5')
        X_train, X_test = X_values[train_idx], X_values[test_idx]
        y_train = y[train_idx]
        model.fit(X_train, y_train)
        y_pred_all[test_idx] = model.predict(X_test)
        y_prob_all[test_idx] = model.predict_proba(X_test)[:, 1]
    results[name] = {
        'Accuracy': round(accuracy_score(y, y_pred_all) * 100, 2),
        'Precision': round(precision_score(y, y_pred_all) * 100, 2),
        'Recall': round(recall_score(y, y_pred_all) * 100, 2),
        'F1': round(f1_score(y, y_pred_all) * 100, 2),
        'ROC-AUC': round(roc_auc_score(y, y_prob_all) * 100, 2),
    }
    print(f'Completed: {name}')

print('\n{:<28} {:>10} {:>11} {:>9} {:>8} {:>10}'.format('Model', 'Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC'))
print('-' * 75)
for name, r in results.items():
    print('{:<28} {:>9}% {:>10}% {:>8}% {:>7}% {:>9}%'.format(name, r['Accuracy'], r['Precision'], r['Recall'], r['F1'], r['ROC-AUC']))
