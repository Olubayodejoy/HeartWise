"""Reproducible educational evaluation; not a clinical risk tool."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
SEED = 42
TASKS = {
    'clinical': ('heart.csv', 'HeartDisease'),
    'lifestyle': ('heart_risk_data.csv', 'HeartDiseaseRisk'),
}

def load_data(task):
    filename, target = TASKS[task]
    raw = pd.read_csv(ROOT / 'data' / filename)
    audit = {'rows': len(raw), 'columns': len(raw.columns),
             'missing': raw.isna().sum().to_dict(), 'duplicates': int(raw.duplicated().sum()),
             'class_counts': raw[target].value_counts().sort_index().to_dict(),
             'sex_distribution': raw.groupby('Sex')[target].agg(['size', 'mean']).to_dict('index')}
    df = raw.drop_duplicates().copy()
    if task == 'clinical':
        for col in ['RestingBP', 'Cholesterol']:
            audit[f'{col}_zero'] = int((df[col] == 0).sum())
            df[col] = df[col].replace(0, np.nan)
    return df, target, audit

def make_pipeline(X, estimator):
    categorical = X.select_dtypes(include=['object', 'string', 'category']).columns.tolist()
    numeric = [c for c in X if c not in categorical]
    preprocess = ColumnTransformer([
        ('num', Pipeline([('impute', SimpleImputer(strategy='median', add_indicator=True)),
                          ('scale', StandardScaler())]), numeric),
        ('cat', Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
                          ('encode', OneHotEncoder(handle_unknown='ignore'))]), categorical),
    ])
    return Pipeline([('preprocess', preprocess), ('model', estimator)])

def metrics(y, p):
    pred = (p >= .5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {'n': len(y), 'positives': int(np.sum(y)), 'accuracy': accuracy_score(y, pred),
            'balanced_accuracy': balanced_accuracy_score(y, pred),
            'precision': precision_score(y, pred, zero_division=0),
            'recall': recall_score(y, pred, zero_division=0) if tp+fn else None,
            'specificity': tn/(tn+fp) if tn+fp else None,
            'roc_auc': roc_auc_score(y, p) if len(np.unique(y)) == 2 else None,
            'brier': brier_score_loss(y, p), 'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)}

def subgroup_metrics(X, y, p):
    frame = pd.DataFrame({'sex': X['Sex'].to_numpy(), 'age': X['Age'].to_numpy(),
                          'y': y.to_numpy(), 'p': p})
    frame['age_band'] = pd.cut(frame.age, [-np.inf, 44, 59, np.inf], labels=['<45', '45–59', '60+'])
    records = []
    for key in ['sex', 'age_band']:
        for value, part in frame.groupby(key, observed=True):
            records.append({'group': key, 'value': str(value), **metrics(part.y, part.p)})
    return records

def run(task):
    df, target, audit = load_data(task)
    X, y = df.drop(columns=target), df[target]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.25, stratify=y, random_state=SEED)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    candidates = {'dummy': DummyClassifier(strategy='prior'),
                  'logistic': LogisticRegression(max_iter=2000, random_state=SEED),
                  'forest': RandomForestClassifier(n_estimators=200, min_samples_leaf=4, random_state=SEED, n_jobs=-1)}
    scores = {}
    for name, estimator in candidates.items():
        result = cross_validate(make_pipeline(X_train, estimator), X_train, y_train, cv=cv,
                                scoring=['roc_auc', 'balanced_accuracy', 'neg_brier_score'])
        scores[name] = {k.removeprefix('test_'): float(v.mean()) for k,v in result.items() if k.startswith('test_')}
    winner = max(scores, key=lambda key: scores[key]['roc_auc'])
    model = make_pipeline(X_train, clone(candidates[winner])).fit(X_train, y_train)
    p = model.predict_proba(X_test)[:, 1]
    # Descriptive sensitivity check only; not a second model selection on the test set.
    no_sex = make_pipeline(X_train.drop(columns='Sex'), clone(candidates[winner]))
    no_sex.fit(X_train.drop(columns='Sex'), y_train)
    p_no_sex = no_sex.predict_proba(X_test.drop(columns='Sex'))[:,1]
    report = {'task': task, 'audit': audit, 'train_n': len(X_train), 'test_n': len(X_test),
              'cv': scores, 'selected': winner, 'holdout': metrics(y_test,p),
              'subgroups': subgroup_metrics(X_test,y_test,p),
              'without_sex_holdout': metrics(y_test,p_no_sex),
              'without_sex_subgroups': subgroup_metrics(X_test,y_test,p_no_sex)}
    return model, report

if __name__ == '__main__':
    out = ROOT / 'artifacts'
    out.mkdir(exist_ok=True)
    for task in TASKS:
        model, report = run(task)
        joblib.dump(model, out/f'{task}_pipeline.joblib', compress=3)
        (out/f'{task}_evaluation.json').write_text(json.dumps(report, indent=2, default=lambda x: x.item()), encoding='utf-8')
        print(task, report['selected'], report['holdout'])
