"""FraudLens | Phase 7: Advanced models in 1994-only nested-safe CV.

Installation (from FraudLens_Starter root):
    uv add xgboost
Execution:
    uv run python scripts/07_advanced_models.py

This is research ONLY: 1995 outcomes, 1996 outcomes and thresholds are NOT used.
The stacking base estimators each own their PREPROCESSING pipeline so internal
cross-validation cannot see held-out fold categories, medians, or scaling.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, precision_recall_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import StackingClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw/carclaims.csv'
SPLIT_METADATA = ROOT / 'docs/04_split_metadata.json'
FEATURE_SETS = ROOT / 'docs/05_research_feature_sets.json'
TIMING = ROOT / 'docs/03_feature_timing_decisions.csv'
REPORTS = ROOT / 'reports'
FIGURES = REPORTS / 'figures'
DOCS = ROOT / 'docs'
SEED = 42
FOLDS = 5
CAPACITY = 0.05


def pipeline_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric = X.select_dtypes(include='number').columns.tolist()
    categorical = [c for c in X if c not in numeric]
    return ColumnTransformer([
        ('num', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
        ]), numeric),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(handle_unknown='ignore')),
        ]), categorical),
    ], sparse_threshold=0.3, remainder='drop')


def make_models(X: pd.DataFrame) -> dict[str, object]:
    # ALL base learners get their own preprocessing fitted inside the relevant CV fold.
    def pip(estimator):
        return Pipeline([
            ('preprocess', pipeline_preprocessor(X)),
            ('classifier', estimator),
        ])

    lr = LogisticRegression(max_iter=2000, C=1.0, solver='lbfgs', random_state=SEED)
    svm = CalibratedClassifierCV(
        estimator=LinearSVC(C=0.3, class_weight='balanced',
                            dual=False, max_iter=3000, random_state=SEED),
        method='sigmoid', cv=3, n_jobs=1,
    )
    xgb = XGBClassifier(
        objective='binary:logistic', n_estimators=140, max_depth=3,
        learning_rate=0.05, subsample=0.9, colsample_bytree=0.9,
        reg_lambda=3.0, min_child_weight=4, tree_method='hist',
        eval_metric='logloss', random_state=SEED, n_jobs=2,
    )
    stack_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED + 1)
    stack = StackingClassifier(
        estimators=[
            ('lr', pip(clone(lr))),
            ('svm', pip(clone(svm))),
            ('xgb', pip(clone(xgb))),
        ],
        final_estimator=LogisticRegression(max_iter=2000, C=1.0,
                                           random_state=SEED),
        stack_method='predict_proba',
        passthrough=False,
        cv=stack_cv,
        n_jobs=1,
    )
    return {
        'svm_linear_calibrated': pip(svm),
        'xgboost_regularized': pip(xgb),
        'stacking_lr_svm_xgb': stack,
    }


def calculate(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {
        'average_precision': float(average_precision_score(y, p)),
        'roc_auc': float(roc_auc_score(y, p)),
        'brier_score': float(brier_score_loss(y, p)),
    }


def top_5(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    k = math.ceil(CAPACITY * len(y))
    if np.ptp(p) < 1e-12:
        return {'review_n': k, 'frauds_top5pct': float('nan'),
                'precision_top5pct': float('nan'),
                'recall_top5pct': float('nan'), 'lift_top5pct': float('nan')}
    # Sort by model score only. True labels NEVER determine membership.
    ix = np.argsort(-p, kind='stable')[:k]
    hits = int(y[ix].sum())
    precision = hits / k
    return {
        'review_n': k,
        'frauds_top5pct': hits,
        'precision_top5pct': precision,
        'recall_top5pct': hits / int(y.sum()),
        'lift_top5pct': precision / float(y.mean()),
    }


def main():
    for f in (RAW, SPLIT_METADATA, FEATURE_SETS, TIMING,
              REPORTS / '06_baseline_cv_summary.csv'):
        if not f.is_file():
            raise FileNotFoundError(f'Missing prerequisite: {f}')
    checksum = hashlib.sha256(RAW.read_bytes()).hexdigest()
    split = json.loads(SPLIT_METADATA.read_text(encoding='utf-8'))
    research = json.loads(FEATURE_SETS.read_text(encoding='utf-8'))
    if (checksum != split['raw_csv_sha256'] or
            checksum != research['raw_csv_sha256']):
        raise RuntimeError('Dataset fingerprint mismatch: STOP and inspect')
    if tuple(split.get(x) for x in ('train_year', 'validation_year', 'locked_test_year')) != (1994, 1995, 1996):
        raise RuntimeError('Unexpected split contract')
    if research['status'] != 'RESEARCH_ONLY_ASSUMPTIONS_NOT_VALIDATED_PRODUCTION_FEATURES':
        raise RuntimeError('Unexpected feature policy status')
    features = research['feature_sets']['core_early_claim_research']
    decisions = pd.read_csv(TIMING, keep_default_na=False)
    permitted = set(decisions.loc[decisions.proposed_status.eq('PROVISIONAL'), 'feature'])
    if (len(features) != 15 or len(features) != len(set(features)) or
            not set(features).issubset(permitted) or
            set(features) & {'PolicyNumber', 'Year', 'FraudFound'}):
        raise RuntimeError('Leakage gate failed: unexpected feature set')

    df = pd.read_csv(RAW)
    train = df.loc[df['Year'].eq(1994), features + ['FraudFound']].copy()
    if len(train) != 6142 or not train['FraudFound'].isin(['Yes', 'No']).all():
        raise RuntimeError('1994 training rows/labels unexpected')
    X = train[features].reset_index(drop=True)
    y = train['FraudFound'].eq('Yes').astype(int).to_numpy()
    if y.sum() != 409:
        raise RuntimeError('Unexpected positive-label count')

    print('\nFRAUDLENS | PHASE 7 — ADVANCED MODELS, 1994 TRAIN-ONLY CV')
    print('=' * 72)
    print('Dataset SHA-256:', checksum[:16] + '…')
    print('Training 1994:', len(y), 'claims | detected fraud labels:', int(y.sum()))
    print('1995 validation outcomes: UNUSED | 1996 test outcomes: UNUSED')
    print('Feature set: 15 PROVISIONAL columns | NO production approval')
    print('Outer 5-fold CV; stacking has INNER 3-fold CV with per-model pipelines.')
    print('All parameters and 5% review capacity PRE-SPECIFIED; no search over 1995.')

    cv = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    fold_indices = list(cv.split(X, y))
    models = make_models(X)
    fold_rows = []
    oof_rows = []
    summary_rows = []
    scored = {}
    for model_name, model in models.items():
        p = np.full(len(X), np.nan)
        for fold, (fit_idx, holdout_idx) in enumerate(fold_indices, start=1):
            if np.intersect1d(fit_idx, holdout_idx).size:
                raise RuntimeError('CV fold overlap')
            pipe = clone(model)
            pipe.fit(X.iloc[fit_idx], y[fit_idx])
            pred_fit = pipe.predict_proba(X.iloc[fit_idx])[:, 1]
            pred_holdout = pipe.predict_proba(X.iloc[holdout_idx])[:, 1]
            if not np.isfinite(pred_holdout).all():
                raise RuntimeError(f'Non-finite predictions in {model_name}, fold {fold}')
            p[holdout_idx] = pred_holdout
            fit_metrics = calculate(y[fit_idx], pred_fit)
            cv_metrics = calculate(y[holdout_idx], pred_holdout)
            fold_rows.append({
                'model': model_name, 'fold': fold, 'fit_n': len(fit_idx),
                'holdout_n': len(holdout_idx),
                **{f'fit_{k}': v for k, v in fit_metrics.items()},
                **{f'cv_{k}': v for k, v in cv_metrics.items()},
                'ap_generalization_gap': (fit_metrics['average_precision'] - cv_metrics['average_precision']),
                'roc_auc_generalization_gap': (fit_metrics['roc_auc'] - cv_metrics['roc_auc']),
            })
            oof_rows.extend({
                'train_row_index': int(idx), 'fold': fold, 'model': model_name,
                'true_label': int(y[idx]), 'oof_fraud_probability': float(p[idx])
            } for idx in holdout_idx)
            print(f' {model_name:>21} | fold {fold}/5 AP={cv_metrics["average_precision"]:.3f}'
                  f' ROC-AUC={cv_metrics["roc_auc"]:.3f}', flush=True)
        if np.isnan(p).any():
            raise RuntimeError(f'Missing OOF probabilities: {model_name}')
        scored[model_name] = p
        out = {**calculate(y, p), **top_5(y, p)}
        summary_rows.append({'model': model_name, **out})

    REPORTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(fold_rows).to_csv(REPORTS / '07_advanced_cv_folds.csv', index=False)
    pd.DataFrame(oof_rows).to_csv(REPORTS / '07_advanced_oof_predictions.csv', index=False)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(REPORTS / '07_advanced_cv_summary.csv', index=False)
    prev = pd.read_csv(REPORTS / '06_baseline_cv_summary.csv')
    baseline = prev[['model', 'average_precision', 'roc_auc', 'brier_score',
                     'review_n', 'frauds_top5pct', 'precision_top5pct',
                     'recall_top5pct', 'lift_top5pct']]
    comparison = pd.concat([baseline, summary[baseline.columns]], ignore_index=True)
    comparison.to_csv(REPORTS / '07_all_models_train_cv_comparison.csv', index=False)

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.axhline(y.mean(), linewidth=1.3, linestyle='--', color='gray',
               label=f'1994 prevalence ({y.mean():.1%})')
    for name, scores in scored.items():
        prec, rec, _ = precision_recall_curve(y, scores)
        ax.step(rec, prec, where='post', label=f'{name} (AP={average_precision_score(y, scores):.3f})')
    ax.set(xlabel='Recall', ylabel='Precision',
           title='FraudLens | 1994 out-of-fold advanced model comparison')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=.15)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / '07_advanced_precision_recall.png', dpi=170)
    plt.close(fig)

    fold_means = pd.DataFrame(fold_rows).groupby('model', as_index=False)[
        ['fit_average_precision', 'cv_average_precision', 'ap_generalization_gap',
         'fit_roc_auc', 'cv_roc_auc', 'roc_auc_generalization_gap']
    ].mean()
    fold_means.to_csv(REPORTS / '07_overfit_diagnostics.csv', index=False)
    record = {
        'phase': 7,
        'data_sha256': checksum,
        'train_year': 1994, 'validation_year': 1995, 'locked_test_year': 1996,
        'features': features, 'outer_cv_folds': FOLDS, 'inner_stacking_folds': 3,
        'seed': SEED, 'fixed_review_fraction': CAPACITY,
        'training_only': True,
        'model_settings': {
            'svm': 'LinearSVC C=0.3 class_weight=balanced, sigmoid-calibrated with inner 3-fold CV',
            'xgboost': '140 trees depth=3 lr=.05 colsample=.9 subsample=.9 lambda=3 min_child_weight=4',
            'stacking': 'Logistic + SVM + XGB, meta Logistic Regression, 3-fold inner CV',
        },
        'caveats': [
            'This is research, not a validated operational system.',
            'No feature time-of-availability has been confirmed by an official data dictionary.',
            '5-fold shuffled CV within 1994 is NOT a substitute for out-of-time 1995 evaluation.',
            'Comparing many models on the same folds may favor noise; 1995 must be used sparingly.',
            'Top 5% metric compares OOF scores produced by five different fitted models; no threshold is optimized.',
            'Accuracy and a 0.5 threshold alone are not suitable for this imbalanced task.',
            'Stacked base estimators each include preprocessing within their inner CV folds.',
            'Year 1996 remains locked for ONE final test after all model choices are frozen.',
        ],
    }
    (DOCS / '07_advanced_experiment.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    print('\nALL MODELS — 1994 OOF COMPARISON')
    print(comparison[['model', 'average_precision', 'roc_auc', 'brier_score',
                      'frauds_top5pct', 'lift_top5pct']].to_string(index=False,
                          float_format=lambda z: f'{z:.3f}'))
    print('\nOVERFITTING DIAGNOSTICS — MEAN OF 5 FOLDS')
    print(fold_means[['model', 'ap_generalization_gap', 'roc_auc_generalization_gap']]
          .to_string(index=False, float_format=lambda z: f'{z:.3f}'))
    print('\nFiles saved:')
    for s in ['reports/07_advanced_cv_folds.csv', 'reports/07_advanced_oof_predictions.csv',
              'reports/07_advanced_cv_summary.csv', 'reports/07_all_models_train_cv_comparison.csv',
              'reports/07_overfit_diagnostics.csv', 'reports/figures/07_advanced_precision_recall.png',
              'docs/07_advanced_experiment.json']:
        print('-', ROOT / s)
    print('\nNEXT: Inspect diagnostics, then run ONE clearly defined forward validation on 1995.')
    print('1996 test untouched. No threshold optimization or feature timing approval.')


if __name__ == '__main__':
    main()
