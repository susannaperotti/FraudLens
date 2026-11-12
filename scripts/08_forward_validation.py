"""FraudLens | Phase 8: ONE out-of-year model comparison on 1995.

From FraudLens_Starter root:
    uv run python scripts/08_forward_validation.py

The script FITS all estimators and preprocessors on 1994 only; evaluates 1995
once; DOES NOT fit on 1995 or inspect/use any 1996 target. The fixed
operational selection rule was defined before the forward run:
    maximize verified frauds within the highest-scored 5% of 1995 claims,
    then break ties by Average Precision, then by lower Brier score.

This is a research analysis only: no time-of-availability approval exists for
any included feature. Do not rerun/revise candidates after viewing 1995 without
explicitly declaring a new experiment and its selection bias.
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import StackingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw' / 'carclaims.csv'
SPLIT_METADATA = ROOT / 'docs' / '04_split_metadata.json'
FEATURE_SETS = ROOT / 'docs' / '05_research_feature_sets.json'
TIMING = ROOT / 'docs' / '03_feature_timing_decisions.csv'
TRAIN_CV = ROOT / 'reports' / '07_all_models_train_cv_comparison.csv'
OUT = ROOT / 'reports'
DOCS = ROOT / 'docs'
MODELS = ROOT / 'models'
FREEZE = DOCS / '08_model_selection_freeze.json'
SEED = 42
REVIEW_FRACTION = 0.05  # Pre-specified, never tuned on validation labels.


def preprocess(X: pd.DataFrame) -> ColumnTransformer:
    numeric = X.select_dtypes(include='number').columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    return ColumnTransformer([
        ('num', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
        ]), numeric),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(handle_unknown='ignore')),
        ]), categorical),
    ], remainder='drop', sparse_threshold=0.3)


def candidates(X_train: pd.DataFrame) -> dict[str, object]:
    """Exact parameters used in Phase 6/7, no 1995-informed tuning."""
    def pipe(estimator: object) -> Pipeline:
        return Pipeline([
            ('preprocess', preprocess(X_train)),
            ('classifier', estimator),
        ])

    lr = LogisticRegression(
        max_iter=2000, C=1.0, solver='lbfgs', random_state=SEED
    )
    svm = CalibratedClassifierCV(
        estimator=LinearSVC(C=0.3, class_weight='balanced', dual=False,
                            max_iter=3000, random_state=SEED),
        method='sigmoid', cv=3, n_jobs=1,
    )
    xgb = XGBClassifier(
        objective='binary:logistic', n_estimators=140, max_depth=3,
        learning_rate=0.05, subsample=0.9, colsample_bytree=0.9,
        reg_lambda=3.0, min_child_weight=4, tree_method='hist',
        eval_metric='logloss', random_state=SEED, n_jobs=2,
    )
    stack = StackingClassifier(
        estimators=[
            ('lr', pipe(clone(lr))),
            ('svm', pipe(clone(svm))),
            ('xgb', pipe(clone(xgb))),
        ],
        final_estimator=LogisticRegression(max_iter=2000, C=1.0,
                                           random_state=SEED),
        stack_method='predict_proba', passthrough=False,
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED + 1),
        n_jobs=1,
    )
    return {
        'dummy_prior': pipe(DummyClassifier(strategy='prior')),
        'logreg_standard': pipe(clone(lr)),
        'logreg_balanced': pipe(LogisticRegression(
            max_iter=2000, C=1.0, class_weight='balanced',
            solver='lbfgs', random_state=SEED,
        )),
        'svm_linear_calibrated': pipe(clone(svm)),
        'xgboost_regularized': pipe(clone(xgb)),
        'stacking_lr_svm_xgb': stack,
    }


def metrics(y: np.ndarray, scores: np.ndarray, model_name: str) -> dict[str, float | int]:
    if len(scores) != len(y) or not np.isfinite(scores).all():
        raise RuntimeError(f'Invalid predictions: {model_name}')
    if np.any((scores < 0) | (scores > 1)):
        raise RuntimeError(f'Out-of-range probability: {model_name}')
    k = math.ceil(len(y) * REVIEW_FRACTION)
    result = {
        'average_precision': float(average_precision_score(y, scores)),
        'roc_auc': float(roc_auc_score(y, scores)),
        'brier_score': float(brier_score_loss(y, scores)),
        'review_n': k,
    }
    # Constant-prior predictions cannot provide a meaningful ranking.
    if model_name == 'dummy_prior' or float(np.ptp(scores)) < 1e-12:
        result.update(frauds_top5pct=np.nan, precision_top5pct=np.nan,
                      recall_top5pct=np.nan, lift_top5pct=np.nan)
    else:
        # Selection by predictions alone; labels only used AFTER ranking.
        selected = np.argsort(-scores, kind='stable')[:k]
        frauds = int(y[selected].sum())
        precision = frauds / k
        result.update(
            frauds_top5pct=frauds, precision_top5pct=precision,
            recall_top5pct=frauds / int(y.sum()),
            lift_top5pct=precision / float(y.mean()),
        )
    return result


def main() -> None:
    for f in (RAW, SPLIT_METADATA, FEATURE_SETS, TIMING, TRAIN_CV):
        if not f.is_file():
            raise FileNotFoundError(f'Missing prerequisite: {f}')
    if FREEZE.exists():
        raise RuntimeError(
            'Phase 8 has already been frozen. Do not repeatedly inspect 1995. '
            'Open docs/08_model_selection_freeze.json instead.'
        )
    sha = hashlib.sha256(RAW.read_bytes()).hexdigest()
    split = json.loads(SPLIT_METADATA.read_text(encoding='utf-8'))
    config = json.loads(FEATURE_SETS.read_text(encoding='utf-8'))
    if sha != split['raw_csv_sha256'] or sha != config['raw_csv_sha256']:
        raise RuntimeError('Data SHA-256 mismatch: STOP')
    if tuple(split.get(c) for c in ['train_year', 'validation_year', 'locked_test_year']) != (1994, 1995, 1996):
        raise RuntimeError('Wrong frozen train/validation/test protocol')
    if config['status'] != 'RESEARCH_ONLY_ASSUMPTIONS_NOT_VALIDATED_PRODUCTION_FEATURES':
        raise RuntimeError('Unknown feature approval status')

    features = config['feature_sets']['core_early_claim_research']
    decisions = pd.read_csv(TIMING, keep_default_na=False)
    provisional = set(decisions.loc[decisions.proposed_status.eq('PROVISIONAL'), 'feature'])
    if len(features) != 15 or len(features) != len(set(features)) or not set(features).issubset(provisional):
        raise RuntimeError('Unexpected/forbidden feature set')
    if {'PolicyNumber', 'Year', 'FraudFound'} & set(features):
        raise RuntimeError('ID, year or target in predictors: leakage risk')

    earlier = pd.read_csv(TRAIN_CV)
    expected = {'dummy_prior', 'logreg_standard', 'logreg_balanced',
                'svm_linear_calibrated', 'xgboost_regularized', 'stacking_lr_svm_xgb'}
    if set(earlier['model']) != expected or earlier['model'].duplicated().any():
        raise RuntimeError('Candidate models do not match Phase 7 frozen comparison')

    # Select only 1994/1995 rows before constructing target vectors.
    # No 1996 outcome is used, scored, summarized, or stored.
    df = pd.read_csv(RAW)
    train = df.loc[df['Year'].eq(1994), features + ['FraudFound']].copy()
    val_features = df.loc[df['Year'].eq(1995), features].copy()
    if len(train) != 6142 or len(val_features) != 5195:
        raise RuntimeError('Unexpected year split row counts')
    X_train = train[features].reset_index(drop=True)
    y_train = train['FraudFound'].eq('Yes').astype(int).to_numpy()
    X_val = val_features.reset_index(drop=True)
    if y_train.sum() != 409:
        raise RuntimeError('Unexpected 1994 labels')

    print('\nFRAUDLENS | PHASE 8 — ONE FORWARD VALIDATION ON 1995')
    print('=' * 68)
    print(f'Dataset: {sha[:16]}… | 1994 training={len(X_train):,} | 1995 validation={len(X_val):,}')
    print('ALL estimators and preprocessors FIT on 1994 only.')
    print('1995 labels used ONLY after fit/predict, for one-time validation metrics.')
    print('1996 test outcomes UNUSED; NO 1994+1995 retraining.')
    print('Selection rule fixed: most frauds @ top 5%, tie AP, then Brier.\n', flush=True)

    fitted: dict[str, object] = {}
    predicted: dict[str, np.ndarray] = {}
    for name, model in candidates(X_train).items():
        model.fit(X_train, y_train)
        p = np.asarray(model.predict_proba(X_val)[:, 1], dtype=float)
        fitted[name] = model
        predicted[name] = p
        print(f'  Fitted {name}, generated {len(p):,} 1995 scores', flush=True)

    # Observe 1995 TARGET LABELS ONLY after every model has produced its score.
    validation_labels = df.loc[df['Year'].eq(1995), 'FraudFound'].reset_index(drop=True)
    if not validation_labels.isin(['Yes', 'No']).all():
        raise RuntimeError('Invalid 1995 target encoding')
    y_val = validation_labels.eq('Yes').astype(int).to_numpy()
    rows, predictions = [], []
    for name, scores in predicted.items():
        scored = metrics(y_val, scores, name)
        rows.append({'model': name, 'training_year': 1994, 'validation_year': 1995,
                     'n_validation': len(y_val), 'frauds_validation': int(y_val.sum()),
                     'fraud_prevalence_validation': float(y_val.mean()), **scored})
        predictions.extend({'validation_row_index': i, 'model': name,
                            'true_label': int(y_val[i]),
                            'estimated_fraud_probability': float(scores[i])}
                           for i in range(len(y_val)))

    frame = pd.DataFrame(rows).merge(
        earlier[['model', 'average_precision', 'roc_auc', 'brier_score',
                 'frauds_top5pct']].rename(columns={
                     'average_precision': 'ap_1994_out_of_fold',
                     'roc_auc': 'roc_auc_1994_out_of_fold',
                     'brier_score': 'brier_1994_out_of_fold',
                     'frauds_top5pct': 'frauds_top5pct_1994_out_of_fold',
                 }), on='model', validate='one_to_one'
    )
    frame['ap_1995_minus_1994_oof'] = frame['average_precision'] - frame['ap_1994_out_of_fold']
    frame['selected'] = False

    # The specified rule is evaluated ONCE, using 1995 only for SELECTION,
    # never for estimator fitting or preprocessing. Exclude dummy prior.
    candidate_rows = frame.loc[frame['model'].ne('dummy_prior')].copy()
    candidate_rows = candidate_rows.sort_values(
        ['frauds_top5pct', 'average_precision', 'brier_score', 'model'],
        ascending=[False, False, True, True], kind='stable',
    )
    selected = str(candidate_rows.iloc[0]['model'])
    frame.loc[frame.model.eq(selected), 'selected'] = True

    OUT.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / '08_forward_validation_summary.csv', index=False)
    pd.DataFrame(predictions).to_csv(OUT / '08_validation_predictions.csv', index=False)
    joblib.dump(fitted[selected], MODELS / '08_selected_1994_trained_model.joblib')
    freeze = {
        'phase': 8,
        'state': 'MODEL_SELECTED_ON_1995_ONCE__1996_TEST_LOCKED',
        'model_name': selected,
        'data_sha256': sha,
        'year_split': {'train': 1994, 'validation': 1995, 'locked_test': 1996},
        'training_rows': len(X_train), 'validation_rows': len(X_val),
        'feature_set': 'core_early_claim_research',
        'features': features,
        'selection_rule': 'Highest fraud count among top ceil(5%) 1995 validation scores; ties: highest AP, then lowest Brier',
        'review_capacity_fraction': REVIEW_FRACTION,
        'model_fitted_on': '1994 ONLY, no 1995 fit or refit',
        'validation_labels_role': '1995 model comparison and selection only',
        'test_labels_role': '1996 UNTOUCHED; ONE independent final test later',
        'serialized_model': 'models/08_selected_1994_trained_model.joblib',
        'feature_timing_status': 'PROVISIONAL__NOT_PRODUCTION_APPROVED',
        'cautions': [
            'Detected/recorded fraud may be biased by investigation policies.',
            'Year is only a temporal proxy; full event timestamps not available.',
            'Comparing 6 candidates on 1995 introduces model selection optimism; use locked 1996 once.',
            '1995 validation labels MUST NOT be used to fit or recalibrate this frozen model.',
            'Preprocessing belongs to the pipeline, fitted on 1994 only.',
            'Do not optimize the 5% capacity after viewing validation outcomes.',
            'Deployment requires proof of availability of the 15 provisional features.',
        ],
    }
    FREEZE.write_text(json.dumps(freeze, indent=2), encoding='utf-8')

    print('\nFORWARD VALIDATION — 1995 (one-time comparison)')
    print(frame[['model', 'average_precision', 'roc_auc', 'brier_score',
                 'review_n', 'frauds_top5pct', 'precision_top5pct', 'selected']]
          .to_string(index=False, float_format=lambda n: f'{n:.3f}'))
    print(f'\nSELECTED ON 1995 (not 1996): {selected}')
    print('Selected model still trained on 1994 only. No 1996 data used.')
    print('Research-only; feature time availability not certified.')
    print('\nFiles saved:')
    for f in [OUT / '08_forward_validation_summary.csv',
              OUT / '08_validation_predictions.csv',
              MODELS / '08_selected_1994_trained_model.joblib', FREEZE]:
        print('-', f)
    print('\nNEXT: inspect selected model, document tradeoffs, then plan ONE locked 1996 test.')


if __name__ == '__main__':
    main()
