"""FraudLens | Phase 15: frozen-model SHAP explanations on 1994 TRAINING ONLY.

From the FraudLens_Starter project root:
    uv add shap
    uv run python scripts/15_explainability_lab.py --check
    uv run python scripts/15_explainability_lab.py --run

This is a RESEARCH-ONLY, small-sample explanation of the ALREADY FROZEN
1994-trained SVM model. It never reads 1995 or 1996 outcomes, retrains any
model, or changes the model / selection / final-test files. It is NOT a
post-hoc repair of the failed 1996 test or certification for deployment.

SHAP values are approximate, relative to a small background sample, and
expressed in model-predicted probability units (not causal effects).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw/carclaims.csv'
DOCS = ROOT / 'docs'
REPORTS = ROOT / 'reports'
FIGURES = REPORTS / 'figures'
MODEL_FILE = ROOT / 'models/08_selected_1994_trained_model.joblib'
FREEZE = DOCS / '08_model_selection_freeze.json'
SIGNOFF = DOCS / '09_pretest_integrity.json'
COMPLETE = DOCS / '10_final_test_complete.json'
FEATURE_SETS = DOCS / '05_research_feature_sets.json'
TIMING = DOCS / '03_feature_timing_decisions.csv'
SEED = 42
BACKGROUND_N = 25
EXPLAIN_N = 16
NSAMPLES = 96


def sha256(path: Path) -> str:
    d = hashlib.sha256()
    with path.open('rb') as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b''):
            d.update(chunk)
    return d.hexdigest()


def check_and_get_features() -> list[str]:
    files = [RAW, MODEL_FILE, FREEZE, SIGNOFF, COMPLETE, FEATURE_SETS, TIMING]
    missing = [str(p.relative_to(ROOT)) for p in files if not p.is_file()]
    if missing:
        raise RuntimeError('Missing required FraudLens files: ' + ', '.join(missing))
    freeze = json.loads(FREEZE.read_text(encoding='utf8'))
    signoff = json.loads(SIGNOFF.read_text(encoding='utf8'))
    completion = json.loads(COMPLETE.read_text(encoding='utf8'))
    config = json.loads(FEATURE_SETS.read_text(encoding='utf8'))
    if completion.get('state') != 'FINAL_TEST_COMPLETE__NO_TUNING_OR_RERUN':
        raise RuntimeError('Original frozen test status is not confirmed')
    if freeze.get('model_name') != 'svm_linear_calibrated' or signoff.get('selected_model') != 'svm_linear_calibrated':
        raise RuntimeError('Frozen selected model mismatch')
    if signoff.get('frozen_model_file_sha256') != sha256(MODEL_FILE):
        raise RuntimeError('Frozen model checksum has changed; do not continue')
    features = freeze.get('features')
    if features != config['feature_sets']['core_early_claim_research'] or len(features) != 15:
        raise RuntimeError('15 original predictors do not match frozen feature list')
    if set(features) & {'PolicyNumber', 'Year', 'FraudFound'}:
        raise RuntimeError('Forbidden feature in model')
    with TIMING.open(newline='', encoding='utf8') as fh:
        provisional = {r['feature'] for r in csv.DictReader(fh) if r['proposed_status'] == 'PROVISIONAL'}
    if not set(features).issubset(provisional):
        raise RuntimeError('A selected feature is outside the provisional gate')
    if config.get('raw_csv_sha256') != sha256(RAW):
        raise RuntimeError('Raw dataset fingerprint mismatch')
    return features


def load_train_only(features: list[str]) -> pd.DataFrame:
    # Unlike pandas.read_csv() on the entire file, this loops over source rows and
    # builds a DataFrame only for the 1994 subset. It deliberately does not parse
    # the target value or predictors in non-1994 records.
    rows = []
    with RAW.open(newline='', encoding='utf-8') as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if row['Year'] == '1994':
                rows.append({c: row[c] for c in features})
    if len(rows) != 6142:
        raise RuntimeError('Unexpected 1994 training row count')
    train = pd.DataFrame(rows, columns=features)
    # Restore the numeric dtypes expected by the 1994-fitted preprocessing
    # pipeline using its original feature names.
    numeric = {'Age', 'Deductible', 'WeekOfMonth', 'WeekOfMonthClaimed',
               'PolicyNumber', 'RepNumber', 'DriverRating', 'Year'}
    for c in features:
        if c in numeric:
            train[c] = pd.to_numeric(train[c], errors='raise')
    return train


def run_explain(features: list[str]) -> None:
    import shap
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    X = load_train_only(features)
    # joblib files MUST originate from a trusted local project. Never load an
    # arbitrary third-party .joblib artifact.
    model = joblib.load(MODEL_FILE)
    if not hasattr(model, 'predict_proba') or not hasattr(model, 'named_steps'):
        raise RuntimeError('Frozen model is not the expected sklearn pipeline')
    frozen_cols = list(model.named_steps['preprocess'].feature_names_in_)
    if frozen_cols != features:
        raise RuntimeError('Model preprocessors expect different feature order')

    rng = np.random.default_rng(SEED)
    # Sample disjoint 1994 cases for the baseline and displayed explanations.
    selected = rng.choice(len(X), size=BACKGROUND_N + EXPLAIN_N, replace=False)
    background = X.iloc[selected[:BACKGROUND_N]].copy().reset_index(drop=True)
    explained = X.iloc[selected[BACKGROUND_N:]].copy().reset_index(drop=True)

    # Encode categorical source fields to integer indices ONLY for SHAP masking.
    # The wrapper decodes them back to their original labels before calling the
    # unchanged frozen model. Thus all predictions retain real source categories.
    categories: dict[str, list[str]] = {}
    for col in features:
        if not pd.api.types.is_numeric_dtype(X[col]):
            categories[col] = sorted(X[col].astype(str).unique().tolist())

    def encode(frame: pd.DataFrame) -> np.ndarray:
        cols = []
        for col in features:
            if col in categories:
                lookup = {val: i for i, val in enumerate(categories[col])}
                v = frame[col].astype(str).map(lookup)
                if v.isna().any():
                    raise RuntimeError(f'Unknown category in training sample: {col}')
                cols.append(v.to_numpy(dtype=float))
            else:
                cols.append(frame[col].to_numpy(dtype=float))
        return np.column_stack(cols)

    def decode(vals: np.ndarray) -> pd.DataFrame:
        a = np.atleast_2d(np.asarray(vals, dtype=float))
        if a.shape[1] != len(features):
            raise RuntimeError('Wrong SHAP input dimension')
        data = {}
        for j, col in enumerate(features):
            if col in categories:
                idx = np.rint(a[:, j]).astype(int)
                if np.any((idx < 0) | (idx >= len(categories[col]))):
                    raise RuntimeError(f'Unexpected SHAP category index: {col}')
                data[col] = [categories[col][k] for k in idx]
            else:
                data[col] = a[:, j]
        return pd.DataFrame(data, columns=features)

    def frozen_prob(encoded: np.ndarray) -> np.ndarray:
        # Shape (n,) makes shap.KernelExplainer explain positive-class prob.
        return np.asarray(model.predict_proba(decode(encoded))[:, 1], dtype=float)

    bg_arr = encode(background)
    exp_arr = encode(explained)
    before = np.asarray(model.predict_proba(explained)[:, 1])
    after = frozen_prob(exp_arr)
    if not np.allclose(before, after, atol=1e-10):
        raise RuntimeError('Categorical wrapper changed original model predictions')

    print('\nFRAUDLENS | PHASE 15 — TRAIN-ONLY EXPLAINABILITY')
    print('=' * 66)
    print('Model: FROZEN svm_linear_calibrated (1994 fit), not retrained')
    print(f'SHAP: {EXPLAIN_N} explained 1994 cases, {BACKGROUND_N} reference 1994 cases')
    print('No 1995/1996 labels, scores, or row-level test results used.')
    print('Calculating model-agnostic SHAP values (approximate)...', flush=True)

    explainer = shap.KernelExplainer(frozen_prob, bg_arr, link='identity')
    values = explainer.shap_values(exp_arr, nsamples=NSAMPLES, silent=True, l1_reg=0.0)
    if isinstance(values, list):
        if len(values) != 1:
            raise RuntimeError('Unexpected multi-output SHAP structure')
        values = values[0]
    sv = np.asarray(values, dtype=float)
    if sv.shape != (EXPLAIN_N, len(features)) or not np.isfinite(sv).all():
        raise RuntimeError(f'Unexpected SHAP array: {sv.shape}')
    # Kernel SHAP should reconstruct predictions up to numerical tolerances.
    baseline = float(np.asarray(explainer.expected_value).reshape(-1)[0])
    max_error = float(np.max(np.abs(baseline + sv.sum(axis=1) - before)))
    if max_error > 0.02:
        raise RuntimeError(f'Failed SHAP reconstruction check: {max_error:.4f}')

    importance = pd.DataFrame({
        'feature': features,
        'mean_abs_shap_probability': np.abs(sv).mean(axis=0),
        'mean_signed_shap_probability': sv.mean(axis=0),
    }).sort_values('mean_abs_shap_probability', ascending=False)
    # Do not write claimant-level records; use only aggregate feature attributions.
    REPORTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    importance.to_csv(REPORTS / '15_train_only_shap_importance.csv', index=False)

    plot = importance.head(12).sort_values('mean_abs_shap_probability')
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(plot['feature'], plot['mean_abs_shap_probability'])
    ax.set_xlabel('Mean |SHAP value| (predicted probability units)')
    ax.set_title('FraudLens | Frozen SVM • 1994 training-only SHAP')
    ax.grid(axis='x', alpha=.2)
    fig.tight_layout()
    fig.savefig(FIGURES / '15_train_only_shap_importance.png', dpi=180)
    plt.close(fig)

    documentation = (
        '# Phase 15 — Frozen Model Explainability (Research Only)\n\n'
        '**Model:** originally selected SVM, trained on 1994 and frozen before the 1996 test. '
        'No retraining, rescore of 1996, new model selection, or threshold changes.\n\n'
        '## Method\n\n'
        f'- Model-agnostic Kernel SHAP, {EXPLAIN_N} explained training observations, '
        f'{BACKGROUND_N} training-background observations, {NSAMPLES} coalition samples each.\n'
        '- Original categorical features are encoded for masker interoperability, '
        'then decoded to source labels before the frozen model predicts.\n'
        '- Output: absolute magnitude of local contribution to the *predicted* fraud probability, '
        'averaged across the tiny demonstration sample.\n'
        f'- Maximum additive reconstruction discrepancy: {max_error:.6f}.\n\n'
        '## Essential caveats\n\n'
        '- Findings are **descriptive explanations of the model**, not causes of fraud, '
        'validation metrics or proof that a feature is safe for deployment.\n'
        '- With few background and explained samples, the ranking is unstable and exploratory.\n'
        '- Correlated and redundant features can share their attribution unpredictably.\n'
        '- SHAP on **1994 training cases** cannot explain why the model failed on the locked 1996 test.\n'
        '- The 1996 test reported zero frauds found in the top 5%; this unchanged result remains the '
        'official result. No post-test tuning or model improvement is claimed.\n'
        '- Source variables still lack certified point-in-time availability; model NOT DEPLOYABLE.\n'
        '- Model probabilities require separate calibration review before any operational use.\n'
    )
    (DOCS / '15_explainability_methodology.md').write_text(documentation, encoding='utf8')
    record = {
        'phase': 15, 'status': 'EXPLORATORY_SHAP_ON_FROZEN_MODEL_TRAIN_1994_ONLY',
        'model_sha256': sha256(MODEL_FILE), 'train_year': 1994,
        'background_n': BACKGROUND_N, 'explained_n': EXPLAIN_N,
        'nsamples': NSAMPLES, 'approximation_error_max': max_error,
        'feature_count': len(features), 'prediction_target': 'class Yes probability',
        'model_retrained': False, 'test_1996_used': False, 'deployment_approved': False,
        'shap_version': shap.__version__,
    }
    (DOCS / '15_explainability_metadata.json').write_text(json.dumps(record, indent=2), encoding='utf8')
    print('\nMost influential model inputs in illustrative training sample:')
    print(importance.head(8).to_string(index=False, float_format=lambda v: f'{v:.5f}'))
    print(f'Max SHAP additive reconstruction error: {max_error:.5g}')
    print('Saved: reports/15_train_only_shap_importance.csv')
    print('       reports/figures/15_train_only_shap_importance.png')
    print('       docs/15_explainability_methodology.md')
    print('       docs/15_explainability_metadata.json')
    print('Frozen 1996 test result UNCHANGED. Model remains NOT DEPLOYABLE.')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--check', action='store_true', help='Verify frozen inputs and safeguards; no model loaded')
    action.add_argument('--run', action='store_true', help='Explain frozen model on 1994 data only')
    args = parser.parse_args()
    features = check_and_get_features()
    if args.check:
        print('\nFRAUDLENS | PHASE 15 — CHECK PASSED')
        print('Frozen SVM model, original feature set and completed test state verified.')
        print('No model loaded/scored/trained. No dataset rows or labels parsed.')
        print('1996 test will NOT be recomputed; explanation uses 1994 only.')
        return
    run_explain(features)


if __name__ == '__main__':
    main()
