"""FraudLens Phase 11 — immutable model failure postmortem.

Usage from the FraudLens project root:
    uv run python scripts/11_failure_postmortem.py

READS only previously saved summary CSVs and frozen completion JSON.
Never opens raw dataset, test predictions, or serialized model.
Never fits, predicts, adjusts thresholds, or chooses a new model.

Creates:
    docs/11_model_failure_postmortem.md
    reports/11_generalization_summary.csv
"""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'docs'
REPORTS = ROOT / 'reports'
CV_FILE = REPORTS / '07_all_models_train_cv_comparison.csv'
VALIDATION_FILE = REPORTS / '08_forward_validation_summary.csv'
TEST_FILE = REPORTS / '10_locked_final_test_metrics.csv'
COMPLETE_FILE = DOCS / '10_final_test_complete.json'
FREEZE_FILE = DOCS / '08_model_selection_freeze.json'
OUTPUT_REPORT = DOCS / '11_model_failure_postmortem.md'
OUTPUT_CSV = REPORTS / '11_generalization_summary.csv'


def load_csv(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f'Required frozen result missing: {path}')
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f'Required frozen metadata missing: {path}')
    return json.loads(path.read_text(encoding='utf-8'))


def pick(rows: list[dict], model: str) -> dict:
    items = [r for r in rows if r.get('model') == model]
    if len(items) != 1:
        raise ValueError(f'Expected exactly one row for {model}; found {len(items)}')
    return items[0]


def fmt_pct(value: float) -> str:
    return f'{value * 100:.2f}%'


def main() -> None:
    freeze = load_json(FREEZE_FILE)
    complete = load_json(COMPLETE_FILE)
    cv_rows = load_csv(CV_FILE)
    val_rows = load_csv(VALIDATION_FILE)
    test_rows = load_csv(TEST_FILE)

    model = freeze.get('model_name')
    if model != 'svm_linear_calibrated':
        raise ValueError(f'Unexpected frozen model: {model}')
    if complete.get('state') != 'FINAL_TEST_COMPLETE__NO_TUNING_OR_RERUN':
        raise ValueError('Frozen final test not complete; cannot create postmortem')
    cv, val, test = (pick(rows, model) for rows in (cv_rows, val_rows, test_rows))
    required = ['average_precision', 'roc_auc', 'brier_score']
    for label, rec in [('CV', cv), ('1995', val), ('1996', test)]:
        for metric in required:
            if metric not in rec or rec[metric] == '':
                raise ValueError(f'Missing {metric} for {label}')
    if int(test['test_year']) != 1996 or int(test['trained_on']) != 1994 or int(test['selected_on']) != 1995:
        raise ValueError('Train/validation/test chronology changed')
    if int(test['review_n']) != 205 or int(test['frauds_top5pct']) != 0:
        raise ValueError('Unexpected frozen final test; inspect original outputs')
    if int(val['review_n']) != 260 or int(float(val['frauds_top5pct'])) != 29:
        raise ValueError('Unexpected frozen 1995 selection; inspect original outputs')
    if int(cv['review_n']) != 308:
        raise ValueError('Unexpected 1994 CV summary; inspect original outputs')
    if not bool(val['selected'].lower() == 'true'):
        raise ValueError('The frozen winner is not marked selected on 1995')

    observations = [
        ('1994 outer CV (OOF)', cv, 308),
        ('1995 validation', val, 260),
        ('1996 locked test', test, 205),
    ]
    formatted = []
    for label, rec, n in observations:
        formatted.append({
            'partition': label,
            'n_reviewed': n,
            'frauds_found': int(float(rec['frauds_top5pct'])),
            'average_precision': float(rec['average_precision']),
            'roc_auc': float(rec['roc_auc']),
            'brier_score': float(rec['brier_score']),
        })

    REPORTS.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open('w', newline='', encoding='utf-8') as out:
        fieldnames = list(formatted[0].keys())
        writer = csv.DictWriter(out, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(formatted)

    ap_change = float(test['average_precision']) - float(val['average_precision'])
    auc_change = float(test['roc_auc']) - float(val['roc_auc'])
    precision_val = float(val['precision_top5pct'])
    prevalence_val = float(val['fraud_prevalence_validation'])
    precision_test = float(test['precision_top5pct'])
    prevalence_test = float(test['prevalence_test'])
    lines = [
        '# FraudLens — Phase 11: Generalization Failure Postmortem',
        '',
        '> **Decision: NOT DEPLOYABLE.** This postmortem does not change the locked result.',
        '',
        '## Frozen research design',
        '- Training: 1994 only; feature set: 15 provisional features.',
        '- Selection: once on 1995, `svm_linear_calibrated` selected.',
        '- Test: one evaluation on 1996; fixed top-ceil(5%) review policy.',
        '- All fit parameters, model selection, features and review capacity frozen before test.',
        '',
        '## Generalization comparison',
        '',
        '| Partition | Investigations | Found fraud labels | Average Precision | ROC-AUC | Brier |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for row in formatted:
        lines.append(
            f"| {row['partition']} | {row['n_reviewed']} | {row['frauds_found']} | "
            f"{row['average_precision']:.4f} | {row['roc_auc']:.4f} | "
            f"{row['brier_score']:.4f} |"
        )
    lines += [
        '',
        f'- On 1995: precision@5% = {fmt_pct(precision_val)}; recorded fraud prevalence = {fmt_pct(prevalence_val)}.',
        f'- On 1996: precision@5% = {fmt_pct(precision_test)}; recorded fraud prevalence = {fmt_pct(prevalence_test)}.',
        f'- From 1995 to 1996: AP difference = {ap_change:+.4f}; ROC-AUC difference = {auc_change:+.4f}.',
        '- The 1996 AP is below the 1996 positive-label prevalence; ROC-AUC is below 0.5.',
        '- The 1996 top-5% selected group contains no recorded positive fraud labels.',
        '',
        '## Interpretation — hypotheses, NOT established causes',
        '1. Time-dependent changes in feature distributions or feature/label relationships.',
        '2. Sampling variability and instability in rare-positive rankings.',
        '3. Historical investigation and labeling practices, including incomplete observed fraud labels.',
        '4. Unverified feature timestamps: early-claim availability has not been certified.',
        '5. Potential training-specific patterns and generalization errors.',
        '',
        'These are possible explanations, not proof of a specific failure mechanism.',
        '',
        '## Scientific integrity safeguards',
        '- **Do not** retrain or reselect models against 1996 outcomes.',
        '- **Do not** adjust thresholds, switch to XGBoost, or reverse the risk score because of the test.',
        '- **Do not** use the 1996 results as evidence for an expected business return.',
        '- Use 1994/1995 to study design issues; any revised candidate needs genuinely new, untouched holdout data for independent confirmation.',
        '- Previously observed aggregate 1996 prevalence was documented in the original audit; this is a limitation to disclose.',
        '',
        '## Product implications',
        'FraudLens can proceed as a **research demonstrator**, not as an operational fraud triage product.',
        'Add an explicit reliability warning and do not imply financial benefit from the failed holdout model.',
        'An economic simulator may show **clearly labeled hypothetical scenarios** but must keep observed model performance separate.',
        '',
        '## Next workstreams without holdout contamination',
        '1. Validate the 15 provisional feature timestamps using independent data documentation or SME review.',
        '2. Study shift and class imbalance **within 1994 and 1995 only** for exploratory insight.',
        '3. Build a scenario-only decision simulator with editable costs, constraints and assumptions.',
        '4. Add reproducibility, MLflow experiment history, monitoring and a FastAPI research demo with deployment blocked.',
        '',
        f'*Generated {datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")} from frozen summary files only. No model training, no test-row reading.*',
        '',
    ]
    DOCS.mkdir(parents=True, exist_ok=True)
    OUTPUT_REPORT.write_text('\n'.join(lines), encoding='utf-8')
    print('\nFRAUDLENS | PHASE 11 — POSTMORTEM REPORT COMPLETE')
    print('=' * 65)
    print('Frozen model:', model)
    print(f'1995: {int(float(val["frauds_top5pct"]))} recorded frauds / {int(val["review_n"])} reviews')
    print(f'1996: {int(float(test["frauds_top5pct"]))} recorded frauds / {int(test["review_n"])} reviews')
    print('Operational assessment: NOT DEPLOYABLE')
    print('No test rows/predictions or raw dataset read; no fitting or tuning.')
    print('Saved:')
    print('-', OUTPUT_REPORT)
    print('-', OUTPUT_CSV)
    print('NEXT: Evaluate research limitations and build a scenario-only business simulator.')


if __name__ == '__main__':
    main()
