"""FraudLens Phase 12 — scenario-only investigation strategy simulator.

Run from the FraudLens project root:
    uv run python scripts/12_strategy_simulator.py

Optional illustrative inputs:
    uv run python scripts/12_strategy_simulator.py --budget 7500 --hypothetical-hit-rate 0.18

Research boundary: this is NOT a validated prediction system.
No access to claims, labels, frozen 1995/1996 scores, or serialized models.
All performance and economic quantities are supplied hypothetical assumptions.
Existing frozen experiment artifacts are never changed.
"""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from math import floor, isfinite
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'reports'
DOCS = ROOT / 'docs'
FIGURES = REPORTS / 'figures'


@dataclass(frozen=True)
class Assumptions:
    claims: int
    max_review_fraction: float
    budget_eur: float
    cost_per_review_eur: float
    prevalence: float
    manual_hit_rate: float
    hypothetical_hit_rate: float
    confirmation_probability: float
    recovery_probability: float
    recoverable_eur_per_confirmed_fraud: float


@dataclass(frozen=True)
class Scenario:
    strategy: str
    evidence_type: str
    reviews: int
    expected_fraud_cases_selected: float
    expected_fraud_cases_confirmed: float
    expected_recoveries_eur: float
    investigation_spend_eur: float
    expected_net_value_eur: float
    selected_fraud_rate_assumed: float
    expected_recall_fraction: float


def fraction(value: str) -> float:
    result = float(value)
    if not isfinite(result) or not 0 <= result <= 1:
        raise argparse.ArgumentTypeError('Must be a finite fraction between 0 and 1 (e.g. 0.15).')
    return result


def nonneg(value: str) -> float:
    result = float(value)
    if not isfinite(result) or result < 0:
        raise argparse.ArgumentTypeError('Must be a nonnegative finite number.')
    return result


def positive(value: str) -> float:
    result = nonneg(value)
    if result <= 0:
        raise argparse.ArgumentTypeError('Must be a strictly positive number.')
    return result


def positive_int(value: str) -> int:
    try:
        result = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError('Must be an integer.') from exc
    if result <= 0:
        raise argparse.ArgumentTypeError('Must be a positive integer.')
    return result


def parse_args() -> Assumptions:
    p = argparse.ArgumentParser(description='Scenario-only economic simulator, NOT model evaluation')
    p.add_argument('--claims', type=positive_int, default=1000, help='Illustrative claim portfolio size')
    p.add_argument('--max-review-fraction', type=fraction, default=0.05)
    p.add_argument('--budget', type=nonneg, default=5000.0, help='Investigation budget in EUR')
    p.add_argument('--cost-per-review', type=positive, default=100.0, help='EUR per investigated claim')
    p.add_argument('--prevalence', type=fraction, default=0.06, help='Assumed fraud prevalence, NOT a test estimate')
    p.add_argument('--manual-hit-rate', type=fraction, default=0.09, help='Hypothetical manual triage yield')
    p.add_argument('--hypothetical-hit-rate', type=fraction, default=0.15, help='Hypothetical optimized triage yield; NOT model performance')
    p.add_argument('--confirmation-prob', type=fraction, default=0.80)
    p.add_argument('--recovery-prob', type=fraction, default=0.60)
    p.add_argument('--recoverable-per-fraud', type=nonneg, default=2000.0, help='Assumed EUR per confirmed case')
    a = p.parse_args()
    return Assumptions(
        claims=a.claims,
        max_review_fraction=a.max_review_fraction,
        budget_eur=a.budget,
        cost_per_review_eur=a.cost_per_review,
        prevalence=a.prevalence,
        manual_hit_rate=a.manual_hit_rate,
        hypothetical_hit_rate=a.hypothetical_hit_rate,
        confirmation_probability=a.confirmation_prob,
        recovery_probability=a.recovery_prob,
        recoverable_eur_per_confirmed_fraud=a.recoverable_per_fraud,
    )


def review_count(a: Assumptions) -> int:
    # A hard constraint on BOTH budget and maximum investigation capacity.
    return min(a.claims, floor(a.claims * a.max_review_fraction), floor(a.budget_eur / a.cost_per_review_eur))


def evaluate(a: Assumptions, strategy: str, assumed_hit_rate: float, reviews: int) -> Scenario:
    # Analytical expectation; not a measured model score or observed label.
    total_expected_fraud = a.claims * a.prevalence
    selected = reviews * assumed_hit_rate
    if selected > total_expected_fraud + 1e-9:
        raise ValueError(
            f'{strategy}: assumed {selected:.2f} fraudulent selected claims exceeds '
            f'the {total_expected_fraud:.2f} expected frauds in the portfolio. '
            'Reduce hit rate, review share, or increase assumed prevalence.'
        )
    confirmed = selected * a.confirmation_probability
    recovered = confirmed * a.recovery_probability * a.recoverable_eur_per_confirmed_fraud
    spent = reviews * a.cost_per_review_eur
    return Scenario(
        strategy=strategy,
        evidence_type='HYPOTHETICAL, NOT VALIDATED',
        reviews=reviews,
        expected_fraud_cases_selected=selected,
        expected_fraud_cases_confirmed=confirmed,
        expected_recoveries_eur=recovered,
        investigation_spend_eur=spent,
        expected_net_value_eur=recovered - spent,
        selected_fraud_rate_assumed=assumed_hit_rate,
        expected_recall_fraction=(selected / total_expected_fraud if total_expected_fraud else 0.0),
    )


def fmt_eur(value: float) -> str:
    return f'EUR {value:,.0f}'


def run(a: Assumptions) -> None:
    n = review_count(a)
    if n == 0:
        raise ValueError('No investigations fit the stated budget/review cap. Increase budget/capacity.')
    if a.prevalence == 0 and (a.manual_hit_rate > 0 or a.hypothetical_hit_rate > 0):
        raise ValueError('Cannot assume fraud-finding strategies with zero prevalence.')
    baselines = [
        evaluate(a, 'random_selection', a.prevalence, n),
        evaluate(a, 'manual_triage_hypothesis', a.manual_hit_rate, n),
        evaluate(a, 'hypothetical_prioritization_NOT_FraudLens_SVM', a.hypothetical_hit_rate, n),
    ]
    REPORTS.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    with (REPORTS / '12_scenario_comparison.csv').open('w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(asdict(baselines[0]).keys()))
        writer.writeheader()
        writer.writerows(asdict(row) for row in baselines)

    sensitivity = []
    for hit_percentage in range(0, 101):
        hit_rate = hit_percentage / 100
        if n * hit_rate > a.claims * a.prevalence + 1e-9:
            break
        sensitivity.append(evaluate(a, 'sensitivity_only', hit_rate, n))
    with (REPORTS / '12_hit_rate_sensitivity.csv').open('w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(asdict(sensitivity[0]).keys()))
        writer.writeheader()
        writer.writerows(asdict(row) for row in sensitivity)

    recovery_per_selected_fraud = (
        a.confirmation_probability * a.recovery_probability
        * a.recoverable_eur_per_confirmed_fraud
    )
    break_even_hit_rate = (
        a.cost_per_review_eur / recovery_per_selected_fraud
        if recovery_per_selected_fraud else None
    )
    meta = {
        'run_utc': datetime.now(timezone.utc).isoformat(),
        'method': 'analytical scenario simulation; no empirical estimates used',
        'validated_model': 'NOT USED. Prior frozen SVM failed 1996 operational gate.',
        'dataset_access': False,
        'model_access': False,
        'frozen_test_access': False,
        'assumptions': asdict(a),
        'reviews': n,
        'break_even_hit_rate_assuming_no_fixed_costs': break_even_hit_rate,
        'interpretation': 'All inputs are adjustable assumptions; no strategy may be deployed based on this simulation.',
    }
    (DOCS / '12_simulator_assumptions.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')

    report = [
        '# FraudLens — Phase 12: Economic Scenario Simulator',
        '',
        '**RESEARCH-ONLY. NOT A VALIDATED MODEL OR DEPLOYMENT RECOMMENDATION.**',
        '',
        '## Data integrity boundary',
        'This script does not import the dataset, test predictions, frozen model, or any model metrics.',
        'All fraud rates, review yields, confirmation rates and monetary amounts are hypothetical user inputs.',
        'The SVM selected in phase 8 failed the phase 10 1996 test; the hypothetical prioritization '
        'scenario **must not be presented as performance achieved by FraudLens**.',
        '',
        '## Assumptions',
    ]
    for k, v in asdict(a).items():
        report.append(f'- `{k}`: {v}')
    report.extend(['', f'Investigations feasible under budget and cap: **{n}**.', '', '## Expected scenario outcomes', '',
                   '| Strategy | Investigations | Selected frauds (expected) | Confirmed (expected) | Costs | Recoveries | Net value |',
                   '|---|---:|---:|---:|---:|---:|---:|'])
    for s in baselines:
        report.append(f'| {s.strategy} | {s.reviews} | {s.expected_fraud_cases_selected:.2f} '
                      f'| {s.expected_fraud_cases_confirmed:.2f} | {fmt_eur(s.investigation_spend_eur)} '
                      f'| {fmt_eur(s.expected_recoveries_eur)} | {fmt_eur(s.expected_net_value_eur)} |')
    be_text = ('Not defined with zero expected recovery per hit.' if break_even_hit_rate is None
               else f'{100 * break_even_hit_rate:.2f}% assumed selected-fraud hit rate')
    report.extend(['', f'## Break-even threshold', f'{be_text}.',
                   '', '## Important limitations',
                   '- These are expected values, not observed outcomes or causal estimates.',
                   '- A random triage assumption is a theoretical reference, not an actual randomized study.',
                   '- No uncertainty intervals or fraud loss distribution have been estimated.',
                   '- Confirmed frauds and cash recoveries depend on separate hypothetical investigation assumptions.',
                   '- Any decision-tool deployment requires prospective data, temporal feature verification, '
                   'model validation and governance sign-off.',
                   '', '## Experiment preservation',
                   'No training or validation is performed. No locked 1996 outputs are opened or modified.',
                   'Results are saved only in `reports/12_*` and `docs/12_*`.',
                   ''])
    (DOCS / '12_scenario_methodology.md').write_text('\n'.join(report), encoding='utf-8')

    # Plot solely the hypothetical sensitivity curve, clearly labeled.
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot([100 * s.selected_fraud_rate_assumed for s in sensitivity],
                [s.expected_net_value_eur for s in sensitivity])
        ax.axhline(0, linestyle='--', linewidth=1)
        ax.set_xlabel('Assumed fraud hit rate in investigated claims (%)')
        ax.set_ylabel('Expected net value (EUR)')
        ax.set_title('HYPOTHETICAL sensitivity — not observed model performance')
        fig.tight_layout()
        fig.savefig(FIGURES / '12_hypothetical_hit_rate_sensitivity.png', dpi=150)
        plt.close(fig)
    except ImportError:
        print('Matplotlib not installed; CSV and methodology were created, plot skipped.')

    print('\nFRAUDLENS | PHASE 12 — HYPOTHETICAL ECONOMIC STRATEGIES')
    print('=' * 73)
    print('NO models, labels, claims data or frozen 1996 outputs accessed.')
    print('ASSUMPTIONS ONLY — results are NOT validation of FraudLens.')
    print(f'Illustrative claims: {a.claims:,} | Reviews affordable: {n} '
          f'| Budget: {fmt_eur(a.budget_eur)}')
    for s in baselines:
        print(f'  {s.strategy:44} reviews={s.reviews:3} | expected confirmed={s.expected_fraud_cases_confirmed:5.2f} '
              f'| net={fmt_eur(s.expected_net_value_eur):>12}')
    print('Break-even hypothetical hit rate:', be_text)
    print('Saved: reports/12_scenario_comparison.csv')
    print('       reports/12_hit_rate_sensitivity.csv')
    print('       docs/12_simulator_assumptions.json')
    print('       docs/12_scenario_methodology.md')
    print('       reports/figures/12_hypothetical_hit_rate_sensitivity.png (if matplotlib available)')
    print('NEXT: Document business assumptions, then develop a simulator UI / FastAPI without deployment claims.')


if __name__ == '__main__':
    try:
        run(parse_args())
    except ValueError as exc:
        raise SystemExit(f'Invalid scenario assumptions: {exc}') from exc
