# FraudLens — Phase 12: Economic Scenario Simulator

**RESEARCH-ONLY. NOT A VALIDATED MODEL OR DEPLOYMENT RECOMMENDATION.**

## Data integrity boundary
This script does not import the dataset, test predictions, frozen model, or any model metrics.
All fraud rates, review yields, confirmation rates and monetary amounts are hypothetical user inputs.
The SVM selected in phase 8 failed the phase 10 1996 test; the hypothetical prioritization scenario **must not be presented as performance achieved by FraudLens**.

## Assumptions
- `claims`: 1000
- `max_review_fraction`: 0.05
- `budget_eur`: 5000.0
- `cost_per_review_eur`: 100.0
- `prevalence`: 0.06
- `manual_hit_rate`: 0.09
- `hypothetical_hit_rate`: 0.15
- `confirmation_probability`: 0.8
- `recovery_probability`: 0.6
- `recoverable_eur_per_confirmed_fraud`: 2000.0

Investigations feasible under budget and cap: **50**.

## Expected scenario outcomes

| Strategy | Investigations | Selected frauds (expected) | Confirmed (expected) | Costs | Recoveries | Net value |
|---|---:|---:|---:|---:|---:|---:|
| random_selection | 50 | 3.00 | 2.40 | EUR 5,000 | EUR 2,880 | EUR -2,120 |
| manual_triage_hypothesis | 50 | 4.50 | 3.60 | EUR 5,000 | EUR 4,320 | EUR -680 |
| hypothetical_prioritization_NOT_FraudLens_SVM | 50 | 7.50 | 6.00 | EUR 5,000 | EUR 7,200 | EUR 2,200 |

## Break-even threshold
10.42% assumed selected-fraud hit rate.

## Important limitations
- These are expected values, not observed outcomes or causal estimates.
- A random triage assumption is a theoretical reference, not an actual randomized study.
- No uncertainty intervals or fraud loss distribution have been estimated.
- Confirmed frauds and cash recoveries depend on separate hypothetical investigation assumptions.
- Any decision-tool deployment requires prospective data, temporal feature verification, model validation and governance sign-off.

## Experiment preservation
No training or validation is performed. No locked 1996 outputs are opened or modified.
Results are saved only in `reports/12_*` and `docs/12_*`.
