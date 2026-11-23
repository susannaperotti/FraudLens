# FraudLens — Phase 11: Generalization Failure Postmortem

> **Decision: NOT DEPLOYABLE.** This postmortem does not change the locked result.

## Frozen research design
- Training: 1994 only; feature set: 15 provisional features.
- Selection: once on 1995, `svm_linear_calibrated` selected.
- Test: one evaluation on 1996; fixed top-ceil(5%) review policy.
- All fit parameters, model selection, features and review capacity frozen before test.

## Generalization comparison

| Partition | Investigations | Found fraud labels | Average Precision | ROC-AUC | Brier |
|---|---:|---:|---:|---:|---:|
| 1994 outer CV (OOF) | 308 | 40 | 0.0950 | 0.6065 | 0.0620 |
| 1995 validation | 260 | 29 | 0.0987 | 0.6479 | 0.0545 |
| 1996 locked test | 205 | 0 | 0.0449 | 0.4752 | 0.0497 |

- On 1995: precision@5% = 11.15%; recorded fraud prevalence = 5.79%.
- On 1996: precision@5% = 0.00%; recorded fraud prevalence = 5.22%.
- From 1995 to 1996: AP difference = -0.0538; ROC-AUC difference = -0.1728.
- The 1996 AP is below the 1996 positive-label prevalence; ROC-AUC is below 0.5.
- The 1996 top-5% selected group contains no recorded positive fraud labels.

## Interpretation — hypotheses, NOT established causes
1. Time-dependent changes in feature distributions or feature/label relationships.
2. Sampling variability and instability in rare-positive rankings.
3. Historical investigation and labeling practices, including incomplete observed fraud labels.
4. Unverified feature timestamps: early-claim availability has not been certified.
5. Potential training-specific patterns and generalization errors.

These are possible explanations, not proof of a specific failure mechanism.

## Follow-up monthly label audit

The [monthly audit](../reports/24_label_audit.csv) reproduces the frozen score
ranking. January, February, March and December 1996 account for 194 of 205
reviewed claims (94.6%) and 1,240 of 4,083 total claims (30.4%). They contain
three recorded frauds. The remaining eight months contain 210 recorded frauds
across 2,843 claims. Within those eight months, the same frozen scores give
AP 0.091, ROC-AUC 0.599 and 11 positives among 143 reviewed claims, close to
the random-review expectation of 10.6.

Very low recorded rates are consistent with changes in investigation or label
capture. The dataset does not identify which individual claims were investigated,
so investigation coverage and actual fraud prevalence remain unknown. The
subset was defined after inspecting recorded outcomes.

## Scientific integrity safeguards
- **Do not** retrain or reselect models against 1996 outcomes.
- **Do not** adjust thresholds, switch to XGBoost, or reverse the risk score because of the test.
- **Do not** use the 1996 results as evidence for an expected business return.
- Use 1994/1995 to study design issues; any revised candidate needs genuinely new, untouched holdout data for independent confirmation.
- Previously observed aggregate 1996 prevalence was documented in the original audit; this is a limitation to disclose.

## Product implications
FraudLens can proceed as a **research demonstrator**, not as an operational fraud triage product.
Add an explicit reliability warning and do not imply financial benefit from the failed holdout model.
An economic simulator may show **clearly labeled hypothetical scenarios** but must keep observed model performance separate.

## Next workstreams without holdout contamination
1. Validate the 15 provisional feature timestamps using independent data documentation or SME review.
2. Study shift and class imbalance **within 1994 and 1995 only** for exploratory insight.
3. Build a scenario-only decision simulator with editable costs, constraints and assumptions.
4. Add reproducibility, MLflow experiment history, monitoring and a FastAPI research demo with deployment blocked.

*Generated 2026-11-06 14:49 UTC from frozen summary files only. No model training, no test-row reading.*
