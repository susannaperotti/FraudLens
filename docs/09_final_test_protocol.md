# FraudLens — Locked Final-Test Protocol (Phase 9)

**Status:** Pre-test sign-off for a research-only model. The 1996 test has NOT been evaluated.

## Locked decision

- Model: `svm_linear_calibrated`, artifact saved after training on **1994 only**.
- Selection: one comparison on **1995**, fixed top-5% investigation-capacity rule.
- Final test: **1996 (4,083 claims)**, held out from model fit and model selection.
- Inputs: exactly the 15 features frozen in `08_model_selection_freeze.json`.
- Ranking: predict risk scores, investigate the top `ceil(0.05 * 4,083) = 205` claims.
- No additional tuning, refitting, calibration or feature engineering before the final test.

## Metrics to report on the single final test

Average Precision, ROC-AUC, Brier score, precision/recall/fraud count/lift at the top 5%. Show base rate and avoid claiming causal or financial effects from classification metrics.

## Research limitations and safeguards

- Feature availability at claim submission has **not** been verified by an official data dictionary.
- Year-only splits approximate time; we lack true event timestamps.
- Selecting among six models with 1995 can still produce model-selection optimism.
- Investigations may affect which frauds appear in recorded labels.
- The selected model's calibration and workflow cost assumptions are not production-validated.
- Any additional modeling after the final test must be labeled **exploratory** and cannot replace the locked result.

## Integrity hashes

- Frozen model SHA-256: `06973cf82c2dd5ac878f1c69d4f0766dcc905fc1b4303e4da31f43b8e4c85f50`
- Phase-8 selection metadata SHA-256: `6d3b1d8453612a52140b3d4beaef35803d464b097542d4a911b07c64d2d66f55`

**Next step:** review the signed-off protocol and only then run a dedicated, one-shot Phase 10 script on the 1996 test set.
