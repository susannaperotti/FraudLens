# FraudLens — frozen initial validation plan (v1)

**Business scoring moment**: first notice of a claim, before investigation. Historical labels `FraudFound` describe *detected* fraud, not necessarily all actual fraud.

## Temporal-proxy split (by provided `Year` column)

- **1994 = training**: exploratory label-based analysis; subsequent in-training cross-validation; fit candidate models.
- **1995 = forward validation**: compare models, tune decision thresholds and probability calibration; do not use for exploratory feature hunting.
- **1996 = locked holdout**: evaluate the final selected process only once, at the end. Do not inspect 1996 target rates or feature-vs-label associations during development (historical summary figures may already have been viewed; document this as an existing limitation).

**Caveat:** the original data has no verified first-notice timestamps or accompanying official feature dictionary. `Year` is an *approximate chronological proxy*, not proof of a real out-of-time deployment test. Confirm its semantics if possible. If future evidence changes the protocol, version the change **before** testing.

## Leakage protection

- `PolicyNumber` never enters feature matrix. `Year` is only split metadata.
- `QUARANTINE` and `SENSITIVE_REVIEW` features remain outside the first predictive baseline.
- All 18 `PROVISIONAL` features are still unapproved assumptions; review them before modeling.
- Fit all imputers, scalers, encoders, resamplers, feature selection and hyperparameter tuning on training data only, inside appropriate pipelines/CV folds.
- No SMOTE, oversampling or target encoding before splitting.
- Tune on 1994 CV and evaluate model selection decisions on 1995. If a final model is refit using 1994+1995, document this explicitly and preserve a single untouched 1996 evaluation.

## Interpretation guardrails

- Correlation or a significant test does not prove causality or safe feature timing.
- EDA significance is exploratory; report Cramer's V and adjust valid chi-square p-values using Benjamini-Hochberg.
- Categories with any expected chi-square cell below five are descriptive only, not assigned a p-value.
- Dataset lacks observed claim recoveries and investigation costs; economics must be scenarios.
- Do not infer a person's guilt, deny claims, or automatically make adverse decisions from scores.

**Frozen by:** script `scripts/04_validation_and_eda.py` and SHA-256 of raw CSV stored in `docs/04_split_metadata.json`.
