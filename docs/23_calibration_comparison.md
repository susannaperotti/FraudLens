# 1994 SVM calibration comparison

**Status: NOT_DEPLOYABLE**

The comparison uses the same five stratified outer folds, the same 15 features
and the original Linear SVM and sigmoid-calibration settings. In the original
recipe, preprocessing is fitted once per outer training split. In the separate
comparison, preprocessing is inside the estimator passed to
`CalibratedClassifierCV` and is fitted independently on the training rows of
each of its three inner splits. Both recipes are fitted in memory and evaluated
on the same outer holdouts. The frozen model and top-5% review policy are
unchanged. Average Precision evaluates the ranking without applying a threshold.

| Fold | Original AP | Isolated preprocessing AP | Difference |
|---|---:|---:|---:|
| 1 | 0.110405 | 0.110405 | +0.000000 |
| 2 | 0.125384 | 0.125384 | +0.000000 |
| 3 | 0.111233 | 0.111229 | −0.000004 |
| 4 | 0.058813 | 0.058811 | −0.000001 |
| 5 | 0.080690 | 0.080690 | +0.000000 |
| Pooled out-of-fold | 0.094957 | 0.094956 | −0.000001 |

Differences are computed before rounding. The original fold and pooled AP values
match the saved results. At four decimals both pooled values are 0.0950.
The preprocessing correction had a negligible effect on ranking in this cohort.
Average Precision alone cannot establish the effect on probability calibration.

## Accident month

The [feature policy](05_research_feature_policy.md) records the rationale and
reports 11.91% recorded fraud in August and 0.22% in October on the full 1994
cohort. The [original script](../scripts/05_feature_readiness.py) computes monthly
rates and then excludes `Month` unconditionally. The project documents no
threshold or decision rule for translating rates into an inclusion decision.
The predefined sensitivity set simply adds `Month`. It cannot reproduce the
original label-informed decision inside each fold. No second comparison was
run, so the effect of that feature-selection decision remains unquantified.

## Reproduce

With the original course CSV at `data/raw/carclaims.csv` and the locked
environment, run:

```sh
uv run --locked python scripts/23_calibration_comparison.py
```

The script verifies the original CSV fingerprint and compares reproduced
baseline AP with the saved 1994 results. It uses only 1994 rows for fitting and
evaluation. No model or predictions are saved. The 1995 validation and 1996
holdout are outside the experiment.
