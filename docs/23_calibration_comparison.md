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

## Probability calibration

The Brier score measures the mean squared error of predicted probabilities.
Lower values are better. Both recipes are evaluated on the same out-of-fold
claims, with a constant 1994 fraud-rate reference of 0.062156367.

| Fold | Original Brier | Isolated preprocessing Brier | Difference |
|---|---:|---:|---:|
| 1 | 0.061894333 | 0.061894345 | +0.000000012 |
| 2 | 0.061974725 | 0.061974729 | +0.000000004 |
| 3 | 0.061459938 | 0.061459955 | +0.000000017 |
| 4 | 0.062387828 | 0.062387838 | +0.000000010 |
| 5 | 0.062282858 | 0.062282858 | −0.000000001 |
| Pooled out-of-fold | 0.061999915 | 0.061999924 | +0.000000008 |

Differences are computed before rounding. The constant reference uses the
observed 1994 prevalence as a descriptive benchmark. The Brier difference is
negligible. For the reliability diagram, both recipes use the same five score
intervals, defined by quintiles of their combined out-of-fold scores. Each point
compares the bin's mean score with its observed fraud rate.

![Reliability diagram for the original and fold-isolated SVM recipes](../reports/figures/23_calibration_reliability.png)

The curves nearly overlap. In the original recipe, the lowest bin averaged a
6.21% predicted probability versus 4.15% observed fraud. The highest averaged
7.20% versus 10.91% observed. The correction isolates the inner preprocessing
but leaves this compression of the scores visible in the 1994 results.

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
baseline AP and Brier scores with the saved 1994 results. It uses only 1994
rows for fitting and evaluation, prints the metrics and bin counts, and writes
the reliability diagram. No model or predictions are saved. The 1995 validation and 1996
holdout are outside the experiment.
