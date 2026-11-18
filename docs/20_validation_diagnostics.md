# Retrospective diagnostics on 1995 validation

These diagnostics use the saved scores from the six original candidates, fitted on 1994. The model, score ordering policy and review capacity remain frozen. The 1996 holdout was excluded from the analysis.

## Uncertainty in model comparison

We sampled the 5,195 validation claims with replacement 1,000 times using seed 42. Each replicate uses the same sampled claims for every candidate. We recompute average precision (AP) and the fraud count under the original budget of 260 reviews, preserving original row order for tied scores. The dummy prior provides an AP reference. It has constant scores, so it is omitted from the ranking comparison.

The SVM had AP **0.0987** (95% percentile interval **0.0834–0.1201**). It found **29** frauds versus **24** for XGBoost in the top 5%. The paired 95% interval for **XGBoost minus SVM** is **−20 to +5 frauds**, so the 1995 count does not establish that the SVM is better at this review budget. The intervals describe sampling variability conditional on the fitted candidates and the 1995 cohort. They assume independent claims and do not account for training variability, temporal shifts, multiple comparisons or the fact that the reference model was selected on this cohort.

[Candidate metrics and paired intervals](../reports/20_validation_uncertainty.csv)

## Calibration

The five score bins contain 1,039 claims each. The lowest bin has a mean score of **6.27%** and an observed fraud rate of **1.83%**. The highest has a mean score of **7.15%** and an observed rate of **11.55%**. The Brier score is **0.05449** for the SVM and **0.05466** for the dummy prior. The similar Brier scores coexist with substantial discrepancies between predicted and observed rates across score bins.

[Calibration by score bin](../reports/20_validation_calibration.csv)

## Performance by subgroup

The subgroup analysis applies the same global top-5% review list to accident area, vehicle category and policy type. It counts reviewed claims, detected frauds, precision and recall within each subgroup. The review budget is applied across the whole portfolio.

The review list found **1/29** recorded frauds among Sport claims and **0/11** in Liability. Liability had only two reviewed claims, so its observed precision is based on a small denominator. These are descriptive results for the 1995 portfolio.

[Subgroup results](../reports/20_validation_slices.csv)

## Reproducing the tables

Use the provided course CSV (downloadable from the project section of the Session 1 HTML) at `data/raw/carclaims.csv` and obtain the original private 1995 scores at `reports/08_validation_predictions.csv` through an authorized handoff. The row index in that file refers to the original CSV order after filtering to 1995. Run:

```sh
uv sync --locked
uv run python scripts/20_validation_diagnostics.py
```

The script checks the fingerprints of the course CSV and model-selection files and cross-checks the scores against the frozen aggregate metrics. It writes only the three linked aggregate tables.
