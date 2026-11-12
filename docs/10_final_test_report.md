# FraudLens — Phase 10: Independent Final Test (1996)

**This is the one locked final-test result.** Never retune and replace it.

- Model: `svm_linear_calibrated`, fitted only on 1994.
- Selection: one 1995 comparison.
- Evaluation: 1996, fixed top-5% capacity (205 claims).

## Metrics

- **model:** svm_linear_calibrated
- **trained_on:** 1994
- **selected_on:** 1995
- **test_year:** 1996
- **n_test:** 4083
- **frauds_test:** 213
- **prevalence_test:** 0.052168
- **review_fraction:** 0.050000
- **review_n:** 205
- **frauds_top5pct:** 0
- **precision_top5pct:** 0.000000
- **recall_top5pct:** 0.000000
- **lift_top5pct:** 0.000000
- **average_precision:** 0.044887
- **roc_auc:** 0.475154
- **brier_score:** 0.049705
- **missed_frauds_outside_top5pct:** 213
- **false_alarms_in_top5pct:** 205

## Important caveats

- Recorded fraud is not necessarily all actual fraud.
- The aggregate 1996 fraud rate appeared in Phase 1; model fitting, selection, and threshold policy did not use the 1996 labels.
- All predictors remain PROVISIONAL, pending proof of availability at claim submission.
- No financial gains can be established without cost/recovery assumptions.
- Further analysis on 1996 is descriptive only, not a new model-selection process.
