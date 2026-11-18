# Frozen pipeline audit and reproduction

Scope covers 1994 training and 1995 forward validation. The course HTML's
embedded CSV matches the local CSV byte for byte. The reproduction script checks
that file's fingerprint, keeps only 1994 and 1995 rows for analysis, and fits
temporary copies of the original recipes in memory. No new model is saved,
selected or deployed. The 1996 test was not run and its labels and predictions
were not analyzed.

## Data leakage

- **Outer 1994 folds and forward validation.** The original code fits imputers,
  standardization, one-hot encoding and the estimator on the training subset
  of each outer fold. The 1995 transformation uses statistics learned in
  1994. Stacking fits each base pipeline inside its internal stacking split.
- **Internal SVM calibration.** The calibrator sits after preprocessing.
  Imputers, scaling and encoding have already seen the feature values of the
  calibration holdout before the calibrator creates its three internal splits.
  This is unsupervised information sharing within the outer training subset.
  It can affect the calibration estimates. The outer holdout and 1995 remain
  outside those fits. The same limitation applies to the SVM inside stacking.
  A future correction would put the SVM preprocessing inside the estimator
  passed to the calibrator. That change would require separate approval and a
  new evaluation protocol.
- **Feature selection before CV.** Each fold uses the same frozen 15 columns.
  The earlier feature review used labels across 1994 to inspect seasonality
  before dropping accident month, so outer-fold labels informed that design
  decision. The CV numbers are conditional on this preselected feature set.
  A fold-isolated estimate of the entire feature-selection procedure would
  require nesting the review or defining the columns independently of those
  outcomes.
- **Duplicated claims.** No policy ID and no exact record fingerprint appeared
  on both sides of any outer fold, any internal SVM calibration fold or across
  1994–1995. The record fingerprint
  uses all original fields except policy ID, year and target, so an exact copy
  with a different ID or label can still match. There were 50 distinct identical
  15-feature signatures shared by 1994 and 1995, and 6, 13, 13, 11 and 13 across
  the outer folds. Internal calibration splits shared 4–15 signatures.
  These are matches on coarsely coded model inputs.
  Without a stable claim identifier or detailed incident timestamps, the
  checks cannot rule out near-duplicates or related cases.
- **Investigation outcome.** The selected schema excludes the target
  `FraudFound`, `PolicyNumber`, `Year` and investigation-sensitive fields
  such as `Fault`, `NumberOfSuppliments`, `PoliceReportFiled` and
  `WitnessPresent`. None of the selected fields explicitly encodes the target
  by name or documented definition. Without a source that establishes the
  original value and recording time, an indirect outcome proxy or a later
  correction cannot be ruled out.

## First-notice availability

All 15 scoring fields are **unverified**. The dataset lacks a source that
establishes the values as they were known at first notice of loss.

| Fields | Evidence still needed |
|---|---|
| `WeekOfMonth`, `DayOfWeek`, `AccidentArea` | Initial incident record and history of later corrections |
| `DayOfWeekClaimed`, `MonthClaimed`, `WeekOfMonthClaimed` | Timestamp semantics for first receipt and meaning of the `0` codes |
| `Make`, `VehicleCategory`, `AgeOfVehicle` | Vehicle record available at first notice and definitions of derived categories |
| `VehiclePrice` | Source of the value band and proof it precedes any later appraisal |
| `Deductible`, `BasePolicy`, `NumberOfCars` | Policy snapshot effective for the claim |
| `Days:Policy-Accident`, `Days:Policy-Claim` | Derivation and availability of the relevant policy and incident or receipt dates |

See the [feature timing decisions](03_feature_timing_decisions.csv) for the
status of the original columns.

## Average Precision and overfitting

AP is higher on the training subsets than on their corresponding holdouts for
all five folds. Fraud rates are shown alongside AP because a constant ranking's
AP equals the positive-label rate.

| 1994 fold | Fit AP | Holdout AP | Fit fraud rate | Holdout fraud rate |
|---|---:|---:|---:|---:|
| 1 | 0.1347 | 0.1104 | 6.656% | 6.672% |
| 2 | 0.1718 | 0.1254 | 6.656% | 6.672% |
| 3 | 0.1152 | 0.1112 | 6.675% | 6.596% |
| 4 | 0.0629 | 0.0588 | 6.654% | 6.678% |
| 5 | 0.0814 | 0.0807 | 6.654% | 6.678% |
| Mean | 0.1132 | 0.0973 | | |
| Sample SD | 0.0431 | 0.0270 | | |

| Cohort | AP | Fraud rate |
|---|---:|---:|
| Full 1994, evaluated on the same rows used for fit | 0.1250 | 6.659% (409/6,142) |
| 1994 pooled out-of-fold predictions | 0.0950 | 6.659% (409/6,142) |
| 1995 forward validation | 0.0987 | 5.794% (301/5,195) |

The mean fit-to-holdout gap is 0.0159 AP, consistent with some in-sample
optimism. Holdout AP ranges from 0.0588 to 0.1254 despite nearly identical
fraud rates. The 1995 AP is close to the 1994 out-of-fold AP and comes from
the same cohort used to select the SVM. It is not independent confirmation.

## Reproduction scope

From the original CSV and the pinned environment, the audit script reproduces
the five SVM fold AP pairs and the 1995 metrics for the six original candidates.
It compares numerical metrics to the frozen tables with absolute tolerance
`1e-7` for floating-point variation. Review counts are integers so any
difference of one or more still fails. This reproduces the metrics rather than
recreating the signed-off model file that the separate FastAPI demo loads.

## Protocol for a future model

A new score requires a new, independent temporal holdout. The 1994 and 1995
results informed earlier decisions and the 1996 results have already been
observed. A replay of those results provides a reproducibility check.

1. Define the scoring time as first notice of loss. For each candidate field,
   record its source, definition, timestamp, revision history and whether a
   later investigation can update it. Use the value available at scoring time
   and exclude fields whose availability cannot be established.
2. Define the exposure and outcome windows, the model-selection metric and
   review budget before evaluating candidates. Allow enough time for fraud
   labels to mature. Keep records for the same claim or linked group together
   across splits, and use chronological boundaries if event timestamps exist.
3. Put imputation, encoding and any data-driven feature selection inside the
   estimator fitted on the relevant training split. When calibrating an SVM,
   put that estimator and preprocessing inside the calibration wrapper. Choose
   features, model settings and review policy on development data.
4. Freeze the inputs, code and decision rule before evaluating once on a new
   holdout. Report AP with the fraud prevalence, calibration, detected frauds
   at the fixed review capacity, uncertainty and subgroup denominators.

The historical reproduction stops if the same policy ID or exact record appears
across the partitions it checks. It generates all six candidates' 1995 scores
before constructing the 1995 target vector for evaluation. Matching model-input
signatures remain a diagnostic because different cases can share those values.
