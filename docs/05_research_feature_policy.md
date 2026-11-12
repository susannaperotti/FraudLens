# FraudLens — Phase 5 research feature policy

**Status:** research-only assumptions; no production feature is approved. No model trained by Phase 5.

## Time boundary
Predict at first notice of loss, before investigation. The study has no official feature dictionary or reliable per-field timestamps: leakage remains possible even among provisional fields. Data refer to detected fraud (`FraudFound`), not all fraud.

## Immutable split
Training 1994; validation 1995; locked test 1996. Year is an *approximate* time proxy; exact claim-receipt chronology has not been verified. This script accesses target labels only on 1994 training records. Training label rate is not a deployment estimate.

## Preliminary core experiment (15 features)
`WeekOfMonth`, `DayOfWeek`, `Make`, `AccidentArea`, `DayOfWeekClaimed`, `MonthClaimed`, `WeekOfMonthClaimed`, `VehicleCategory`, `VehiclePrice`, `Deductible`, `Days:Policy-Accident`, `Days:Policy-Claim`, `AgeOfVehicle`, `NumberOfCars`, `BasePolicy`

Excluded from the core: `Month` (possible unstable seasonality), `PolicyType` (coverage redundancy plus vehicle-type mismatch), `AgentType` (operational availability uncertainty). Alternatives are stored in `docs/05_research_feature_sets.json` and must be compared by the same train-only CV and 1995 validation protocol.

## Findings from 1994 only
- `PolicyType` coverage segment matches `BasePolicy`: 100.0% of training records.
- Its vehicle segment matches `VehicleCategory`: 68.7%; 1,922 training rows disagree. See `reports/05_policytype_disagreements.csv`. This is an **unresolved semantic/data-quality issue**, not evidence of corruption or leakage by itself.
- 1994 August positive-label rate: 11.91%; October: 0.22%. This is **not proof of leakage**; requires stability testing without peeking at 1996 labels.
- Age coded as zero and age band 16–17: 155 training records; no automatic correction.

## Mandatory next gates
1. Run a DummyClassifier and a regularized LogisticRegression inside sklearn preprocessing pipelines on **1994 only** with train-only cross-validation.
2. Evaluate shortlisted models once on 1995; evaluate performance, probability calibration and threshold/capacity trade-offs. Do not choose features after inspecting 1996 labels.
3. Later compare the course-required SVM, XGBoost and stacking under the identical data/feature protocol; log experiments in MLflow.
4. Keep all high-risk/quarantined and sensitive columns out of the primary experiments. Use SHAP and slice monitoring with appropriate safeguards later.
5. Ensure validation re-use is clearly documented; freeze the final process before running the 1996 holdout **once**.

This document proposes research experiments, not a final certification that features were available at first notice.
