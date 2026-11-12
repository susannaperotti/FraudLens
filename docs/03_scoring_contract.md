# FraudLens — Provisional scoring contract

**Prediction moment:** first notice of claim, before any investigation begins.

**Output:** calibrated fraud-risk estimate and **human-review priority**, never an automatic fraud verdict.

**Target:** `FraudFound` (Yes = detected fraud in historical records).

**Availability warning:** No official feature dictionary or workflow timestamps are available; the `PROVISIONAL` category is an assumption, not proof that the feature is safe.

**Modeling gate:** exclude PolicyNumber; hold back all QUARANTINE and SENSITIVE_REVIEW fields until justified. Keep Year for split/drift diagnostics, not as a predictor. Do not train until a train/validation/test protocol is frozen and feature decisions signed off.

**Quality flags:** 320 records have Age=0 matching AgeOfPolicyHolder='16 to 17'; one record has DayOfWeekClaimed=0 and MonthClaimed=0. Do not recode blindly.

**Risk:** labelled detected fraud may reflect investigation selection bias. No observed claims amounts, real investigation costs or recoveries are provided; economics require explicit scenarios.

**Next approval steps:** establish provenance for each column, fix splitting strategy (likely 1994–95 development and 1996 locked evaluation if chronology is adequate), and perform all fitting inside cross-validation pipelines.
