# Modeling decision log

## Decision 001 — Initial project definition
- Objective: prioritize potentially fraudulent insurance claims for **human investigation**.
- Positive label: `FraudFound = Yes`.
- Fraud label may capture *detected* fraud rather than every true fraud; investigate potential selection bias.

## Decision 002 — No model training before feature timing audit
- A feature must be demonstrably available at scoring time.
- `PolicyNumber`: provisional exclusion (unique identifier).
- `NumberOfSuppliments`, `Fault`: provisional high-risk features needing timing evidence.
- All other fields remain under review; see `feature_register.csv`.

## Decision 003 — Validation and assumptions (to be finalized)
- Candidate 1996 chronological holdout; verify distribution shift and sample size first.
- Prefer robust, leak-free stratified CV within development years.
- Test set must be untouched until evaluation is locked.
- Business values and expected savings are not present in the current dataset.
