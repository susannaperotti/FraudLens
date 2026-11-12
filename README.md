# FraudLens — From Prediction to Decision

**Project:** Applied Machine Learning, Albert School.
**Business problem:** How can a European insurer prioritize claims for investigation while controlling false alarms, investigator capacity and costs?

## What is implemented now
- Original `carclaims.csv` recovered without modification from the course presentation.
- Reproducible non-modeling data audit (`scripts/01_audit.py`).
- A **provisional** feature register to verify at what point in the workflow each input exists.

## Quick start (macOS, Windows or Linux)
1. Open this folder in VS Code.
2. Open its integrated terminal.
3. Install `uv` if it is not already installed: https://docs.astral.sh/uv/getting-started/installation/
4. Run:
   ```bash
   uv sync
   uv run python scripts/01_audit.py
   ```
5. Inspect `reports/audit_summary.csv`, `reports/feature_profile.csv`, and `reports/fraud_by_year.csv`.
6. Open `docs/feature_register.csv`, review uncertain inputs and document each decision.

### Alternative if `uv` is not available
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'pandas>=2.0,<3'
python scripts/01_audit.py
```

## Scope and safeguards
- **Target:** `FraudFound` ('Yes' = positive class).
- **Original data:** 15,420 rows, 33 columns, 923 known fraud labels (5.99%).
- **Historical scope:** 1994–1996. External real-world applicability is *not established*.
- **First priority:** temporal availability of each feature; some fields may be created or updated only *after* an investigation starts.
- **Train/test:** DO NOT randomly preprocess the full dataset or fit feature encoders outside CV. Keep the final test untouched. A temporal holdout on 1996 is a candidate design after checking distributions.
- **Imbalance:** a 94% majority-class accuracy is not evidence of useful fraud detection. Prefer PR-AUC/average precision, recall at a review-capacity limit and calibrated risk.
- **Overfitting:** compare train-vs-validation performance, use repeated CV/hyperparameter search only on the development set, and report uncertainty.
- **Economic optimizer:** without true monetary amounts, outputs are *scenario analyses* using explicit assumptions, not validated financial outcomes.
- **No automated fraud accusations:** recommend human review, not automatic denial or adverse actions.

## Roadmap
1. Audit and evidence; feature/timing review (current stage).
2. Leakage-safe preprocessing pipeline and split protocol.
3. Dummy, Logistic Regression, SVM, XGBoost and stacking; equal evaluation protocol.
4. Confidence intervals, calibration, SHAP and weak-slice analysis.
5. Decision optimization and scenario simulator.
6. MLflow reproducibility, FastAPI and interactive dashboard.
7. Technical README, Git history and 10-minute oral defence.

## Dataset provenance
CSV bytes were decoded from the `claimsCsv` field embedded in the user-provided HTML course deck `Applied_ML_Session_1_Albert.html`. The dataset was not modified. The deck describes a mutualised 2–3-person project with an accountable GitHub repository and oral defence.
