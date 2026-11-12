# FraudLens
## Intelligent Insurance Fraud Decision Platform

**Albert School | Applied Machine Learning**

**Status: Research prototype — NOT DEPLOYABLE**

### 1. Project Overview

FraudLens investigates whether machine learning can help insurance companies prioritize potentially fraudulent claims under limited investigation budgets.

The project combines machine learning, temporal validation, explainability, experiment tracking, financial simulations and model governance.

### 2. Dataset

- 15,420 insurance claims
- 33 original columns
- 923 fraud cases (5.99%)
- Target variable: FraudFound
- Historical period: 1994–1996

The original dataset is not distributed in this repository.

### 3. Research Methodology

| Period | Cases | Purpose |
|---|---:|---|
| 1994 | 6,142 | Training and cross-validation |
| 1995 | 5,195 | Forward validation and model selection |
| 1996 | 4,083 | Locked final test |

The 1996 test was performed once and was not reused for model optimization.

### 4. Machine Learning Models

The following models were evaluated:

- Dummy classifier
- Standard Logistic Regression
- Balanced Logistic Regression
- Calibrated Linear SVM
- Regularized XGBoost
- Stacking Ensemble

Evaluation metrics include Average Precision, ROC-AUC, calibration, overfitting diagnostics and fraud detection within the top 5% investigation capacity.

### 5. Scientific Results

The calibrated linear SVM was selected using 1995 forward validation.

| Period | Average Precision | ROC-AUC | Frauds found in top 5% |
|---|---:|---:|---:|
| 1994 CV | 0.095 | 0.607 | 40 |
| 1995 validation | 0.099 | 0.648 | 29 / 260 |
| 1996 final test | 0.0449 | 0.4752 | 0 / 205 |

**Main finding: The selected model failed to generalize to 1996.**

The model is NOT DEPLOYABLE.

This finding highlights the importance of temporal validation, independent testing and responsible model governance.

### 6. Explainability and MLflow

FraudLens includes exploratory model-agnostic SHAP analysis using 16 training-period observations and 25 reference observations.

Seven MLflow runs were logged retrospectively to document aggregate metrics and experiment provenance.

SHAP results are illustrative and do not establish causality.

### 7. Financial Strategy Simulator

The project includes a simulator exploring hypothetical:

- Investigation budgets
- Investigation costs
- Review capacity
- Fraud detection rates
- Expected recoveries
- Net financial outcomes

**Financial simulation results are assumptions, not measured benefits of the selected SVM.**

### 8. Integrated Dashboard

The FastAPI dashboard includes:

- Executive Overview
- Model Comparison
- Temporal Reliability
- Strategy Simulator
- SHAP Explainability
- MLflow Experiment Summary
- Model Governance

The dashboard presents aggregate evidence and does not score new insurance claims.

### 9. Installation and Execution

Install dependencies from the project root:

    uv sync

Check the integrated dashboard:

    uv run python scripts/17_integrated_dashboard.py --check

Start the dashboard:

    uv run python scripts/17_integrated_dashboard.py

Open http://127.0.0.1:8002 in your browser.

Stop the server using Control+C.

### 10. Automated Quality Assurance

Nine automated checks were successfully completed in the original local research environment.

To execute the local quality gate:

    uv run python scripts/18_quality_gate.py --check

The full check requires excluded local artifacts and may not pass on a fresh GitHub clone.

### 11. Repository Structure

- scripts/: Machine learning pipeline and applications
- docs/: Research protocols, decisions and methodology
- reports/: Aggregate metrics and visualizations
- src/fraudlens/: Python package structure
- tests/: Testing documentation
- pyproject.toml: Project dependencies
- uv.lock: Dependency lockfile

### 12. Reproducibility and Limitations

The original dataset, serialized models, individual predictions and local MLflow database are excluded from the repository.

Full reproduction requires authorized access to the dataset and relevant local artifacts.

Potential feature leakage and scoring-time availability must be independently verified before any operational use.

The 1996 holdout must not be reused for model selection.

### 13. Conclusion

FraudLens demonstrates that responsible machine learning requires more than strong validation metrics.

Its primary contribution is a transparent evaluation of temporal reliability, including the documentation of an unsuccessful final test.

**Academic research prototype. Not intended for operational insurance fraud detection or automated claim decisions.**
