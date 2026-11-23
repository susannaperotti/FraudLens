# FraudLens
## Intelligent Insurance Fraud Decision Platform

**Albert School | Applied Machine Learning**

**Status: Research prototype — NOT DEPLOYABLE**

### Course deliverables

| Requirement | Evidence |
|---|---|
| Describe the data, class imbalance and statistical uncertainty | [Training distributions and Wilson intervals](reports/04_train_fraud_by_month.csv) and [hypothesis tests](reports/04_train_feature_tests.csv) |
| Compare logistic regression, SVM, XGBoost and stacking under a common protocol | [1995 forward-validation results](reports/08_forward_validation_summary.csv) and [paired bootstrap comparison](docs/20_validation_diagnostics.md) |
| Use scikit-learn pipelines and make experiments reviewable | [CSV-to-results instructions](#9-installation-and-execution), [pipeline audit](docs/22_pipeline_audit.md) and [retrospective MLflow record](docs/16_mlflow_tracking_methodology.md) |
| Justify calibration, weak subgroups and the review rule | [1994 calibration comparison](docs/23_calibration_comparison.md), [1995 subgroup results](reports/20_validation_slices.csv) and [locked top-5% protocol](docs/09_final_test_protocol.md) |
| Explain and expose the selected pipeline | [Training-only SHAP analysis](docs/15_explainability_methodology.md) and [FastAPI demo](#9-installation-and-execution) |

The [locked 1996 test](docs/10_final_test_report.md) found zero recorded frauds
among the 205 highest-ranked claims. That result supports the decision to
keep FraudLens **NOT DEPLOYABLE**.

The [monthly label audit](reports/24_label_audit.csv) verifies that 194 of the
205 reviewed claims came from four months with very few recorded frauds. The
[classical model and PyTorch MLP follow-up](docs/25_classical_mlp.md) compares
revised candidates at the same review capacity and treats 1996 retrospectively.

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

The [1995 validation diagnostics](docs/20_validation_diagnostics.md) report paired
bootstrap intervals, score-bin calibration and subgroup performance at the
fixed 5% budget. The 1995 difference of five frauds between the SVM and XGBoost
was uncertain (paired 95% interval for XGBoost minus SVM: −20 to +5 frauds).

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

From the project root, use Python 3.13 and the locked environment. In the
Session 1 HTML, open **The mutualised project** and click **Download
carclaims.csv**. Save the unchanged file to `data/raw/carclaims.csv`. On a Mac,
if the file is in Downloads:

    mkdir -p data/raw
    cp ~/Downloads/carclaims.csv data/raw/carclaims.csv
    uv sync --locked --python 3.13
    uv run --locked python scripts/22_reproduce_training_validation.py

The script compares the five SVM CV folds and six forward-validation candidates
with the committed metrics. It uses 1994 for fitting and 1995 for validation.
Temporary models live in memory. The script does not need private prediction
files, the serialized model or the 1996 test results. See the
[pipeline audit](docs/22_pipeline_audit.md) for leakage findings, duplicate
checks, first-notice availability and Average Precision by fold.

Check the integrated dashboard:

    uv run python scripts/17_integrated_dashboard.py --check

Start the dashboard:

    uv run python scripts/17_integrated_dashboard.py

Open http://127.0.0.1:8002 in your browser.

Stop the server using Control+C.

For the separate FastAPI inference demo, place the original frozen model from
an authorized handoff at `models/08_selected_1994_trained_model.joblib` and run:

    uv run python scripts/21_inference_demo.py

Open `http://127.0.0.1:8003/docs` to try the two routes:

- `POST /demo/predict` scores the built-in synthetic example.
- `POST /demo/score` accepts a synthetic claim with all 15 fields. In Swagger
  UI, select **Try it out**, use or edit the example JSON and click **Execute**.
  The request schema uses the original CSV encodings, including the two
  `Days:Policy-*` keys. Missing, unknown or invalid fields return HTTP 422.

To run the original example from a Mac terminal:

    curl -X POST http://127.0.0.1:8003/demo/predict

Both routes return a model score from the frozen 1994 pipeline and
`NOT_DEPLOYABLE` status. The demo is for synthetic inputs only. The demo checks the artifact
fingerprint before loading and returns HTTP 503 if the local model is missing
or fails the fingerprint check.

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

Download the course dataset from the project section of the Session 1 HTML
and save it as `data/raw/carclaims.csv`. Full reproduction also requires
authorized access to the relevant local artifacts. The committed aggregate
reports can be reviewed directly from a fresh clone. See the
[reproducibility notes](docs/19_reproducibility_and_limits.md) for details.

The [initial feature register](docs/feature_register.csv) records the
original audit questions. The [feature timing decisions](docs/03_feature_timing_decisions.csv)
and [research feature policy](docs/05_research_feature_policy.md) document the
later exclusions and provisional assumptions at first notice of loss.
Potential feature leakage and scoring-time availability must be independently
verified before any operational use.

The 1996 holdout must not be reused for model selection.

### 13. Conclusion

FraudLens demonstrates that responsible machine learning requires more than strong validation metrics.

Its primary contribution is a transparent evaluation of temporal reliability, including the documentation of an unsuccessful final test.

**Academic research prototype. Not intended for operational insurance fraud detection or automated claim decisions.**
