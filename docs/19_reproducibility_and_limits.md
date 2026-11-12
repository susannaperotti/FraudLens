# FraudLens — Reproducibility and limitations

## Environment

Install Python and `uv`; from the project root run `uv sync` with `pyproject.toml` and `uv.lock` under version control. Python 3.13 was used during the original project. On Apple Silicon, XGBoost may require `brew install libomp`.

## Data and artifacts

The course-provided `carclaims.csv` and the frozen trained `.joblib` are intentionally excluded from public GitHub commits by default. They must be supplied via a permitted, separate mechanism for a complete reproduction. Aggregate CSV/JSON reports and dashboard code can be shared if reviewed. This is **not** a fully self-contained reproduction without those artifacts.

- 1994: training and out-of-fold CV (model fitting, preprocessing within folds).
- 1995: one-time forward validation and model selection.
- 1996: one-time locked holdout, **not** to be repeated or tuned against.
- Selected model: calibrated linear SVM; **0 fraud labels found among 205 highest-scored claims** in the frozen 1996 test; ROC-AUC ~0.475. **NOT DEPLOYABLE**.
- Feature timing remains **provisional**: no production availability approval. Interpretability SHAP used just 16 training-year cases and is exploratory.
- MLflow contains **seven retrospectively imported runs**, not original live-tracked training.
- The business simulator uses **assumptions**, not proven financial return or evidence of model effectiveness.

## Safe commands (on the original working directory containing local artifacts)

```bash
uv sync
uv run python scripts/18_quality_gate.py --check
uv run python scripts/17_integrated_dashboard.py --check
uv run python scripts/17_integrated_dashboard.py
```

Open http://127.0.0.1:8002; stop server with Control+C. The dashboard reads aggregate reports rather than scoring new claims. Do **not** rerun `scripts/10_locked_final_test.py --run-final`.

## Governance

Document potential post-investigation fields (`Fault`, `NumberOfSuppliments`, and others), class imbalance, historically limited coverage (1994–96), and external-validity limitations. No automated accusation, denial or investigation decision should rely on the prototype.
