# FraudLens — MLflow evidence tracking (Phase 16)

This is a **retrospective** local registration of experiments executed in Phases 6–15. MLflow was NOT used to track the original fitting in real time.

- 1994: training and 5-fold cross-validation.
- 1995: one forward-validation model comparison.
- 1996: one locked independent final test (do not repeat or tune).
- Selected model: `svm_linear_calibrated`, trained on 1994 only.
- Test result: zero frauds found among the top 205 / 4,083 claims.
- Feature availability not verified; model NOT DEPLOYABLE.
- SHAP explanations use 1994 only, 16 training cases; not causal.
- Business scenarios are assumptions, not evidence of model performance.
- Tracking backend is a local SQLite database `mlflow.db`; no external MLflow server is contacted.
- Raw CSV, individual predictions and serialized model are NOT logged as artifacts.
- Model settings and train-time environment were not independently reconstructed; this is an evidence index, not an exact real-time experiment replay.
