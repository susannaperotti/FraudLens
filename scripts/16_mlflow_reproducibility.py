"""FraudLens Phase 16 — retrospective MLflow registration of FROZEN results.

From the FraudLens_Starter project directory:
    uv add mlflow
    uv run python scripts/16_mlflow_reproducibility.py --check
    uv run python scripts/16_mlflow_reproducibility.py --run

This is a one-time local metadata import, NOT rerunning an experiment.
It does not load carclaims.csv, row-level predictions, or the joblib model; it
never trains, scores, tunes, or selects a model. It logs ONLY prior aggregate
results. It does not claim that MLflow was used during original training.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
REPORTS = ROOT / "reports"
MODEL = ROOT / "models" / "08_selected_1994_trained_model.joblib"
FREEZE = DOCS / "08_model_selection_freeze.json"
SIGNOFF = DOCS / "09_pretest_integrity.json"
COMPLETE = DOCS / "10_final_test_complete.json"
RECEIPT = DOCS / "16_mlflow_logging_receipt.json"
NOTE = DOCS / "16_mlflow_tracking_methodology.md"
EXPERIMENT = "FraudLens | Frozen retrospective evidence"

AGGREGATES = {
    "cv": REPORTS / "07_all_models_train_cv_comparison.csv",
    "validation": REPORTS / "08_forward_validation_summary.csv",
    "test": REPORTS / "10_locked_final_test_metrics.csv",
    "overfit": REPORTS / "07_overfit_diagnostics.csv",
    "shap": REPORTS / "15_train_only_shap_importance.csv",
}


def require(ok: bool, message: str) -> None:
    if not ok:
        raise RuntimeError("INTEGRITY CHECK FAILED: " + message)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def number(value: object) -> float | None:
    try:
        n = float(value)  # type: ignore[arg-type]
        return n if math.isfinite(n) else None
    except (ValueError, TypeError):
        return None


def metric_dict(row: dict[str, str], prefix: str) -> dict[str, float]:
    # Only scalar aggregate metrics; never outcomes or row-level predictions.
    keys = (
        "average_precision", "roc_auc", "brier_score", "review_n",
        "frauds_top5pct", "precision_top5pct", "recall_top5pct",
        "lift_top5pct", "ap_generalization_gap", "roc_auc_generalization_gap",
    )
    return {f"{prefix}_{key}": n for key in keys
            if (n := number(row.get(key))) is not None}


def verify() -> dict:
    for path in [FREEZE, SIGNOFF, COMPLETE, MODEL, *AGGREGATES.values()]:
        require(path.is_file(), f"Missing: {path.relative_to(ROOT)}")
    if RECEIPT.exists():
        raise RuntimeError(
            "Phase 16 was already logged. Open docs/16_mlflow_logging_receipt.json; "
            "do not create duplicated MLflow runs."
        )

    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    signoff = json.loads(SIGNOFF.read_text(encoding="utf-8"))
    done = json.loads(COMPLETE.read_text(encoding="utf-8"))
    require(done.get("state") == "FINAL_TEST_COMPLETE__NO_TUNING_OR_RERUN",
            "The locked 1996 test has not been completed as expected")
    selected = freeze.get("model_name")
    require(selected == "svm_linear_calibrated", "Unexpected frozen model")
    require(selected == signoff.get("selected_model"), "Selected model changed after sign-off")
    require(signoff.get("frozen_model_file_sha256") == digest(MODEL),
            "Frozen joblib artifact hash changed")
    require(len(freeze.get("features", [])) == 15, "Unexpected feature count")
    require(freeze.get("feature_timing_status") ==
            "PROVISIONAL__NOT_PRODUCTION_APPROVED", "Feature governance state changed")

    cv = read_csv(AGGREGATES["cv"])
    val = read_csv(AGGREGATES["validation"])
    final = read_csv(AGGREGATES["test"])
    overfit = read_csv(AGGREGATES["overfit"])
    require(len(cv) == len(val) == 6, "Expected six historical candidate models")
    require(len(final) == 1, "Expected ONE locked test result")
    cv_by = {r["model"]: r for r in cv}
    val_by = {r["model"]: r for r in val}
    overfit_by = {r["model"]: r for r in overfit}
    require(len(cv_by) == len(val_by) == 6 and set(cv_by) == set(val_by),
            "Inconsistent or duplicate models in CV/validation reports")
    chosen = [r["model"] for r in val if r.get("selected", "").lower() == "true"]
    require(chosen == [selected], "Frozen 1995 model choice differs from report")
    test = final[0]
    require(test["model"] == selected, "Test model differs from frozen model")
    require(str(test.get("test_year")) == "1996", "Unexpected final test year")
    require(str(test.get("trained_on")) == "1994", "Unexpected training year")
    require(str(test.get("selected_on")) == "1995", "Unexpected validation year")
    require(number(test.get("review_fraction")) == 0.05, "Review capacity changed")
    require(number(test.get("frauds_top5pct")) == 0, "Unexpected frozen test outcome")
    completion_metrics = done.get("metrics", {})
    for name in ("average_precision", "roc_auc", "brier_score", "frauds_top5pct"):
        a, b = number(test.get(name)), number(completion_metrics.get(name))
        require(a is not None and b is not None and math.isclose(a, b, abs_tol=1e-10),
                f"Test CSV differs from frozen completion manifest: {name}")
    return {
        "freeze": freeze, "selected": selected, "cv_by": cv_by,
        "val_by": val_by, "overfit_by": overfit_by, "test": test,
        "source_hashes": {str(path.relative_to(ROOT)): digest(path)
                          for path in [FREEZE, SIGNOFF, COMPLETE, MODEL, *AGGREGATES.values()]},
    }


def run_logging(state: dict) -> None:
    try:
        import mlflow
    except ImportError as exc:
        raise RuntimeError("MLflow is missing. Run: uv add mlflow") from exc

    # Ignore local tracking storage in Git, without changing any training output.
    ignore_file = ROOT / ".gitignore"
    existing_ignore = ignore_file.read_text(encoding="utf-8") if ignore_file.exists() else ""
    add_patterns = [p for p in ("mlflow.db", "mlflow.db-*", "mlartifacts/")
                    if p not in existing_ignore.splitlines()]
    if add_patterns:
        with ignore_file.open("a", encoding="utf-8") as fp:
            fp.write(("\n" if existing_ignore and not existing_ignore.endswith("\n") else "")
                     + "\n".join(add_patterns) + "\n")

    # Force LOCAL SQLite storage, never a user's preconfigured remote tracking URI.
    tracking_uri = "sqlite:///" + (ROOT / "mlflow.db").as_posix()
    mlflow.set_tracking_uri(tracking_uri)
    (ROOT / "mlartifacts").mkdir(exist_ok=True)
    experiment = mlflow.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        experiment_id = mlflow.create_experiment(
            EXPERIMENT, artifact_location=(ROOT / "mlartifacts").as_uri()
        )
    else:
        experiment_id = experiment.experiment_id

    common_tags = {
        "dataset_provenance": "original_course_carclaims_1994_to_1996",
        "research_status": "RESEARCH_ONLY_NOT_DEPLOYABLE",
        "logging_mode": "RETROSPECTIVE_IMPORT_NOT_ORIGINAL_TRAINING_RUN",
        "test_policy": "ONE_LOCKED_1996_TEST_ALREADY_COMPLETE_DO_NOT_TUNE",
        "feature_availability": "PROVISIONAL_UNVERIFIED",
    }
    result_ids: dict[str, str] = {}
    for model in sorted(state["cv_by"]):
        with mlflow.start_run(experiment_id=experiment_id,
                              run_name=f"historical_{model}") as run:
            mlflow.set_tags({**common_tags,
                             "candidate_model": model,
                             "selected_on_1995": str(model == state["selected"]).lower()})
            mlflow.log_params({"train_year": "1994", "validation_year": "1995",
                               "feature_set": "core_early_claim_research",
                               "feature_count": "15", "review_capacity": "0.05"})
            metrics = {
                **metric_dict(state["cv_by"][model], "cv_1994"),
                **metric_dict(state["val_by"][model], "validation_1995"),
            }
            if model in state["overfit_by"]:
                metrics.update(metric_dict(state["overfit_by"][model], "train_cv_1994"))
            if model == state["selected"]:
                metrics.update(metric_dict(state["test"], "locked_test_1996"))
            require(bool(metrics), f"No numeric metrics for {model}")
            mlflow.log_metrics(metrics)
            result_ids[model] = run.info.run_id
            print(f"  Logged {model} ({len(metrics)} aggregate metrics)")

    with mlflow.start_run(experiment_id=experiment_id,
                          run_name="evidence_and_governance") as run:
        mlflow.set_tags({**common_tags, "run_role": "read_only_evidence_index"})
        mlflow.log_params({"chosen_model": state["selected"],
                           "selection_rule": "top_5_percent_on_1995",
                           "final_test_status": "COMPLETE_AND_LOCKED",
                           "reporting_years": "1994_CV_1995_validation_1996_test"})
        for path in [*AGGREGATES.values(), FREEZE, SIGNOFF, COMPLETE,
                     DOCS / "15_explainability_methodology.md"]:
            if path.is_file():
                # All paths are aggregate tables or governance documents;
                # NEVER upload raw data, row-level predictions or a joblib model.
                mlflow.log_artifact(str(path), artifact_path="frozen_evidence")
        result_ids["evidence_and_governance"] = run.info.run_id

    # Record provenance after all MLflow runs complete successfully.
    NOTE.write_text(
        "# FraudLens — MLflow evidence tracking (Phase 16)\n\n"
        "This is a **retrospective** local registration of experiments executed "
        "in Phases 6–15. MLflow was NOT used to track the original fitting in real time.\n\n"
        "- 1994: training and 5-fold cross-validation.\n"
        "- 1995: one forward-validation model comparison.\n"
        "- 1996: one locked independent final test (do not repeat or tune).\n"
        "- Selected model: `svm_linear_calibrated`, trained on 1994 only.\n"
        "- Test result: zero frauds found among the top 205 / 4,083 claims.\n"
        "- Feature availability not verified; model NOT DEPLOYABLE.\n"
        "- SHAP explanations use 1994 only, 16 training cases; not causal.\n"
        "- Business scenarios are assumptions, not evidence of model performance.\n"
        "- Tracking backend is a local SQLite database `mlflow.db`; "
        "no external MLflow server is contacted.\n"
        "- Raw CSV, individual predictions and serialized model are NOT logged as artifacts.\n"
        "- Model settings and train-time environment were not independently reconstructed; "
        "this is an evidence index, not an exact real-time experiment replay.\n",
        encoding="utf-8",
    )
    receipt = {
        "phase": 16, "status": "RETROSPECTIVE_LOGGING_COMPLETE",
        "experiment": EXPERIMENT, "tracking_uri": tracking_uri,
        "selected_model": state["selected"], "source_sha256": state["source_hashes"],
        "run_ids": result_ids,
        "retraining_performed": False, "test_recomputed": False,
        "remote_upload_performed": False,
    }
    RECEIPT.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"\nLogged {len(result_ids)} local MLflow runs.")
    print("Saved docs/16_mlflow_logging_receipt.json and docs/16_mlflow_tracking_methodology.md")
    print("No model training, scoring, raw-data read, or 1996 test rerun occurred.")
    print("Launch UI from project root: uv run mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="verify frozen aggregate files only")
    group.add_argument("--run", action="store_true", help="register frozen evidence in local MLflow")
    args = parser.parse_args()
    state = verify()
    print("\nFRAUDLENS | PHASE 16 — FROZEN EVIDENCE INTEGRITY")
    print("=" * 64)
    print("Six models (1994 CV, 1995 validation) checked; one selected 1996 test checked.")
    print("Frozen model SHA-256 and test metrics verified.")
    print("Original dataset, row-level scores, and trained model NOT loaded.")
    if args.check:
        print("CHECK PASSED. No MLflow store opened and nothing was written.")
    else:
        run_logging(state)


if __name__ == "__main__":
    main()
