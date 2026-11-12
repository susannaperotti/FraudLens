"""FraudLens | Phase 10 — exactly ONE frozen holdout evaluation (1996).

From project root, FIRST run:
    uv run python scripts/10_locked_final_test.py --preflight

Only after reviewing the preflight output, run ONCE:
    uv run python scripts/10_locked_final_test.py --run-final

No fit, refit, threshold calibration, model comparison, parameter selection,
feature selection or scoring-policy optimization is performed in this script.
The 1996 target is read only AFTER the frozen model generates test scores.

If a run fails after starting, STOP and investigate the failure. Never delete
10_final_test_started.json or repeat the test merely to improve results.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
REPORTS = ROOT / "reports"
RAW = ROOT / "data" / "raw" / "carclaims.csv"
FREEZE_FILE = DOCS / "08_model_selection_freeze.json"
SIGNOFF_FILE = DOCS / "09_pretest_integrity.json"
FEATURE_SETS_FILE = DOCS / "05_research_feature_sets.json"
VALIDATION_FILE = REPORTS / "08_forward_validation_summary.csv"
TIMING_FILE = DOCS / "03_feature_timing_decisions.csv"
STARTED_FILE = DOCS / "10_final_test_started.json"
COMPLETE_FILE = DOCS / "10_final_test_complete.json"
METRICS_FILE = REPORTS / "10_locked_final_test_metrics.csv"
PREDICTIONS_FILE = REPORTS / "10_locked_1996_predictions.csv"
REPORT_FILE = DOCS / "10_final_test_report.md"
EXPECTED_MODEL = "svm_linear_calibrated"
EXPECTED_1996_ROWS = 4083
EXPECTED_REVIEW = 205
REVIEW_FRACTION = 0.05


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise RuntimeError("FINAL TEST STOP: " + reason)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1_048_576), b""):
            h.update(part)
    return h.hexdigest()


def read_json(path: Path) -> dict:
    require(path.is_file(), f"Required file missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def preflight() -> tuple[dict, dict, Path]:
    """Read only metadata, hashes, timing table; NO raw dataset or labels."""
    require(not any(p.exists() for p in (
        STARTED_FILE, COMPLETE_FILE, METRICS_FILE, PREDICTIONS_FILE, REPORT_FILE
    )), "Phase 10 already started or has outputs. NEVER rerun final test.")
    freeze = read_json(FREEZE_FILE)
    signoff = read_json(SIGNOFF_FILE)
    feature_set = read_json(FEATURE_SETS_FILE)
    require(freeze.get("phase") == 8 and
            freeze.get("state") == "MODEL_SELECTED_ON_1995_ONCE__1996_TEST_LOCKED",
            "Phase 8 freeze missing/changed")
    require(signoff.get("phase") == 9 and
            signoff.get("state") == "PRETEST_SIGNOFF__DO_NOT_RUN_TEST_UNTIL_READY",
            "Phase 9 sign-off missing/changed")
    require(freeze.get("model_name") == signoff.get("selected_model") == EXPECTED_MODEL,
            "Different frozen model")
    require(freeze.get("model_fitted_on") == "1994 ONLY, no 1995 fit or refit" and
            signoff.get("model_fit_data") == "1994 only", "Fit provenance changed")
    require(freeze.get("year_split") == {
        "train": 1994, "validation": 1995, "locked_test": 1996
    }, "Year split was altered")
    require(tuple(signoff.get(k) for k in (
        "training_year", "validation_year", "locked_test_year"
    )) == (1994, 1995, 1996), "Sign-off year split does not match")
    require(freeze.get("review_capacity_fraction") == REVIEW_FRACTION and
            signoff.get("threshold_policy") ==
            "Rank by frozen model score; investigate top ceil(0.05 * n_test). No threshold tuning.",
            "Frozen top-5% policy was changed")
    require(signoff.get("expected_test_size") == EXPECTED_1996_ROWS and
            signoff.get("expected_test_top5pct_n") == EXPECTED_REVIEW,
            "Expected test dimensions changed")
    require(freeze.get("feature_timing_status") == "PROVISIONAL__NOT_PRODUCTION_APPROVED" and
            signoff.get("research_only") is True,
            "Research-only feature status changed")
    features = freeze.get("features", [])
    require(len(features) == len(set(features)) == 15 and
            features == signoff.get("features") ==
            feature_set.get("feature_sets", {}).get("core_early_claim_research"),
            "Frozen 15-feature list changed")
    require(not (set(features) & {"PolicyNumber", "Year", "FraudFound"}),
            "Forbidden predictor detected")
    require(freeze.get("data_sha256") == signoff.get("frozen_dataset_fingerprint") ==
            feature_set.get("raw_csv_sha256"), "Dataset metadata changed")
    require(sha256(FREEZE_FILE) == signoff.get("phase8_selection_file_sha256"),
            "Phase 8 freeze content changed")
    require(sha256(FEATURE_SETS_FILE) == signoff.get("phase5_feature_sets_sha256"),
            "Phase 5 feature sets changed")
    require(VALIDATION_FILE.is_file() and
            sha256(VALIDATION_FILE) == signoff.get("phase8_summary_file_sha256"),
            "Frozen 1995 validation report changed")
    require(TIMING_FILE.is_file(), "Feature-timing table is missing")
    with TIMING_FILE.open(newline="", encoding="utf-8") as file:
        timing_records = list(csv.DictReader(file))
    provisional = {record.get("feature") for record in timing_records
                   if record.get("proposed_status") == "PROVISIONAL"}
    require(set(features).issubset(provisional),
            "A predictor is no longer classified as PROVISIONAL")
    model_path = ROOT / freeze.get("serialized_model", "")
    require(model_path == ROOT / "models" / "08_selected_1994_trained_model.joblib" and
            model_path.is_file(), "Selected 1994-trained model not found")
    require(sha256(model_path) == signoff.get("frozen_model_file_sha256"),
            "Frozen model hash mismatch: STOP")
    require(RAW.is_file(), "Raw CSV missing")  # File existence only: no data read.
    return freeze, signoff, model_path


def run_final(freeze: dict, signoff: dict, model_path: Path) -> None:
    # Import dependencies BEFORE locking the one-shot test.
    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

    # File fingerprint reads bytes, not target values. Data still unused for fit/tuning.
    require(sha256(RAW) == freeze["data_sha256"], "Raw data fingerprint mismatch")
    model = joblib.load(model_path)  # Locally produced and SHA-verified artifact only.
    require(hasattr(model, "predict_proba"), "Frozen model has no predict_proba")
    expected_features = freeze["features"]
    if hasattr(model, "feature_names_in_"):
        require(list(model.feature_names_in_) == expected_features,
                "Model was fitted using a different feature list/order")
    if hasattr(model, "classes_"):
        require(list(model.classes_) == [0, 1], "Unexpected class labels in model")

    # Atomic marker created BEFORE any 1996 row is read. Cannot silently rerun.
    marker = {
        "phase": 10,
        "state": "FINAL_TEST_STARTED__NO_RERUN",
        "started_at_utc": utcnow(),
        "model": EXPECTED_MODEL,
        "model_sha256": sha256(model_path),
        "raw_data_sha256": freeze["data_sha256"],
        "test_year": 1996,
        "top_fraction": REVIEW_FRACTION,
    }
    DOCS.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(STARTED_FILE), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "w", encoding="utf-8") as file:
        json.dump(marker, file, indent=2)
        file.write("\n")

    # Read ONLY 15 features + Year here. The 1996 labels are NOT read at scoring time.
    predictors = pd.read_csv(RAW, usecols=["Year", *expected_features])
    test_mask = predictors["Year"].eq(1996)
    X_test = predictors.loc[test_mask, expected_features].copy().reset_index(drop=True)
    require(len(X_test) == EXPECTED_1996_ROWS, "Unexpected number of 1996 examples")
    probability = np.asarray(model.predict_proba(X_test)[:, 1], dtype=float)
    require(len(probability) == EXPECTED_1996_ROWS and np.isfinite(probability).all(),
            "Model returned invalid probabilities")
    require(((probability >= 0) & (probability <= 1)).all(),
            "Scores outside [0,1]")
    require(float(np.ptp(probability)) > 1e-12,
            "All scores tied; top-5% ranking is not meaningful")
    review_n = math.ceil(REVIEW_FRACTION * len(probability))
    require(review_n == EXPECTED_REVIEW, "Top-5% review count unexpectedly changed")
    # Stable deterministic tie-break by original order; uses NO labels.
    ranked_indices = np.argsort(-probability, kind="stable")
    review_indices = ranked_indices[:review_n]

    # Labels are first opened AFTER frozen scores and ranking are determined.
    outcomes = pd.read_csv(RAW, usecols=["Year", "FraudFound"])
    labels = outcomes.loc[outcomes["Year"].eq(1996), "FraudFound"].reset_index(drop=True)
    require(len(labels) == len(probability) and labels.isin(["Yes", "No"]).all(),
            "Unexpected 1996 label data")
    require(sha256(RAW) == freeze["data_sha256"],
            "Raw CSV was modified during scoring")
    y = labels.eq("Yes").astype(int).to_numpy()
    total_frauds = int(y.sum())
    require(0 < total_frauds < len(y), "Cannot evaluate single-class test set")

    hits = int(y[review_indices].sum())
    precision = float(hits / review_n)
    recall = float(hits / total_frauds)
    prevalence = float(y.mean())
    metrics = {
        "model": EXPECTED_MODEL,
        "trained_on": 1994,
        "selected_on": 1995,
        "test_year": 1996,
        "n_test": int(len(y)),
        "frauds_test": total_frauds,
        "prevalence_test": prevalence,
        "review_fraction": REVIEW_FRACTION,
        "review_n": review_n,
        "frauds_top5pct": hits,
        "precision_top5pct": precision,
        "recall_top5pct": recall,
        "lift_top5pct": precision / prevalence,
        "average_precision": float(average_precision_score(y, probability)),
        "roc_auc": float(roc_auc_score(y, probability)),
        "brier_score": float(brier_score_loss(y, probability)),
        "missed_frauds_outside_top5pct": total_frauds - hits,
        "false_alarms_in_top5pct": review_n - hits,
    }

    REPORTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([metrics]).to_csv(METRICS_FILE, index=False)
    # Retain row-level data for auditable descriptive analysis only.
    ranked = np.empty(len(y), dtype=int)
    ranked[ranked_indices] = np.arange(1, len(y) + 1)
    pd.DataFrame({
        "row_index_within_1996": np.arange(len(y)),
        "risk_score_frozen_model": probability,
        "rank_high_to_low": ranked,
        "in_frozen_top5pct": ranked <= review_n,
        "recorded_fraud_label": y,
    }).to_csv(PREDICTIONS_FILE, index=False)
    completion = {
        **marker,
        "state": "FINAL_TEST_COMPLETE__NO_TUNING_OR_RERUN",
        "completed_at_utc": utcnow(),
        "metrics": metrics,
        "limitations": [
            "Recorded fraud labels may depend on historical investigation practices.",
            "The dataset's 1996 aggregate fraud rate was seen in the initial dataset audit;"
            " no 1996 outcomes were used for model fit, selection, or threshold tuning.",
            "All 15 feature availability assumptions remain unverified for production.",
            "A single fixed 5% selection capacity is not an optimized economic threshold.",
        ],
    }
    COMPLETE_FILE.write_text(json.dumps(completion, indent=2) + "\n", encoding="utf-8")
    REPORT_FILE.write_text(
        "# FraudLens — Phase 10: Independent Final Test (1996)\n\n"
        "**This is the one locked final-test result.** Never retune and replace it.\n\n"
        "- Model: `svm_linear_calibrated`, fitted only on 1994.\n"
        "- Selection: one 1995 comparison.\n"
        "- Evaluation: 1996, fixed top-5% capacity (205 claims).\n\n"
        "## Metrics\n\n"
        + "\n".join(f"- **{key}:** {value:.6f}" if isinstance(value, float)
                    else f"- **{key}:** {value}"
                    for key, value in metrics.items())
        + "\n\n## Important caveats\n\n"
        "- Recorded fraud is not necessarily all actual fraud.\n"
        "- The aggregate 1996 fraud rate appeared in Phase 1; model fitting, selection,"
        " and threshold policy did not use the 1996 labels.\n"
        "- All predictors remain PROVISIONAL, pending proof of availability at claim submission.\n"
        "- No financial gains can be established without cost/recovery assumptions.\n"
        "- Further analysis on 1996 is descriptive only, not a new model-selection process.\n",
        encoding="utf-8",
    )
    print("\nFRAUDLENS | PHASE 10 — LOCKED FINAL TEST COMPLETE")
    print("=" * 68)
    print("Frozen model: svm_linear_calibrated | trained 1994 | chosen 1995 | tested 1996")
    print(f"1996: {len(y):,} claims | recorded fraud labels: {total_frauds} ({prevalence:.2%})")
    print(f"Top 5%: {review_n} investigations | recorded frauds found: {hits}")
    print(f"Precision@5%: {precision:.2%} | Recall@5%: {recall:.2%} | Lift@5%: {precision/prevalence:.2f}x")
    print(f"AP: {metrics['average_precision']:.4f} | ROC-AUC: {metrics['roc_auc']:.4f} | Brier: {metrics['brier_score']:.4f}")
    print("\nFrozen test reports:")
    for path in (METRICS_FILE, PREDICTIONS_FILE, COMPLETE_FILE, REPORT_FILE):
        print("-", path)
    print("\nDO NOT rerun or tune against the 1996 test outcomes.")
    print("NEXT: interpret this locked result, then develop the business simulator and API separately.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--preflight", action="store_true",
                       help="check freeze/hashes without reading ANY raw data or test labels")
    group.add_argument("--run-final", action="store_true",
                       help="perform the ONE immutable 1996 final test")
    args = parser.parse_args()
    freeze, signoff, model_path = preflight()
    if args.preflight:
        print("\nFRAUDLENS | PHASE 10 — PRE-FLIGHT PASSED")
        print("=" * 68)
        print("Frozen model:", freeze["model_name"], "(fit on 1994 only)")
        print("1995 winner and 15 features unchanged; model SHA-256 matches sign-off.")
        print("1996 dataset rows and labels NOT READ. No fit/predict performed.")
        print("Prepared for a one-time final test with top-5% review capacity (205).")
        print("To proceed, run exactly once with --run-final.")
        return
    run_final(freeze, signoff, model_path)


if __name__ == "__main__":
    main()
