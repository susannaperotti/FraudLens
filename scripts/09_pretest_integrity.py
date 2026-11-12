"""FraudLens Phase 9 — pre-test sign-off; NEVER accesses 1996 test rows/labels.

Run from the FraudLens_Starter root:
    uv run python scripts/09_pretest_integrity.py

Checks the existing Phase 8 freeze and the selected 1994-trained model.
Does not train, predict, tune, read raw carclaims.csv, or open any 1996 data.
It records a reproducible protocol for the ONE final test, but does NOT run it.
"""
from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"
FREEZE = DOCS / "08_model_selection_freeze.json"
FEATURE_SETS = DOCS / "05_research_feature_sets.json"
SPLIT = DOCS / "04_split_metadata.json"
TIMING = DOCS / "03_feature_timing_decisions.csv"
SUMMARY = REPORTS / "08_forward_validation_summary.csv"
OUT_JSON = DOCS / "09_pretest_integrity.json"
OUT_MD = DOCS / "09_final_test_protocol.md"
EXPECTED_MODEL = "svm_linear_calibrated"
EXPECTED_STATE = "MODEL_SELECTED_ON_1995_ONCE__1996_TEST_LOCKED"
REVIEW_FRACTION = 0.05


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError("PRE-TEST STOP: " + message)


def read_json(path: Path) -> dict:
    require(path.is_file(), f"Missing required file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    print("\nFRAUDLENS | PHASE 9 — PRE-TEST INTEGRITY CHECK")
    print("=" * 66)
    print("No training, scoring, raw-data access, or 1996 test inspection.\n")

    f = read_json(FREEZE)
    feat = read_json(FEATURE_SETS)
    split = read_json(SPLIT)
    require(f.get("phase") == 8 and f.get("state") == EXPECTED_STATE,
            "Phase 8 selection is not properly frozen")
    require(f.get("model_name") == EXPECTED_MODEL,
            "The selected model differs from the declared Phase 8 outcome")
    require(f.get("model_fitted_on") == "1994 ONLY, no 1995 fit or refit",
            "Unexpected fit provenance in frozen metadata")
    require(f.get("year_split") == {"train": 1994, "validation": 1995, "locked_test": 1996},
            "Year split mismatch")
    require(tuple(split.get(k) for k in ("train_year", "validation_year", "locked_test_year"))
            == (1994, 1995, 1996), "Phase 4 split mismatch")
    require(f.get("data_sha256") == feat.get("raw_csv_sha256") == split.get("raw_csv_sha256"),
            "Dataset fingerprint mismatch in frozen documents")
    require(f.get("review_capacity_fraction") == REVIEW_FRACTION,
            "Review capacity was changed after selection")
    require(f.get("feature_timing_status") == "PROVISIONAL__NOT_PRODUCTION_APPROVED",
            "Feature timing status has changed unexpectedly")

    expected_features = feat["feature_sets"]["core_early_claim_research"]
    actual_features = f.get("features", [])
    require(actual_features == expected_features and len(actual_features) == 15,
            "Frozen feature list does not equal the original 15-feature baseline")
    require(len(actual_features) == len(set(actual_features)), "Duplicate feature in freeze")
    require(not (set(actual_features) & {"PolicyNumber", "Year", "FraudFound"}),
            "Forbidden feature is present")

    require(TIMING.is_file(), "Feature timing decisions file is missing")
    with TIMING.open(newline="", encoding="utf-8") as fh:
        records = list(csv.DictReader(fh))
    provisional = {r["feature"] for r in records
                   if r.get("proposed_status") == "PROVISIONAL"}
    require(set(actual_features).issubset(provisional),
            "Feature set contains a non-provisional feature")

    require(SUMMARY.is_file(), "1995 summary file is missing")
    with SUMMARY.open(newline="", encoding="utf-8") as fh:
        summary = list(csv.DictReader(fh))
    winners = [r for r in summary if r.get("selected", "").strip().lower() == "true"]
    require(len(winners) == 1 and winners[0]["model"] == EXPECTED_MODEL,
            "1995 saved winner does not match frozen model")
    require(int(float(winners[0]["review_n"])) == 260,
            "1995 5% review capacity has been changed")

    rel_model = f.get("serialized_model", "")
    require(rel_model == "models/08_selected_1994_trained_model.joblib",
            "Unexpected model artifact location")
    model_path = ROOT / rel_model
    require(model_path.is_file() and model_path.stat().st_size > 0,
            "Frozen 1994-trained model artifact missing/empty")
    require(not OUT_JSON.exists() and not OUT_MD.exists(),
            "Phase 9 already produced a sign-off. Do not overwrite without explicit review")

    # Do NOT open the raw CSV, 1995 row-level predictions or any 1996 file.
    record = {
        "phase": 9,
        "state": "PRETEST_SIGNOFF__DO_NOT_RUN_TEST_UNTIL_READY",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "selected_model": f["model_name"],
        "training_year": 1994,
        "validation_year": 1995,
        "locked_test_year": 1996,
        "model_fit_data": "1994 only",
        "threshold_policy": "Rank by frozen model score; investigate top ceil(0.05 * n_test). No threshold tuning.",
        "selection_metric": f["selection_rule"],
        "features": actual_features,
        "scoring_moment": "First notice of loss, before investigation (research assumption)",
        "expected_test_size": 4083,
        "expected_test_top5pct_n": 205,
        "planned_test_metrics": [
            "Average Precision", "ROC AUC", "Brier score", "precision@top5%",
            "recall@top5%", "frauds@top5%", "lift@top5%",
        ],
        "frozen_dataset_fingerprint": f["data_sha256"],
        "frozen_model_file_sha256": file_sha256(model_path),
        "phase8_selection_file_sha256": file_sha256(FREEZE),
        "phase8_summary_file_sha256": file_sha256(SUMMARY),
        "phase5_feature_sets_sha256": file_sha256(FEATURE_SETS),
        "research_only": True,
        "important_limitations": [
            "1995 was used to choose among six candidate models; report selection optimism.",
            "Historical labels indicate recorded/detected fraud, not all actual fraud.",
            "Year is only an imperfect temporal proxy; no verified claim timestamps.",
            "All 15 feature availability assumptions are provisional, not production-certified.",
            "One 1996 test evaluation only; do not select or retune after viewing it.",
            "Calibration and numeric probabilities require explicit checking before business use.",
            "Any economic optimization requires separately stated cost and recovery assumptions.",
        ],
    }
    OUT_JSON.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    OUT_MD.write_text(
        "# FraudLens — Locked Final-Test Protocol (Phase 9)\n\n"
        "**Status:** Pre-test sign-off for a research-only model. The 1996 test has NOT been evaluated.\n\n"
        "## Locked decision\n\n"
        "- Model: `svm_linear_calibrated`, artifact saved after training on **1994 only**.\n"
        "- Selection: one comparison on **1995**, fixed top-5% investigation-capacity rule.\n"
        "- Final test: **1996 (4,083 claims)**, held out from model fit and model selection.\n"
        "- Inputs: exactly the 15 features frozen in `08_model_selection_freeze.json`.\n"
        "- Ranking: predict risk scores, investigate the top `ceil(0.05 * 4,083) = 205` claims.\n"
        "- No additional tuning, refitting, calibration or feature engineering before the final test.\n\n"
        "## Metrics to report on the single final test\n\n"
        "Average Precision, ROC-AUC, Brier score, precision/recall/fraud count/lift at the top 5%. "
        "Show base rate and avoid claiming causal or financial effects from classification metrics.\n\n"
        "## Research limitations and safeguards\n\n"
        "- Feature availability at claim submission has **not** been verified by an official data dictionary.\n"
        "- Year-only splits approximate time; we lack true event timestamps.\n"
        "- Selecting among six models with 1995 can still produce model-selection optimism.\n"
        "- Investigations may affect which frauds appear in recorded labels.\n"
        "- The selected model's calibration and workflow cost assumptions are not production-validated.\n"
        "- Any additional modeling after the final test must be labeled **exploratory** and cannot replace the locked result.\n\n"
        "## Integrity hashes\n\n"
        f"- Frozen model SHA-256: `{record['frozen_model_file_sha256']}`\n"
        f"- Phase-8 selection metadata SHA-256: `{record['phase8_selection_file_sha256']}`\n\n"
        "**Next step:** review the signed-off protocol and only then run a dedicated, one-shot "
        "Phase 10 script on the 1996 test set.\n",
        encoding="utf-8",
    )

    print(f"Selected model: {f['model_name']} (trained 1994 ONLY)")
    print("1995 selection: verified frozen metadata; not recomputed")
    print("Review capacity: 5% (260 in 1995; planned 205 in 1996)")
    print("Feature set: 15 PROVISIONAL; no production timing approval")
    print("1996 labels or data: NOT READ. Model: NOT refitted or scored.")
    print("Model artifact SHA-256:", record["frozen_model_file_sha256"][:20] + "…")
    print("\nSaved:")
    print("-", OUT_JSON)
    print("-", OUT_MD)
    print("\nNEXT: Review sign-off. ONE final 1996 test is the following phase.")


if __name__ == "__main__":
    main()
