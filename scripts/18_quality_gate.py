"""FraudLens Phase 18 — read-only quality gate and regression checks.

Place in FraudLens_Starter/scripts/ and run from its project root:

    uv run python scripts/18_quality_gate.py --check
    uv run python scripts/18_quality_gate.py --report

This does not load the raw dataset, row-level prediction files or a model for
scoring. It does NOT retrain, tune, recalibrate or rerun the locked 1996 test.
Only --report creates NEW Phase-18 audit documents; neither mode alters
previous model artifacts or experiment results.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
DOCS = ROOT / "docs"
REPORTS = ROOT / "reports"
MODEL = ROOT / "models" / "08_selected_1994_trained_model.joblib"
FROZEN = DOCS / "08_model_selection_freeze.json"
SIGNOFF = DOCS / "09_pretest_integrity.json"
COMPLETE = DOCS / "10_final_test_complete.json"
MLFLOW = DOCS / "16_mlflow_logging_receipt.json"
SHAP_META = DOCS / "15_explainability_metadata.json"
FEATURE_SETS = DOCS / "05_research_feature_sets.json"
TIMING = DOCS / "03_feature_timing_decisions.csv"
CSV_CV = REPORTS / "07_all_models_train_cv_comparison.csv"
CSV_VALID = REPORTS / "08_forward_validation_summary.csv"
CSV_TEST = REPORTS / "10_locked_final_test_metrics.csv"
CSV_SHAP = REPORTS / "15_train_only_shap_importance.csv"
REPORT_JSON = REPORTS / "18_quality_gate_results.json"
REPORT_MD = DOCS / "18_quality_gate_report.md"

# Only aggregate / frozen metadata may be OPENED. Original raw records,
# individual 1995/1996 predictions and SQLite are never opened.
READ_ONLY = [MODEL, FROZEN, SIGNOFF, COMPLETE, MLFLOW, SHAP_META,
             FEATURE_SETS, TIMING, CSV_CV, CSV_VALID, CSV_TEST, CSV_SHAP]
NO_OPEN = [ROOT / "data/raw/carclaims.csv",
           REPORTS / "10_locked_1996_predictions.csv",
           REPORTS / "08_validation_predictions.csv"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def json_file(path: Path) -> dict[str, Any]:
    result = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise ValueError(f"Not a JSON object: {path.name}")
    return result


def csv_file(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def load_module(name: str, path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path.relative_to(ROOT)}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {path.name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class FraudLensChecks(unittest.TestCase):
    """Each test reads only saved aggregate reports or hypothetical math."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.freeze = json_file(FROZEN)
        cls.signoff = json_file(SIGNOFF)
        cls.done = json_file(COMPLETE)
        cls.receipt = json_file(MLFLOW)
        cls.shap_meta = json_file(SHAP_META)
        cls.feature_sets = json_file(FEATURE_SETS)
        cls.cv = csv_file(CSV_CV)
        cls.validation = csv_file(CSV_VALID)
        cls.test = csv_file(CSV_TEST)
        cls.shap = csv_file(CSV_SHAP)
        cls.dashboard = load_module("fraudlens_qualitygate_phase17", SCRIPTS / "17_integrated_dashboard.py")

    def test_01_frozen_model_identity(self):
        self.assertEqual(self.freeze["model_name"], "svm_linear_calibrated")
        self.assertEqual(self.signoff["selected_model"], self.freeze["model_name"])
        self.assertEqual(sha256(MODEL), self.signoff["frozen_model_file_sha256"])
        self.assertEqual(self.freeze["model_fitted_on"], "1994 ONLY, no 1995 fit or refit")

    def test_02_split_and_feature_boundary(self):
        self.assertEqual(self.freeze["year_split"],
                         {"train": 1994, "validation": 1995, "locked_test": 1996})
        features = self.freeze["features"]
        self.assertEqual(len(features), 15)
        self.assertEqual(len(features), len(set(features)))
        self.assertEqual(features, self.feature_sets["feature_sets"]["core_early_claim_research"])
        self.assertFalse(set(features) & {"FraudFound", "PolicyNumber", "Year"})
        self.assertEqual(self.freeze["feature_timing_status"],
                         "PROVISIONAL__NOT_PRODUCTION_APPROVED")
        provisional = {r["feature"] for r in csv_file(TIMING)
                       if r.get("proposed_status") == "PROVISIONAL"}
        self.assertTrue(set(features) <= provisional)

    def test_03_model_comparison_and_one_1995_winner(self):
        self.assertEqual(len(self.cv), 6)
        self.assertEqual(len(self.validation), 6)
        self.assertEqual({r["model"] for r in self.cv},
                         {r["model"] for r in self.validation})
        winners = [r for r in self.validation
                   if r.get("selected", "").lower() == "true"]
        self.assertEqual(len(winners), 1)
        self.assertEqual(winners[0]["model"], self.freeze["model_name"])
        self.assertEqual(int(float(winners[0]["review_n"])), 260)
        self.assertEqual(int(float(winners[0]["frauds_top5pct"])), 29)

    def test_04_locked_1996_unchanged(self):
        self.assertEqual(self.done["state"], "FINAL_TEST_COMPLETE__NO_TUNING_OR_RERUN")
        self.assertEqual(len(self.test), 1)
        row = self.test[0]
        self.assertEqual(row["model"], self.freeze["model_name"])
        self.assertEqual((row["trained_on"], row["selected_on"], row["test_year"]),
                         ("1994", "1995", "1996"))
        self.assertEqual(int(float(row["n_test"])), 4083)
        self.assertEqual(int(float(row["review_n"])), 205)
        self.assertEqual(int(float(row["frauds_top5pct"])), 0)
        for metric in ("average_precision", "roc_auc", "brier_score", "frauds_top5pct"):
            self.assertTrue(math.isclose(float(row[metric]),
                                         float(self.done["metrics"][metric]),
                                         abs_tol=1e-10), metric)

    def test_05_mlflow_provenance_and_hashes(self):
        receipt = self.receipt
        self.assertEqual(receipt["status"], "RETROSPECTIVE_LOGGING_COMPLETE")
        self.assertEqual(receipt["selected_model"], self.freeze["model_name"])
        self.assertEqual(len(receipt["run_ids"]), 7)
        self.assertFalse(receipt["retraining_performed"])
        self.assertFalse(receipt["test_recomputed"])
        self.assertFalse(receipt["remote_upload_performed"])
        # Verify only the allowlisted frozen sources; never user-level rows.
        hashes = receipt["source_sha256"]
        for path in [MODEL, FROZEN, SIGNOFF, COMPLETE, CSV_CV, CSV_VALID, CSV_TEST, CSV_SHAP]:
            key = str(path.relative_to(ROOT))
            self.assertEqual(sha256(path), hashes[key], f"Changed source: {key}")

    def test_06_shap_is_train_only_exploration(self):
        meta = self.shap_meta
        self.assertEqual(meta["train_year"], 1994)
        self.assertEqual(meta["explained_n"], 16)
        self.assertEqual(meta["background_n"], 25)
        self.assertFalse(meta["test_1996_used"])
        self.assertFalse(meta["model_retrained"])
        self.assertFalse(meta["deployment_approved"])
        self.assertEqual(meta["model_sha256"], self.signoff["frozen_model_file_sha256"])
        self.assertEqual({r["feature"] for r in self.shap}, set(self.freeze["features"]))
        self.assertEqual(len(self.shap), 15)
        for row in self.shap:
            value = float(row["mean_abs_shap_probability"])
            self.assertTrue(math.isfinite(value) and value >= 0)

    def test_07_scenario_math_reference(self):
        sim = self.dashboard.p14.phase13
        result = sim.calculate(sim.ScenarioInput())
        self.assertEqual(result["evidence_status"], "HYPOTHETICAL_ONLY_NOT_VALIDATED")
        self.assertEqual(result["review_count"], 50)
        self.assertEqual(len(result["scenario_results"]), 3)
        for row, expected in zip(result["scenario_results"], [-2120, -680, 2200]):
            self.assertAlmostEqual(row["expected_net_value_eur"], expected, places=6)
            self.assertIn("HYPOTHETICAL", row["evidence_type"])
        self.assertAlmostEqual(result["break_even_hit_rate"], 100 / (0.8 * 0.6 * 2000))

    def test_08_budget_guardrails(self):
        sim = self.dashboard.p14.phase13
        constrained = sim.calculate(sim.ScenarioInput(budget_eur=1000))
        self.assertEqual(constrained["review_count"], 10)
        with self.assertRaises(ValueError):
            sim.calculate(sim.ScenarioInput(budget_eur=0))
        with self.assertRaises(Exception):
            sim.ScenarioInput(max_review_fraction=1.5)

    def test_09_dashboard_is_read_only_and_safe(self):
        data = self.dashboard.p14.load_reliability()
        ext = self.dashboard.load_extension()
        self.assertEqual(data["evidence_status"], "RESEARCH_ONLY_NOT_DEPLOYABLE")
        self.assertFalse(data["model_scoring_enabled"])
        self.assertEqual(data["test_1996"]["frauds_found"], 0)
        self.assertFalse(ext["deployment_approved"])
        self.assertTrue(ext["read_only"])
        self.assertEqual(ext["mlflow"]["logged_runs"], 7)
        self.assertEqual(self.dashboard.health()["scoring_enabled"], False)
        paths = {r.path for r in self.dashboard.app.routes}
        self.assertTrue({"/health", "/api/reliability", "/api/evidence", "/api/simulate"} <= paths)
        self.assertFalse(any("predict" in p or "score-claim" in p for p in paths))
        page = self.dashboard.PAGE.lower()
        self.assertIn("not deployable", page)
        self.assertIn("hypothetical", page)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true", help="Run read-only regression tests")
    g.add_argument("--report", action="store_true", help="Run tests and write NEW Phase-18 report")
    args = p.parse_args()
    missing = [str(path.relative_to(ROOT)) for path in READ_ONLY if not path.is_file()]
    if missing:
        print("QUALITY GATE BLOCKED — missing files:\n- " + "\n- ".join(missing))
        return 2

    original_hashes = {str(path.relative_to(ROOT)): sha256(path) for path in READ_ONLY}
    # Only metadata is consulted for protected individual-data files.
    protected_stats_before = {str(p.relative_to(ROOT)): (p.stat().st_size, p.stat().st_mtime_ns)
                              for p in NO_OPEN if p.exists()}
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(FraudLensChecks)
    results = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    print("\nFRAUDLENS | PHASE 18 — READ-ONLY QUALITY GATE")
    print("=" * 64)
    print(stream.getvalue())

    untouched = original_hashes == {str(path.relative_to(ROOT)): sha256(path) for path in READ_ONLY}
    protected_stats_after = {str(p.relative_to(ROOT)): (p.stat().st_size, p.stat().st_mtime_ns)
                             for p in NO_OPEN if p.exists()}
    untouched = untouched and protected_stats_before == protected_stats_after
    count = results.testsRun
    passed = count - len(results.failures) - len(results.errors) - len(results.skipped)
    success = results.wasSuccessful() and untouched
    print(f"Checks: {passed}/{count} passed | Frozen artifacts unchanged: {untouched}")
    print("No data preprocessing, training, model scoring or 1996 retest performed.")

    if args.report and success:
        report = {
            "phase": 18,
            "status": "QUALITY_GATE_PASSED__RESEARCH_ONLY",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "checks_total": count,
            "checks_passed": passed,
            "frozen_artifacts_unchanged": untouched,
            "model_status": "NOT_DEPLOYABLE",
            "dataset_access": "No raw dataset rows or row-level predictions read",
            "training_or_test_rerun": False,
            "protected_frozen_sha256": original_hashes,
        }
        REPORT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        REPORT_MD.write_text(
            "# FraudLens — Phase 18 Quality Gate\n\n"
            f"**Result:** {passed}/{count} automated checks passed.\n\n"
            "- Model: frozen SVM, trained on 1994, selected on 1995, tested once on 1996.\n"
            "- Final test: **0 frauds among 205 prioritized claims**; **NOT DEPLOYABLE**.\n"
            "- Validated: model integrity, splits/features, one-time test metrics, MLflow provenance, "
            "1994-only SHAP, scenario math, dashboard boundaries and read-only status.\n"
            "- No raw-data or row-level prediction files opened.\n"
            "- All source artifact hashes unchanged by the quality gate.\n"
            "- 15 source features remain **provisional** for operational timing.\n"
            "- Scenario outcomes are hypothetical, not demonstrated financial gains.\n"
            "- These checks test consistency and guardrails; they do NOT establish real-world "
            "model reliability or substitute for independent test data.\n",
            encoding="utf-8",
        )
        print("Saved NEW outputs: docs/18_quality_gate_report.md and reports/18_quality_gate_results.json")
    elif args.report:
        print("REPORT NOT WRITTEN because one or more checks failed.")
    else:
        print("Read-only check complete. No report written; use --report to save a new report.")
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
