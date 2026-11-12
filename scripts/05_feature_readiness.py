"""FraudLens | Phase 5: model-readiness review (NO model training).

Reviews structural redundancy, train-only seasonality, and conservative feature
sets for later, explicitly provisional research experiments. Does NOT read the
1995 or 1996 labels for analysis, or approve any feature for deployment.

Run from project root:
    uv run python scripts/05_feature_readiness.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "carclaims.csv"
DECISIONS = ROOT / "docs" / "03_feature_timing_decisions.csv"
META = ROOT / "docs" / "04_split_metadata.json"
DOCS = ROOT / "docs"
REPORTS = ROOT / "reports"


def main() -> None:
    for path in (RAW, DECISIONS, META):
        if not path.exists():
            raise FileNotFoundError(f"Required input missing: {path}")

    DOCS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    raw_hash = hashlib.sha256(RAW.read_bytes()).hexdigest()
    meta = json.loads(META.read_text(encoding="utf-8"))
    if meta.get("raw_csv_sha256") != raw_hash:
        raise RuntimeError("Raw dataset fingerprint changed since Phase 4: STOP and investigate")
    if (meta.get("train_year"), meta.get("validation_year"), meta.get("locked_test_year")) != (1994, 1995, 1996):
        raise RuntimeError("Phase 4 split metadata changed unexpectedly")

    df = pd.read_csv(RAW)
    features = pd.read_csv(DECISIONS, keep_default_na=False)
    expected_statuses = {"PROVISIONAL", "QUARANTINE", "SENSITIVE_REVIEW", "EXCLUDE", "EXCLUDE_PREDICTOR"}
    if not set(features["proposed_status"]).issubset(expected_statuses):
        raise RuntimeError("Unexpected feature statuses: review governance document")
    if set(features["feature"]) != set(df.columns) - {"FraudFound"}:
        raise RuntimeError("Feature register no longer matches dataset")
    if (features["manually_approved_for_model"].astype(str).str.upper() != "NO").any():
        raise RuntimeError("Manual approvals detected: this script assumes all features are unapproved")

    # Only the historical 1994 training records are used for label-aware review.
    train = df.loc[df["Year"].eq(1994)].copy()
    if len(train) != 6142:
        raise RuntimeError("Unexpected training row count")
    y = train["FraudFound"].eq("Yes")

    allowed = features.loc[features["proposed_status"].eq("PROVISIONAL"), "feature"].tolist()
    if len(allowed) != 18:
        raise RuntimeError(f"Expected 18 provisional features, got {len(allowed)}")

    # Semantic consistency check, based on 1994 ONLY. PolicyType embeds BasePolicy
    # but is not perfectly consistent with VehicleCategory. Do not "fix" it.
    policy_parts = train["PolicyType"].astype(str).str.split(" - ", n=1, expand=True)
    category_match = train["VehicleCategory"].astype(str).eq(policy_parts[0])
    coverage_match = train["BasePolicy"].astype(str).eq(policy_parts[1])
    category_match_rate = float(category_match.mean())
    coverage_match_rate = float(coverage_match.mean())
    mismatches = (train.loc[~category_match, ["PolicyType", "VehicleCategory", "BasePolicy"]]
                  .value_counts().rename("n_training_rows").reset_index())
    mismatches.to_csv(REPORTS / "05_policytype_disagreements.csv", index=False)
    train_pair_count = int(train[["VehicleCategory", "BasePolicy"]].drop_duplicates().shape[0])
    redundancy = pd.DataFrame([
        {"check": "PolicyType coverage component matches BasePolicy", "training_records": len(train),
         "result": coverage_match_rate,
         "interpretation": "Coverage duplicated if match=1.0; not independent information"},
        {"check": "PolicyType vehicle component matches VehicleCategory", "training_records": len(train),
         "result": category_match_rate,
         "interpretation": "Disagreement needs documentation; no automatic recoding or assumed corruption"},
        {"check": "Training rows with vehicle-component disagreement", "training_records": len(train),
         "result": int((~category_match).sum()),
         "interpretation": "Audit definition/provenance of PolicyType and VehicleCategory"},
        {"check": "Distinct (VehicleCategory, BasePolicy) combinations", "training_records": len(train),
         "result": train_pair_count,
         "interpretation": "Use separate feature-set experiments without mixing interpretations"},
        {"check": "Age=0 and AgeOfPolicyHolder='16 to 17'", "training_records": len(train),
         "result": int((train["Age"].eq(0) & train["AgeOfPolicyHolder"].eq("16 to 17")).sum()),
         "interpretation": "Possible special coding; sensitive age features excluded from baseline"},
    ])
    redundancy.to_csv(REPORTS / "05_redundancy_checks.csv", index=False)

    # Train-only monthly patterns. This is a diagnostic, not a proof of leakage.
    ordered_months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    month_rows = []
    for month in ordered_months:
        mask = train["Month"].eq(month)
        n = int(mask.sum())
        positives = int(y.loc[mask].sum())
        month_rows.append({"month": month, "training_claims": n, "positive_labels": positives,
                           "detected_fraud_rate": positives / n if n else None})
    months = pd.DataFrame(month_rows)
    months.to_csv(REPORTS / "05_month_sensitivity_review.csv", index=False)

    # Conservative base and counterfactual sets, all RESEARCH ONLY.
    core = [x for x in allowed if x not in {"Month", "PolicyType", "AgentType"}]
    sets = {
        "core_early_claim_research": core,
        "sensitivity_add_accident_month": core + ["Month"],
        "sensitivity_add_agent_type": core + ["AgentType"],
        "alternative_combined_policytype": [x for x in core if x not in {"VehicleCategory", "BasePolicy"}] + ["PolicyType"],
        "diagnostic_all_18_provisional": allowed,
    }
    for name, cols in sets.items():
        bad = set(cols) - set(allowed)
        if bad or "PolicyNumber" in cols or "Year" in cols or "FraudFound" in cols:
            raise RuntimeError(f"Forbidden feature in {name}: {bad}")

    policy = {
        "phase": "05_feature_readiness",
        "raw_csv_sha256": raw_hash,
        "scoring_moment": "First notice of loss, before investigation",
        "status": "RESEARCH_ONLY_ASSUMPTIONS_NOT_VALIDATED_PRODUCTION_FEATURES",
        "train_year": 1994,
        "validation_year": 1995,
        "locked_test_year": 1996,
        "feature_sets": sets,
        "mandatory_exclusions": features.loc[~features["proposed_status"].eq("PROVISIONAL"), "feature"].tolist(),
        "notes": [
            "No official data dictionary/field timestamps; even PROVISIONAL features remain unapproved.",
            "Month is omitted from the core baseline due to unusually strong train-only seasonal differences; assess as sensitivity only.",
            "PolicyType repeats BasePolicy but its vehicle-category component disagrees with VehicleCategory in some records; do not auto-correct.",
            "AgentType may be a workflow artifact and is withheld from the core baseline until provenance is established.",
            "Quarantined and sensitive personal variables excluded from all five feature sets.",
            "1995/1996 target labels were not accessed for these diagnostics.",
            "Model preprocessing must occur within train-only cross-validation folds.",
            "Selection, thresholds and calibration must be fixed before the single final 1996 test evaluation.",
        ],
    }
    (DOCS / "05_research_feature_sets.json").write_text(json.dumps(policy, indent=2), encoding="utf-8")
    short = features[["feature", "proposed_status", "rationale_or_evidence_needed", "timing_evidence"]].copy()
    short["research_core"] = short["feature"].isin(core)
    short["research_sensitivity"] = short["feature"].isin(set(allowed) - set(core))
    short["production_approved"] = False
    short.to_csv(REPORTS / "05_feature_readiness.csv", index=False)

    narrative = f"""# FraudLens — Phase 5 research feature policy

**Status:** research-only assumptions; no production feature is approved. No model trained by Phase 5.

## Time boundary
Predict at first notice of loss, before investigation. The study has no official feature dictionary or reliable per-field timestamps: leakage remains possible even among provisional fields. Data refer to detected fraud (`FraudFound`), not all fraud.

## Immutable split
Training 1994; validation 1995; locked test 1996. Year is an *approximate* time proxy; exact claim-receipt chronology has not been verified. This script accesses target labels only on 1994 training records. Training label rate is not a deployment estimate.

## Preliminary core experiment ({len(core)} features)
{', '.join('`'+x+'`' for x in core)}

Excluded from the core: `Month` (possible unstable seasonality), `PolicyType` (coverage redundancy plus vehicle-type mismatch), `AgentType` (operational availability uncertainty). Alternatives are stored in `docs/05_research_feature_sets.json` and must be compared by the same train-only CV and 1995 validation protocol.

## Findings from 1994 only
- `PolicyType` coverage segment matches `BasePolicy`: {coverage_match_rate:.1%} of training records.
- Its vehicle segment matches `VehicleCategory`: {category_match_rate:.1%}; {int((~category_match).sum()):,} training rows disagree. See `reports/05_policytype_disagreements.csv`. This is an **unresolved semantic/data-quality issue**, not evidence of corruption or leakage by itself.
- 1994 August positive-label rate: {months.loc[months['month'].eq('Aug'), 'detected_fraud_rate'].iloc[0]:.2%}; October: {months.loc[months['month'].eq('Oct'), 'detected_fraud_rate'].iloc[0]:.2%}. This is **not proof of leakage**; requires stability testing without peeking at 1996 labels.
- Age coded as zero and age band 16–17: {int((train['Age'].eq(0) & train['AgeOfPolicyHolder'].eq('16 to 17')).sum())} training records; no automatic correction.

## Mandatory next gates
1. Run a DummyClassifier and a regularized LogisticRegression inside sklearn preprocessing pipelines on **1994 only** with train-only cross-validation.
2. Evaluate shortlisted models once on 1995; evaluate performance, probability calibration and threshold/capacity trade-offs. Do not choose features after inspecting 1996 labels.
3. Later compare the course-required SVM, XGBoost and stacking under the identical data/feature protocol; log experiments in MLflow.
4. Keep all high-risk/quarantined and sensitive columns out of the primary experiments. Use SHAP and slice monitoring with appropriate safeguards later.
5. Ensure validation re-use is clearly documented; freeze the final process before running the 1996 holdout **once**.

This document proposes research experiments, not a final certification that features were available at first notice.
"""
    (DOCS / "05_research_feature_policy.md").write_text(narrative, encoding="utf-8")

    print("\nFRAUDLENS | PHASE 5 — MODEL-READINESS REVIEW (NO TRAINING)")
    print("=" * 67)
    print(f"Dataset fingerprint verified: {raw_hash[:16]}…")
    print("Target-aware analysis: 1994 ONLY | Validation 1995 LOCKED for selection | Test 1996 LOCKED")
    print(f"PolicyType coverage matches BasePolicy: {coverage_match_rate:.1%}")
    print(f"PolicyType vehicle segment matches VehicleCategory: {category_match_rate:.1%} ({int((~category_match).sum())} discrepancies)")
    print(f"Train 1994: Month August fraud label rate {months.loc[months.month.eq('Aug'),'detected_fraud_rate'].iloc[0]:.2%}; October {months.loc[months.month.eq('Oct'),'detected_fraud_rate'].iloc[0]:.2%}")
    print(f"Core research baseline: {len(core)} provisional features")
    print(f"Research feature sets proposed: {len(sets)}")
    print("Excluded from all sets: policy ID, year, 8 quarantined, 4 sensitive features")
    print("Production feature approvals: 0 | Trained models: 0")
    print("\nSaved:")
    for name in ("docs/05_research_feature_sets.json", "docs/05_research_feature_policy.md",
                 "reports/05_redundancy_checks.csv", "reports/05_policytype_disagreements.csv", "reports/05_month_sensitivity_review.csv", "reports/05_feature_readiness.csv"):
        print("-", ROOT / name)
    print("\nNEXT: Implement DummyClassifier + LogisticRegression pipelines with train-only CV.")


if __name__ == "__main__":
    main()
