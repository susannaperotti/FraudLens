"""FraudLens — Phase 3: a conservative *provisional* leakage gate.

Run from repository root:
    uv run python scripts/03_leakage_gate.py

Only documents candidate input columns and unresolved assumptions.
It NEVER trains a model, alters the original dataset or approves a feature as safe.

Decision point: when the customer submits a claim, BEFORE investigation.
Without a data dictionary / process evidence, feature availability remains uncertain.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "carclaims.csv"
REGISTER = ROOT / "docs" / "feature_register.csv"
DOCS = ROOT / "docs"
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True, parents=True)

# Each entry: tentative category, reason / evidence needed before approval.
# PROVISIONAL means "plausible at claim submission", NOT confirmed to be safe.
DECISIONS = {
    "Month": ("PROVISIONAL", "Accident month; confirm it is present on first claim notice."),
    "WeekOfMonth": ("PROVISIONAL", "Accident week; first-notice metadata assumed."),
    "DayOfWeek": ("PROVISIONAL", "Accident day of week; first-notice metadata assumed."),
    "Make": ("PROVISIONAL", "Vehicle make should be recorded in policy/claim information."),
    "AccidentArea": ("PROVISIONAL", "Accident area may be self-reported on initial claim."),
    "DayOfWeekClaimed": ("PROVISIONAL", "Claim receipt weekday; investigate category '0' (one record)."),
    "MonthClaimed": ("PROVISIONAL", "Claim receipt month; investigate category '0' (one record)."),
    "WeekOfMonthClaimed": ("PROVISIONAL", "Claim receipt week; confirm timestamp meaning."),
    "Sex": ("SENSITIVE_REVIEW", "Demographic feature; review fairness, legal context and necessity before use."),
    "MaritalStatus": ("SENSITIVE_REVIEW", "Personal characteristic; consider excluding from scoring and using for audit."),
    "Age": ("SENSITIVE_REVIEW", "Age=0 coincides with 16–17 age band; review coding and fairness."),
    "Fault": ("QUARANTINE", "Fault determination may only be final after assessment/investigation."),
    "PolicyType": ("PROVISIONAL", "Existing insurance policy type; confirm effective date."),
    "VehicleCategory": ("PROVISIONAL", "Existing vehicle category; confirm available at policy enrollment."),
    "VehiclePrice": ("PROVISIONAL", "Vehicle value band; verify appraisal is not post-investigation."),
    "PolicyNumber": ("EXCLUDE", "Unique/sequential identifier; risk of memorization and temporal shortcut."),
    "RepNumber": ("QUARANTINE", "Assigned representative may be downstream of fraud-triage workflow."),
    "Deductible": ("PROVISIONAL", "Policy deductible should precede claim; confirm validity at claim date."),
    "DriverRating": ("QUARANTINE", "Meaning/timestamp unknown; possibly updated after claim."),
    "Days:Policy-Accident": ("PROVISIONAL", "Derivable from policy start and accident date at first notice."),
    "Days:Policy-Claim": ("PROVISIONAL", "Derivable from policy start and claim receipt date."),
    "PastNumberOfClaims": ("QUARANTINE", "Must be calculated as of claim date, not full future history."),
    "AgeOfVehicle": ("PROVISIONAL", "Vehicle age plausibly known from pre-claim records."),
    "AgeOfPolicyHolder": ("SENSITIVE_REVIEW", "Age band; coding anomaly and fairness concerns."),
    "PoliceReportFiled": ("QUARANTINE", "A police report may be added or verified during the investigation."),
    "WitnessPresent": ("QUARANTINE", "Witness evidence could be discovered after initial claim submission."),
    "AgentType": ("PROVISIONAL", "Agent type likely fixed by policy's sales/handling channel."),
    "NumberOfSuppliments": ("QUARANTINE", "Supplemental claim documents may accumulate AFTER filing."),
    "AddressChange-Claim": ("QUARANTINE", "Timing definition unclear; may include future address changes."),
    "NumberOfCars": ("PROVISIONAL", "Number insured vehicles may exist in policy record; check date."),
    "Year": ("EXCLUDE_PREDICTOR", "Reserve for time-based splitting/drift checks; avoid calendar shortcut."),
    "BasePolicy": ("PROVISIONAL", "Policy coverage base should be recorded before claim."),
}

frame = pd.read_csv(DATA)
register = pd.read_csv(REGISTER)
assert "FraudFound" in frame.columns, "Target column not found"
source_features = [c for c in frame.columns if c != "FraudFound"]
assert len(source_features) == 32 and set(source_features) == set(DECISIONS), "Update decision table: CSV schema differs"
assert set(source_features) == set(register.feature), "Feature register differs from raw dataset"

out = pd.DataFrame([
    {
        "feature": col,
        "proposed_status": DECISIONS[col][0],
        "rationale_or_evidence_needed": DECISIONS[col][1],
        "timing_evidence": "NOT_AVAILABLE",
        "manually_approved_for_model": "NO",
    }
    for col in source_features
])
path = DOCS / "03_feature_timing_decisions.csv"
out.to_csv(path, index=False)

counts = out.groupby("proposed_status", as_index=False).size().rename(columns={"size": "n_features"})
counts.to_csv(REPORTS / "03_leakage_gate_summary.csv", index=False)

with (DOCS / "03_scoring_contract.md").open("w", encoding="utf-8") as fh:
    fh.write("""# FraudLens — Provisional scoring contract

**Prediction moment:** first notice of claim, before any investigation begins.

**Output:** calibrated fraud-risk estimate and **human-review priority**, never an automatic fraud verdict.

**Target:** `FraudFound` (Yes = detected fraud in historical records).

**Availability warning:** No official feature dictionary or workflow timestamps are available; the `PROVISIONAL` category is an assumption, not proof that the feature is safe.

**Modeling gate:** exclude PolicyNumber; hold back all QUARANTINE and SENSITIVE_REVIEW fields until justified. Keep Year for split/drift diagnostics, not as a predictor. Do not train until a train/validation/test protocol is frozen and feature decisions signed off.

**Quality flags:** 320 records have Age=0 matching AgeOfPolicyHolder='16 to 17'; one record has DayOfWeekClaimed=0 and MonthClaimed=0. Do not recode blindly.

**Risk:** labelled detected fraud may reflect investigation selection bias. No observed claims amounts, real investigation costs or recoveries are provided; economics require explicit scenarios.

**Next approval steps:** establish provenance for each column, fix splitting strategy (likely 1994–95 development and 1996 locked evaluation if chronology is adequate), and perform all fitting inside cross-validation pipelines.
""")

print("\nFRAUDLENS | PHASE 3 — PROVISIONAL LEAKAGE GATE")
print("=" * 55)
print("Scoring moment: initial claim submission, BEFORE investigation")
print("\nProposed feature treatment (NOT final approval):")
print(counts.to_string(index=False))
print("\nExcluded from scoring: PolicyNumber")
print("Reserved for time split only: Year")
print("\nQuarantined features:")
print(", ".join(out.loc[out.proposed_status.eq("QUARANTINE"), "feature"]))
print("\nIMPORTANT: No feature has been approved based on temporal evidence.")
print("No model has been trained. No raw data has been modified.")
print("\nDocuments saved:")
print(f"- {path}")
print(f"- {DOCS / '03_scoring_contract.md'}")
print(f"- {REPORTS / '03_leakage_gate_summary.csv'}")
