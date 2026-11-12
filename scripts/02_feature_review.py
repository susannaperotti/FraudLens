"""FraudLens — Phase 2: feature quality and temporal-availability review.

Run from project root:
    uv run python scripts/02_feature_review.py

This script DOES NOT fit models, transform the raw dataset, select features
using target values, or change the feature register's manual decisions.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "carclaims.csv"
REGISTER = ROOT / "docs" / "feature_register.csv"
OUT = ROOT / "reports"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RAW)
reg = pd.read_csv(REGISTER).fillna("")
features = [c for c in df.columns if c != "FraudFound"]
assert set(reg["feature"]) == set(features), "Feature register and raw CSV do not match"
assert reg["feature"].is_unique, "Duplicate rows in feature register"

# Observed data characteristics: descriptive only, no label-based selection.
profile = pd.DataFrame([
    {
        "feature": col,
        "data_type": str(df[col].dtype),
        "unique_values": int(df[col].nunique(dropna=True)),
        "null_values": int(df[col].isna().sum()),
        "most_common_value": str(df[col].value_counts(dropna=False).index[0]),
        "most_common_share": round(float(df[col].value_counts(dropna=False).iloc[0] / len(df)), 4),
    }
    for col in features
])
review = reg.merge(profile, on="feature", how="left", validate="one_to_one")
review.to_csv(OUT / "02_feature_review.csv", index=False)

zero_age = df["Age"].eq(0)
minor_band = df["AgeOfPolicyHolder"].eq("16 to 17")
claim_day_zero = df["DayOfWeekClaimed"].astype(str).eq("0")
claim_month_zero = df["MonthClaimed"].astype(str).eq("0")
checks = pd.DataFrame([
    {"check": "Age equals zero", "count": int(zero_age.sum()), "action": "Investigate encoding; do not automatically impute"},
    {"check": "AgeOfPolicyHolder is 16 to 17", "count": int(minor_band.sum()), "action": "Compare with Age=0"},
    {"check": "Age=0 AND age band 16 to 17", "count": int((zero_age & minor_band).sum()), "action": "Exact co-occurrence is a coding clue, not proof of meaning"},
    {"check": "DayOfWeekClaimed is 0", "count": int(claim_day_zero.sum()), "action": "Treat as suspicious category, investigate"},
    {"check": "MonthClaimed is 0", "count": int(claim_month_zero.sum()), "action": "Treat as suspicious category, investigate"},
    {"check": "Both claim day and month are 0", "count": int((claim_day_zero & claim_month_zero).sum()), "action": "Check same anomalous record"},
    {"check": "Unique PolicyNumber", "count": int(df["PolicyNumber"].nunique()), "action": "Exclude raw identifier from prediction"},
])
checks.to_csv(OUT / "02_quality_checks.csv", index=False)

print("\nFRAUDLENS | PHASE 2 — FEATURE REVIEW")
print("=" * 52)
print(f"Features in register: {len(reg)} / {len(features)}")
print(f"Pending feature decisions: {reg['decision'].eq('PENDING').sum()}")
print("\nSUSPICIOUS ENCODINGS")
print(checks[["check", "count"]].to_string(index=False))
print("\nHIGH-PRIORITY TIMING / LEAKAGE QUESTIONS")
for name in ["PolicyNumber", "Fault", "NumberOfSuppliments", "PoliceReportFiled", "RepNumber", "PastNumberOfClaims"]:
    row = reg.loc[reg.feature.eq(name)].iloc[0]
    print(f"- {name}: {row.initial_status} — {row.reason_or_verification}")
print("\nFiles saved:")
print(f"- {OUT / '02_feature_review.csv'}")
print(f"- {OUT / '02_quality_checks.csv'}")
print("\nNEXT: Document the feature availability assumptions. Do NOT train a model yet.")
