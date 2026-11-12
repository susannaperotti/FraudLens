"""Non-modeling dataset audit. Run from repository root: uv run python scripts/01_audit.py"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "carclaims.csv"
OUT = ROOT / "reports"
OUT.mkdir(exist_ok=True)

df = pd.read_csv(RAW)
assert df.shape[1] == 33, f"Unexpected number of columns: {df.shape[1]}"
assert set(df["FraudFound"].dropna().unique()) == {"Yes", "No"}, "Unexpected target values"

y = df["FraudFound"].eq("Yes")
summary = pd.DataFrame([
    {"metric": "rows", "value": len(df)},
    {"metric": "columns", "value": len(df.columns)},
    {"metric": "fraud_count", "value": int(y.sum())},
    {"metric": "fraud_rate", "value": round(float(y.mean()), 6)},
    {"metric": "null_cells", "value": int(df.isna().sum().sum())},
    {"metric": "duplicate_rows", "value": int(df.duplicated().sum())},
    {"metric": "zero_age_rows", "value": int((df["Age"] == 0).sum())},
    {"metric": "distinct_policy_numbers", "value": int(df["PolicyNumber"].nunique())},
])
summary.to_csv(OUT / "audit_summary.csv", index=False)

features = []
for column in df.columns:
    s = df[column]
    features.append({
        "feature": column,
        "dtype": str(s.dtype),
        "missing": int(s.isna().sum()),
        "n_unique": int(s.nunique(dropna=True)),
        "top_values": "; ".join(f"{str(k)} ({v})" for k, v in s.astype(str).value_counts().head(3).items()),
    })
pd.DataFrame(features).to_csv(OUT / "feature_profile.csv", index=False)

by_year = (
    df.assign(fraud_flag=y.astype(int))
    .groupby("Year", as_index=False)
    .agg(claims=("fraud_flag", "size"), frauds=("fraud_flag", "sum"))
)
by_year["fraud_rate"] = (by_year["frauds"] / by_year["claims"]).round(5)
by_year.to_csv(OUT / "fraud_by_year.csv", index=False)

print("\nFRAUDLENS | DATA AUDIT\n" + "=" * 42)
print(summary.to_string(index=False))
print("\nFRAUD RATE BY YEAR\n" + by_year.to_string(index=False))
print("\nPotential encoded missing/invalid values:")
for name in ["Age", "DayOfWeekClaimed", "MonthClaimed", "Days:Policy-Claim"]:
    print(f"\n{name}:\n{df[name].value_counts(dropna=False).head(15).to_string()}")
print(f"\nReports saved in {OUT}")
print("NEXT: Review docs/feature_register.csv. Do not train a model yet.")
