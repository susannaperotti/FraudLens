"""FraudLens | Phase 4: freeze a validation protocol and run TRAIN-ONLY EDA.

From the project root:
    uv add matplotlib scipy
    uv run python scripts/04_validation_and_eda.py

Design guardrails:
- The 1996 cohort is a locked holdout: never inspect or report its outcomes here.
- The 1995 cohort is reserved for forward validation: no outcome analysis here.
- Outcome-conditioned EDA runs ONLY on the 1994 training cohort.
- No model training, preprocessing fitting, target encoding, or feature approval.
- Year is a coarse chronology proxy, not a verified claim-notice timestamp.
"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "carclaims.csv"
FEATURE_DECISIONS = ROOT / "docs" / "03_feature_timing_decisions.csv"
DOCS = ROOT / "docs"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
SPLITS = ROOT / "data" / "splits"
for folder in (DOCS, REPORTS, FIGURES, SPLITS):
    folder.mkdir(parents=True, exist_ok=True)

TRAIN_YEAR = 1994
VALIDATION_YEAR = 1995
LOCKED_TEST_YEAR = 1996
FRAUD_COLUMN = "FraudFound"


def wilson_interval(successes: int, n: int, z: float = 1.959963984540054):
    """Wilson binomial interval for observed positive-label rate (not causal)."""
    if n == 0:
        return (float("nan"), float("nan"))
    phat = successes / n
    d = 1 + z * z / n
    center = (phat + z * z / (2 * n)) / d
    half = z / d * np.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n))
    return (float(center - half), float(center + half))


def bh_adjust(p_values: list[float]) -> list[float]:
    """Benjamini-Hochberg FDR adjusted p-values; only valid tests included."""
    if not p_values:
        return []
    ps = np.array(p_values, dtype=float)
    order = np.argsort(ps)
    sorted_p = ps[order]
    n = len(ps)
    adjusted = np.minimum.accumulate((sorted_p * n / np.arange(1, n + 1))[::-1])[::-1]
    result = np.zeros(n, dtype=float)
    result[order] = np.clip(adjusted, 0, 1)
    return result.tolist()


def main() -> None:
    print("\nFRAUDLENS | PHASE 4 — VALIDATION PROTOCOL + TRAIN-ONLY EDA")
    print("=" * 64)

    raw_sha = sha256(RAW.read_bytes()).hexdigest()
    df = pd.read_csv(RAW)
    decisions = pd.read_csv(FEATURE_DECISIONS)
    if FRAUD_COLUMN not in df or "Year" not in df:
        raise ValueError("Expected FraudFound and Year columns; inspect original data")
    if set(df["Year"].dropna().astype(int).unique()) != {
        TRAIN_YEAR, VALIDATION_YEAR, LOCKED_TEST_YEAR
    }:
        raise ValueError("Years differ from expected 1994, 1995, 1996: inspect data before splitting")
    if df["Year"].isna().any() or df[FRAUD_COLUMN].isna().any():
        raise ValueError("Missing Year or target: must resolve before freezing split")
    if not df[FRAUD_COLUMN].isin(["Yes", "No"]).all():
        raise ValueError("Unexpected target labels")
    if len(df) != 15420 or df["PolicyNumber"].nunique(dropna=False) != len(df):
        raise ValueError("Dataset size or PolicyNumber uniqueness changed")

    feature_cols = set(df.columns) - {FRAUD_COLUMN}
    if set(decisions["feature"]) != feature_cols or len(decisions) != len(feature_cols):
        raise ValueError("Feature timing decisions do not match the raw dataset")
    if any(decisions["manually_approved_for_model"].astype(str).str.upper() != "NO"):
        raise ValueError("This phase expects unapproved features; review manual decisions")

    partition = df["Year"].map(
        {TRAIN_YEAR: "train", VALIDATION_YEAR: "validation", LOCKED_TEST_YEAR: "locked_test"}
    )
    manifest = pd.DataFrame(
        {"csv_row_number": np.arange(2, len(df) + 2), "year_bucket": df["Year"], "split": partition}
    )
    manifest_path = SPLITS / "04_split_manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    split_info = (
        manifest.groupby(["split", "year_bucket"], observed=True)
        .size()
        .rename("row_count")
        .reset_index()
    )
    split_info.to_csv(REPORTS / "04_split_counts.csv", index=False)

    # CRITICAL: target-aware stats below use 1994 only. No 1995/1996 labels are summarized.
    train = df.loc[partition.eq("train")].copy()
    y = train[FRAUD_COLUMN].eq("Yes")
    n_train, positives = len(train), int(y.sum())
    lo, hi = wilson_interval(positives, n_train)
    pd.DataFrame(
        [{
            "year": TRAIN_YEAR,
            "train_rows": n_train,
            "positive_labels": positives,
            "positive_rate": positives / n_train,
            "positive_rate_CI95_low": lo,
            "positive_rate_CI95_high": hi,
        }]
    ).to_csv(REPORTS / "04_train_label_summary.csv", index=False)

    flags = {
        "Age_equals_zero": int(train["Age"].eq(0).sum()),
        "DayOfWeekClaimed_encoded_zero": int(train["DayOfWeekClaimed"].astype(str).eq("0").sum()),
        "MonthClaimed_encoded_zero": int(train["MonthClaimed"].astype(str).eq("0").sum()),
    }
    pd.DataFrame([{"check": k, "train_count": v} for k, v in flags.items()]).to_csv(
        REPORTS / "04_train_quality_flags.csv", index=False
    )

    provisional_features = decisions.loc[
        decisions["proposed_status"].eq("PROVISIONAL"), "feature"
    ].tolist()
    results = []
    group_rates = []
    for col in provisional_features:
        labels = train[col].astype("string").fillna("<missing>")
        contingency = pd.crosstab(labels, y).reindex(columns=[False, True], fill_value=0)
        if contingency.shape[0] < 2:
            results.append({"feature": col, "levels": contingency.shape[0], "min_expected_cell": np.nan,
                            "p_value": np.nan, "FDR_q_value": np.nan, "cramers_v": np.nan,
                            "test_status": "SKIPPED_CONSTANT"})
            continue
        chi2, p, _dof, expected = chi2_contingency(contingency, correction=False)
        # Classical chi-square approximation is unreliable with very sparse expected counts.
        sufficiently_dense = bool((expected >= 5).all())
        n = contingency.to_numpy().sum()
        effect = float(np.sqrt(chi2 / (n * (min(contingency.shape) - 1))))
        results.append({
            "feature": col,
            "levels": contingency.shape[0],
            "min_expected_cell": float(expected.min()),
            "p_value": float(p) if sufficiently_dense else np.nan,
            "FDR_q_value": np.nan,
            "cramers_v": effect,
            "test_status": "CHI_SQUARE_VALID" if sufficiently_dense else "DESCRIPTIVE_ONLY_SPARSE",
        })
        for category, counts in contingency.iterrows():
            c = int(counts.sum())
            k = int(counts[True])
            ll, hh = wilson_interval(k, c)
            group_rates.append({"feature": col, "category": str(category), "n": c,
                                "positive_labels": k, "positive_rate": k / c if c else np.nan,
                                "CI95_low": ll, "CI95_high": hh})

    tests = pd.DataFrame(results)
    usable = tests["p_value"].notna()
    tests.loc[usable, "FDR_q_value"] = bh_adjust(tests.loc[usable, "p_value"].tolist())
    tests = tests.sort_values(["FDR_q_value", "cramers_v"], ascending=[True, False], na_position="last")
    tests.to_csv(REPORTS / "04_train_feature_tests.csv", index=False)
    pd.DataFrame(group_rates).to_csv(REPORTS / "04_train_category_rates.csv", index=False)

    # Chart 1 — training positive-label imbalance.
    fig, ax = plt.subplots(figsize=(7, 4.5))
    labels = ["Not detected as fraud", "Detected fraud"]
    counts = [n_train - positives, positives]
    bars = ax.bar(labels, counts)
    for bar, val in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, val + n_train*.006,
                f"{val:,} ({val/n_train:.1%})", ha="center", fontsize=10)
    ax.set_ylim(0, max(counts)*1.13)
    ax.set_ylabel("Claims in 1994 training cohort")
    ax.set_title("FraudLens | Training label imbalance")
    fig.tight_layout()
    fig.savefig(FIGURES / "04_train_label_balance.png", dpi=160)
    plt.close(fig)

    # Chart 2 — accident month positive rates, descriptive, training only.
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    monthly = []
    for month in months:
        sub = train.loc[train["Month"].eq(month)]
        n = len(sub)
        frauds = int(sub[FRAUD_COLUMN].eq("Yes").sum())
        low, high = wilson_interval(frauds, n)
        monthly.append((month, n, frauds, frauds/n if n else np.nan, low, high))
    mon_df = pd.DataFrame(monthly, columns=["month", "n", "positive_labels", "rate", "ci_low", "ci_high"])
    mon_df.to_csv(REPORTS / "04_train_fraud_by_month.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 4.3))
    yy = mon_df["rate"].to_numpy()
    ax.errorbar(np.arange(12), yy*100,
                yerr=np.vstack([(yy-mon_df["ci_low"].to_numpy())*100,
                                (mon_df["ci_high"].to_numpy()-yy)*100]),
                fmt="o-", capsize=3)
    ax.set_xticks(np.arange(12), months)
    ax.set_ylabel("Detected-fraud label rate (%)")
    ax.set_title("1994 training data only | Month-level rates with Wilson 95% intervals")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIGURES / "04_train_fraud_by_month.png", dpi=160)
    plt.close(fig)

    meta = {
        "raw_csv_sha256": raw_sha,
        "split_column": "Year",
        "year_semantics_verified": False,
        "train_year": TRAIN_YEAR,
        "validation_year": VALIDATION_YEAR,
        "locked_test_year": LOCKED_TEST_YEAR,
        "train_only_target_EDA": True,
        "target": FRAUD_COLUMN,
        "feature_approvals": "NONE",
        "warning": "Year is a proxy; exact first-notice timestamps not available. Results describe detected fraud labels, not proven all fraud.",
    }
    (DOCS / "04_split_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (DOCS / "04_validation_protocol.md").write_text(
        """# FraudLens — frozen initial validation plan (v1)

**Business scoring moment**: first notice of a claim, before investigation. Historical labels `FraudFound` describe *detected* fraud, not necessarily all actual fraud.

## Temporal-proxy split (by provided `Year` column)

- **1994 = training**: exploratory label-based analysis; subsequent in-training cross-validation; fit candidate models.
- **1995 = forward validation**: compare models, tune decision thresholds and probability calibration; do not use for exploratory feature hunting.
- **1996 = locked holdout**: evaluate the final selected process only once, at the end. Do not inspect 1996 target rates or feature-vs-label associations during development (historical summary figures may already have been viewed; document this as an existing limitation).

**Caveat:** the original data has no verified first-notice timestamps or accompanying official feature dictionary. `Year` is an *approximate chronological proxy*, not proof of a real out-of-time deployment test. Confirm its semantics if possible. If future evidence changes the protocol, version the change **before** testing.

## Leakage protection

- `PolicyNumber` never enters feature matrix. `Year` is only split metadata.
- `QUARANTINE` and `SENSITIVE_REVIEW` features remain outside the first predictive baseline.
- All 18 `PROVISIONAL` features are still unapproved assumptions; review them before modeling.
- Fit all imputers, scalers, encoders, resamplers, feature selection and hyperparameter tuning on training data only, inside appropriate pipelines/CV folds.
- No SMOTE, oversampling or target encoding before splitting.
- Tune on 1994 CV and evaluate model selection decisions on 1995. If a final model is refit using 1994+1995, document this explicitly and preserve a single untouched 1996 evaluation.

## Interpretation guardrails

- Correlation or a significant test does not prove causality or safe feature timing.
- EDA significance is exploratory; report Cramer's V and adjust valid chi-square p-values using Benjamini-Hochberg.
- Categories with any expected chi-square cell below five are descriptive only, not assigned a p-value.
- Dataset lacks observed claim recoveries and investigation costs; economics must be scenarios.
- Do not infer a person's guilt, deny claims, or automatically make adverse decisions from scores.

**Frozen by:** script `scripts/04_validation_and_eda.py` and SHA-256 of raw CSV stored in `docs/04_split_metadata.json`.
""",
        encoding="utf-8",
    )

    print("Dataset fingerprint (SHA-256):", raw_sha[:16] + "…")
    print("\nFrozen partitions (NO validation/test label metrics displayed):")
    print(split_info.sort_values("year_bucket").to_string(index=False))
    print(f"\nTraining (1994) only: {n_train:,} rows, {positives:,} detected fraud labels ({positives/n_train:.2%})")
    print(f"95% Wilson CI for training positive-label rate: [{lo:.2%}, {hi:.2%}]")
    print("\nTrain-only encoded/missing-like value flags:")
    for name, cnt in flags.items():
        print(f"- {name}: {cnt}")
    print(f"\nPROVISIONAL features screened descriptively: {len(provisional_features)}")
    print(f"Features with sufficiently dense chi-square tables: {int(usable.sum())}")
    print("Associations (exploratory; NOT causality or timing proof):")
    display_cols = ["feature", "test_status", "cramers_v", "FDR_q_value"]
    print(tests[display_cols].head(8).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nFiles saved:")
    print(f"- {SPLITS / '04_split_manifest.csv'}")
    print(f"- {DOCS / '04_validation_protocol.md'}")
    print(f"- {DOCS / '04_split_metadata.json'}")
    print(f"- {REPORTS / '04_train_feature_tests.csv'}")
    print(f"- {REPORTS / '04_train_category_rates.csv'}")
    print(f"- {FIGURES / '04_train_label_balance.png'}")
    print(f"- {FIGURES / '04_train_fraud_by_month.png'}")
    print("\nNEXT: Review EDA and feature assumptions. No model trained; test labels not inspected.")


if __name__ == "__main__":
    main()
