"""Describe monthly recorded labels and the ranking from the frozen artifact."""
import hashlib
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
LOW_RATE_1996 = {"Jan", "Feb", "Mar", "Dec"}


def read_claims():
    freeze = json.loads((ROOT / "docs/08_model_selection_freeze.json").read_text())
    data = ROOT / "data/raw/carclaims.csv"
    if hashlib.sha256(data.read_bytes()).hexdigest() != freeze["data_sha256"]:
        raise ValueError("Dataset fingerprint differs from the frozen protocol")
    claims = pd.read_csv(data)
    claims["recorded_fraud"] = claims["FraudFound"].eq("Yes").astype(int)
    return claims, freeze


def monthly_audit(claims, reviewed):
    monthly = claims.assign(
        reviewed=claims.index.isin(reviewed),
        month=pd.Categorical(claims["Month"], categories=MONTHS, ordered=True),
    ).groupby(["Year", "month"], observed=True).agg(
        claims=("recorded_fraud", "size"),
        recorded_frauds=("recorded_fraud", "sum"),
        locked_reviewed=("reviewed", "sum"),
    ).reset_index()
    monthly["recorded_fraud_rate"] = monthly["recorded_frauds"] / monthly["claims"]
    monthly["locked_reviewed"] = monthly["locked_reviewed"].astype("Int64").where(
        monthly["Year"].eq(1996)
    )
    return monthly


def main():
    claims, freeze = read_claims()
    signoff = json.loads((ROOT / "docs/09_pretest_integrity.json").read_text())
    artifact = ROOT / freeze["serialized_model"]
    if hashlib.sha256(artifact.read_bytes()).hexdigest() != signoff["frozen_model_file_sha256"]:
        raise ValueError("Model fingerprint differs from the frozen protocol")
    model = joblib.load(artifact)
    test = claims.loc[claims["Year"].eq(1996)]
    scores = model.predict_proba(test[freeze["features"]])[:, 1]
    official = pd.read_csv(ROOT / "reports/10_locked_final_test_metrics.csv").iloc[0]
    reviewed = test.iloc[np.argsort(-scores, kind="stable")[:int(official.review_n)]]
    if reviewed["recorded_fraud"].sum() != official.frauds_top5pct:
        raise ValueError("Top-capacity count differs from the frozen report")
    monthly_audit(claims, reviewed.index).to_csv(ROOT / "reports/24_label_audit.csv", index=False)
    subset = ~test["Month"].isin(LOW_RATE_1996).to_numpy()
    labels = test["recorded_fraud"].to_numpy()[subset]
    subset_scores = scores[subset]
    count = math.ceil(len(labels) * freeze["review_capacity_fraction"])
    top = np.argsort(-subset_scores, kind="stable")[:count]
    print(f"Remaining months: AP {average_precision_score(labels, subset_scores):.3f}, "
          f"ROC-AUC {roc_auc_score(labels, subset_scores):.3f}, "
          f"{labels[top].sum()}/{count} recorded frauds among reviewed")
    print(f"Low-rate months: {reviewed['Month'].isin(LOW_RATE_1996).sum()}/{len(reviewed)} reviewed")


if __name__ == "__main__":
    main()
