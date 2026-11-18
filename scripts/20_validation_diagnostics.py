"""Retrospective diagnostics from saved 1995 scores. No fitting or test scoring."""

import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
SLICES = ["AccidentArea", "VehicleCategory", "BasePolicy"]
REPLICATES = 1000


def review_mask(scores, capacity):
    reviewed = np.zeros(len(scores), dtype=bool)
    reviewed[np.argsort(-scores, kind="stable")[:math.ceil(len(scores) * capacity)]] = True
    return reviewed


def main():
    signoff = json.loads((ROOT / "docs/09_pretest_integrity.json").read_text())
    freeze_bytes = (ROOT / "docs/08_model_selection_freeze.json").read_bytes()
    summary_bytes = (REPORTS / "08_forward_validation_summary.csv").read_bytes()
    if (
        hashlib.sha256(freeze_bytes).hexdigest() != signoff["phase8_selection_file_sha256"]
        or hashlib.sha256(summary_bytes).hexdigest() != signoff["phase8_summary_file_sha256"]
    ):
        raise ValueError("Model selection files do not match the frozen experiment")
    freeze = json.loads(freeze_bytes)
    winner = freeze["model_name"]
    capacity = freeze["review_capacity_fraction"]
    raw = ROOT / "data/raw/carclaims.csv"
    if hashlib.sha256(raw.read_bytes()).hexdigest() != freeze["data_sha256"]:
        raise ValueError("Source data does not match the frozen experiment")

    validation = pd.read_csv(raw, usecols=["Year", *SLICES])
    validation = validation.loc[validation["Year"].eq(1995), SLICES].reset_index(drop=True)
    predictions = pd.read_csv(REPORTS / "08_validation_predictions.csv")
    scores = predictions.pivot(
        index="validation_row_index", columns="model", values="estimated_fraud_probability"
    )
    labels = predictions.groupby("validation_row_index")["true_label"]
    if (
        not np.array_equal(scores.index, np.arange(len(validation)))
        or len(validation) != freeze["validation_rows"]
        or not labels.nunique(dropna=False).eq(1).all()
        or not labels.first().isin([0, 1]).all()
        or not np.isfinite(scores.to_numpy()).all()
        or not ((scores >= 0) & (scores <= 1)).all().all()
    ):
        raise ValueError("Invalid or misaligned 1995 validation predictions")
    y = labels.first().to_numpy()
    summary = pd.read_csv(io.BytesIO(summary_bytes)).set_index("model")
    if set(scores.columns) != set(summary.index):
        raise ValueError("Candidate list differs from the frozen comparison")

    rng = np.random.default_rng(42)
    samples = rng.integers(0, len(y), size=(REPLICATES, len(y)))
    samples.sort(axis=1)
    comparisons = []
    bootstrap_ap = {}
    bootstrap_hits = {}
    for name, column in scores.items():
        p = column.to_numpy()
        ap = average_precision_score(y, p)
        brier = brier_score_loss(y, p)
        if not np.allclose(
            [ap, brier], summary.loc[name, ["average_precision", "brier_score"]].astype(float)
        ):
            raise ValueError(f"Scores do not match the frozen summary for {name}")
        bootstrap_ap[name] = np.array([
            average_precision_score(y[sample], p[sample]) for sample in samples
        ])
        row = {"model": name, "average_precision": ap, "brier_score": brier}
        expected_hits = summary.loc[name, "frauds_top5pct"]
        if pd.notna(expected_hits):
            hits = int(y[review_mask(p, capacity)].sum())
            if hits != expected_hits:
                raise ValueError(f"Top-5% outcome differs from the frozen summary for {name}")
            row["frauds_top5pct"] = hits
            bootstrap_hits[name] = np.array([
                y[sample][review_mask(p[sample], capacity)].sum() for sample in samples
            ])
        comparisons.append(row)

    winner_ap = next(row["average_precision"] for row in comparisons if row["model"] == winner)
    for row in comparisons:
        name = row["model"]
        distribution = bootstrap_ap[name]
        row["ap_ci_low"], row["ap_ci_high"] = np.quantile(distribution, [0.025, 0.975])
        row["ap_difference_vs_selected"] = row["average_precision"] - winner_ap
        row["difference_ci_low"], row["difference_ci_high"] = np.quantile(
            distribution - bootstrap_ap[winner], [0.025, 0.975]
        )

        if name in bootstrap_hits:
            row["hits_difference_vs_selected"] = (
                row["frauds_top5pct"] - summary.loc[winner, "frauds_top5pct"]
            )
            row["hits_difference_ci_low"], row["hits_difference_ci_high"] = np.quantile(
                bootstrap_hits[name] - bootstrap_hits[winner], [0.025, 0.975]
            )

    p = scores[winner].to_numpy()
    reviewed = review_mask(p, capacity)

    slices = []
    for feature in SLICES:
        for group, members in validation.groupby(feature, dropna=False).groups.items():
            group_y = y[members]
            group_reviewed = reviewed[members]
            found = int(group_y[group_reviewed].sum())
            frauds = int(group_y.sum())
            review_count = int(group_reviewed.sum())
            slices.append({
                "feature": feature, "group": group, "claims": len(members),
                "frauds": frauds, "reviewed": review_count, "frauds_found": found,
                "review_rate": review_count / len(members),
                "precision": found / review_count if review_count else None,
                "recall": found / frauds if frauds else None,
            })

    bin_edges = np.quantile(p, [0.2, 0.4, 0.6, 0.8])
    calibration = (
        pd.DataFrame({
            "score_bin": np.searchsorted(bin_edges, p) + 1,
            "model_score": p,
            "fraud": y,
        })
        .groupby("score_bin")
        .agg(claims=("fraud", "size"), mean_model_score=("model_score", "mean"),
             observed_fraud_rate=("fraud", "mean"))
        .reset_index()
    )
    pd.DataFrame(comparisons).to_csv(REPORTS / "20_validation_uncertainty.csv", index=False)
    pd.DataFrame(slices).to_csv(REPORTS / "20_validation_slices.csv", index=False)
    calibration.to_csv(REPORTS / "20_validation_calibration.csv", index=False)


if __name__ == "__main__":
    main()
