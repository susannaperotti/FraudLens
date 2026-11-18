"""Compare the original SVM recipe and fold-isolated calibration on 1994 only."""

import csv
import hashlib
import importlib
import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

advanced = importlib.import_module("07_advanced_models")


def load_training(features):
    with advanced.RAW.open(newline="", encoding="utf-8") as source:
        rows = [
            {field: row[field] for field in [*features, "FraudFound"]}
            for row in csv.DictReader(source)
            if row["Year"] == "1994"
        ]
    frame = pd.DataFrame(rows)
    for field in features:
        if frame[field].str.fullmatch(r"-?\d+").all():
            frame[field] = pd.to_numeric(frame[field])
    if not frame["FraudFound"].isin(["Yes", "No"]).all():
        raise ValueError("Unexpected 1994 target encoding")
    return frame[features], frame["FraudFound"].eq("Yes").to_numpy(dtype=int)


def main():
    signoff = json.loads((advanced.DOCS / "09_pretest_integrity.json").read_text())
    with advanced.RAW.open("rb") as source:
        source_hash = hashlib.file_digest(source, "sha256").hexdigest()
    if source_hash != signoff["frozen_dataset_fingerprint"]:
        raise ValueError("Use the original CSV distributed in the course HTML")
    selected = signoff["selected_model"]
    X, y = load_training(signoff["features"])
    if len(y) != 6142 or y.sum() != 409:
        raise ValueError("Unexpected 1994 training cohort")

    original = advanced.make_models(X)[selected]
    calibrator = clone(original.named_steps["classifier"])
    corrected = calibrator.set_params(estimator=Pipeline([
        ("preprocess", clone(original.named_steps["preprocess"])),
        ("classifier", clone(calibrator.estimator)),
    ]))
    folds = StratifiedKFold(n_splits=advanced.FOLDS, shuffle=True, random_state=advanced.SEED)
    frozen_folds = pd.read_csv(advanced.REPORTS / "07_advanced_cv_folds.csv")
    frozen_folds = frozen_folds.loc[frozen_folds.model.eq(selected)].set_index("fold")
    frozen_summary = pd.read_csv(advanced.REPORTS / "07_advanced_cv_summary.csv").set_index("model")
    oof = np.empty((2, len(y)))
    results = []
    for fold, (fit, holdout) in enumerate(folds.split(X, y), start=1):
        for predictions, recipe in zip(oof, (original, corrected), strict=True):
            estimator = clone(recipe).fit(X.iloc[fit], y[fit])
            predictions[holdout] = estimator.predict_proba(X.iloc[holdout])[:, 1]
        ap = [average_precision_score(y[holdout], scores[holdout]) for scores in oof]
        np.testing.assert_allclose(
            ap[0], frozen_folds.loc[fold, "cv_average_precision"], atol=1e-7, rtol=0
        )
        results.append((str(fold), *ap))

    pooled = [average_precision_score(y, scores) for scores in oof]
    np.testing.assert_allclose(
        pooled[0], frozen_summary.loc[selected, "average_precision"], atol=1e-7, rtol=0
    )
    results.append(("Pooled out-of-fold", *pooled))
    print("1994 only | NOT_DEPLOYABLE | Models fitted in memory")
    print("| Fold | Original AP | Corrected AP | Difference |")
    print("|---|---:|---:|---:|")
    for fold, baseline, isolated in results:
        print(f"| {fold} | {baseline:.6f} | {isolated:.6f} | {isolated - baseline:+.6f} |")


if __name__ == "__main__":
    main()
