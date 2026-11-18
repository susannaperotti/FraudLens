"""Reproduce frozen 1994/1995 metrics in memory and audit duplicate overlap."""

import csv
import hashlib
import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

advanced = importlib.import_module("07_advanced_models")
forward = importlib.import_module("08_forward_validation")
ROOT = Path(__file__).resolve().parents[1]


def load_cohorts(source):
    records = {"1994": [], "1995": []}
    with source.open(newline="", encoding="utf-8") as stream:
        reader = csv.reader(stream)
        columns = next(reader)
        year_index = columns.index("Year")
        for row in reader:
            if row[year_index] in records:
                records[row[year_index]].append(row)

    cohorts = []
    for year in ("1994", "1995"):
        frame = pd.DataFrame(records[year], columns=columns)
        for column in frame:
            if frame[column].str.fullmatch(r"-?\d+").all():
                frame[column] = pd.to_numeric(frame[column])
        cohorts.append(frame)
    return cohorts


def assert_metrics(actual, expected, columns):
    np.testing.assert_allclose(
        [actual[key] for key in columns], expected[list(columns)].to_numpy(dtype=float),
        rtol=0, atol=1e-7, equal_nan=True,
    )


def overlap(left, right, fields):
    left_keys = set(left[fields].itertuples(index=False, name=None))
    right_keys = set(right[fields].itertuples(index=False, name=None))
    return len(left_keys & right_keys)


def main():
    signoff = json.loads(forward.DOCS.joinpath("09_pretest_integrity.json").read_text())
    freeze_bytes = forward.FREEZE.read_bytes()
    if hashlib.sha256(freeze_bytes).hexdigest() != signoff["phase8_selection_file_sha256"]:
        raise ValueError("Model selection file differs from sign-off")
    freeze = json.loads(freeze_bytes)
    with forward.RAW.open("rb") as stream:
        source_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if source_hash != freeze["data_sha256"]:
        raise ValueError("Use the original CSV distributed in the Session 1 HTML")
    features = freeze["features"]
    selected = freeze["model_name"]
    if features != signoff["features"] or forward.REVIEW_FRACTION != freeze["review_capacity_fraction"]:
        raise ValueError("Feature or capacity contract differs from sign-off")

    train, validation = load_cohorts(forward.RAW)
    if (len(train), len(validation)) != (freeze["training_rows"], freeze["validation_rows"]):
        raise ValueError("Unexpected cohort sizes")
    if not train["FraudFound"].isin(["Yes", "No"]).all():
        raise ValueError("Unexpected 1994 target encoding")
    X_train, X_validation = train[features], validation[features]
    y_train = train["FraudFound"].eq("Yes").to_numpy(dtype=int)
    fingerprint = [
        column for column in train if column not in {"PolicyNumber", "Year", "FraudFound"}
    ]
    overlap_fields = (["PolicyNumber"], fingerprint, features)
    print("Overlap counts (policy IDs, record fingerprints, model-input signatures)")
    temporal_overlap = [overlap(train, validation, columns) for columns in overlap_fields]
    if any(temporal_overlap[:2]):
        raise ValueError("Policy ID or exact record shared across 1994 and 1995")
    print("1994 vs 1995:", temporal_overlap)
    print(f"Fraud rate 1994: {y_train.mean():.6f}")

    frozen_cv = pd.read_csv(ROOT / "reports/07_advanced_cv_folds.csv")
    frozen_cv = frozen_cv.loc[frozen_cv.model.eq(selected)].set_index("fold")
    outer_cv = StratifiedKFold(
        n_splits=advanced.FOLDS, shuffle=True, random_state=advanced.SEED
    )
    svm = advanced.make_models(X_train)[selected]
    out_of_fold = np.full(len(train), np.nan)
    fold_ap = []
    inner_cv = StratifiedKFold(n_splits=svm.named_steps["classifier"].cv)
    for index, (fit, holdout) in enumerate(outer_cv.split(X_train, y_train), start=1):
        counts = [overlap(train.iloc[fit], train.iloc[holdout], columns)
                  for columns in overlap_fields]
        if any(counts[:2]) or not np.isnan(out_of_fold[holdout]).all():
            raise ValueError(f"Overlapping records or repeated holdout rows in fold {index}")
        pipeline = clone(svm).fit(X_train.iloc[fit], y_train[fit])
        fit_ap = average_precision_score(
            y_train[fit], pipeline.predict_proba(X_train.iloc[fit])[:, 1]
        )
        out_of_fold[holdout] = pipeline.predict_proba(X_train.iloc[holdout])[:, 1]
        cv_ap = average_precision_score(y_train[holdout], out_of_fold[holdout])
        assert_metrics(
            {"fit_average_precision": fit_ap, "cv_average_precision": cv_ap},
            frozen_cv.loc[index], ("fit_average_precision", "cv_average_precision"),
        )
        fold_ap.append((fit_ap, cv_ap))
        print(f"Fold {index}: AP fit={fit_ap:.6f}, CV={cv_ap:.6f}; "
              f"fraud rates fit={y_train[fit].mean():.6f}, CV={y_train[holdout].mean():.6f}; "
              f"overlap={counts}")
        inner_counts = [
            [overlap(train.iloc[fit[inner_fit]], train.iloc[fit[inner_holdout]], columns)
             for columns in overlap_fields]
            for inner_fit, inner_holdout in inner_cv.split(X_train.iloc[fit], y_train[fit])
        ]
        if any(any(counts[:2]) for counts in inner_counts):
            raise ValueError(f"Shared policy ID or exact record in calibration for fold {index}")
        print(f"  Internal calibration overlap by split: {inner_counts}")
    final_inner_counts = [
        [overlap(train.iloc[fit], train.iloc[holdout], columns) for columns in overlap_fields]
        for fit, holdout in inner_cv.split(X_train, y_train)
    ]
    if any(any(counts[:2]) for counts in final_inner_counts):
        raise ValueError("Shared policy ID or exact record in full 1994 calibration")
    if not np.isfinite(out_of_fold).all():
        raise ValueError("Missing or non-finite 1994 out-of-fold scores")
    print("Full 1994 calibration overlap by split:", final_inner_counts)
    print("Fold AP means (fit, CV):", np.mean(fold_ap, axis=0))
    print("Fold AP sample SD (fit, CV):", np.std(fold_ap, axis=0, ddof=1))

    summary_path = ROOT / "reports/08_forward_validation_summary.csv"
    if hashlib.sha256(summary_path.read_bytes()).hexdigest() != signoff["phase8_summary_file_sha256"]:
        raise ValueError("Forward summary differs from sign-off")
    summary = pd.read_csv(summary_path).set_index("model")
    out_of_fold_ap = average_precision_score(y_train, out_of_fold)
    np.testing.assert_allclose(out_of_fold_ap, summary.loc[selected, "ap_1994_out_of_fold"])
    print(f"1994 pooled out-of-fold AP: {out_of_fold_ap:.6f}")
    candidates = forward.candidates(X_train)
    if set(candidates) != set(summary.index):
        raise ValueError("Candidate list differs from frozen summary")
    predictions = {}
    for name, pipeline in candidates.items():
        pipeline.fit(X_train, y_train)
        predictions[name] = pipeline.predict_proba(X_validation)[:, 1]
        if name == selected:
            fit_ap = average_precision_score(y_train, pipeline.predict_proba(X_train)[:, 1])
            print(f"Selected recipe: full 1994 in-sample AP={fit_ap:.6f}")

    if not validation["FraudFound"].isin(["Yes", "No"]).all():
        raise ValueError("Unexpected 1995 target encoding")
    y_validation = validation["FraudFound"].eq("Yes").to_numpy(dtype=int)
    print(f"Fraud rate 1995: {y_validation.mean():.6f}")
    for name, scores in predictions.items():
        metrics = forward.metrics(y_validation, scores, name)
        assert_metrics(metrics, summary.loc[name], tuple(metrics))
        print(f"{name}: 1995 AP={metrics['average_precision']:.6f}, "
              f"frauds at top 5%={metrics['frauds_top5pct']}")
    print("Frozen CV and 1995 summary match. No artifacts written.")


if __name__ == "__main__":
    main()
