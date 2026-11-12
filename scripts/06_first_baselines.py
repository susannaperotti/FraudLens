"""FraudLens | Phase 6 — leakage-aware, 1994-only baseline cross-validation.

Place in scripts/ and run from the repository root:
    uv add scikit-learn
    uv run python scripts/06_first_baselines.py

IMPORTANT: This script is RESEARCH ONLY. It does not inspect any 1995 or 1996
outcomes, fit preprocessing outside CV, approve feature timing, or select a
production threshold. It uses the conservative 15-column Phase-5 feature set.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "carclaims.csv"
SPLIT_METADATA = ROOT / "docs" / "04_split_metadata.json"
FEATURE_SETS = ROOT / "docs" / "05_research_feature_sets.json"
TIMING_DECISIONS = ROOT / "docs" / "03_feature_timing_decisions.csv"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
DOCS = ROOT / "docs"
SEED = 42
N_FOLDS = 5
CAPACITY_FRACTION = 0.05  # Fixed illustrative budget: review 5% of 1994 claims.
THRESHOLD = 0.50  # Reference only; NOT selected or optimized.


def clf_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    pred = (p >= THRESHOLD).astype(int)
    return {
        "average_precision": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier_score": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "precision_at_0_50": float(precision_score(y, pred, zero_division=0)),
        "recall_at_0_50": float(recall_score(y, pred, zero_division=0)),
        "f1_at_0_50": float(f1_score(y, pred, zero_division=0)),
        "flagged_at_0_50": int(pred.sum()),
    }


def review_top_fraction(y: np.ndarray, p: np.ndarray, fraction: float = CAPACITY_FRACTION):
    """Observed results at a FIXED review capacity, no label-based threshold search.

    Ties in a constant-score model make its top-k meaningless, so return nulls.
    """
    if np.ptp(p) < 1e-12:
        return {"review_n": math.ceil(fraction * len(y)), "precision_top5pct": np.nan,
                "recall_top5pct": np.nan, "frauds_top5pct": np.nan, "lift_top5pct": np.nan}
    k = math.ceil(fraction * len(y))
    ix = np.argsort(-p, kind="stable")[:k]
    hits = int(y[ix].sum())
    prec = hits / k
    recall = hits / int(y.sum()) if y.sum() else np.nan
    base = float(y.mean())
    return {"review_n": k, "precision_top5pct": prec, "recall_top5pct": recall,
            "frauds_top5pct": hits, "lift_top5pct": prec / base if base else np.nan}


def main() -> None:
    for required in (RAW, SPLIT_METADATA, FEATURE_SETS, TIMING_DECISIONS):
        if not required.is_file():
            raise FileNotFoundError(f"Missing {required}; run Phases 3, 4 and 5 first")
    metadata = json.loads(SPLIT_METADATA.read_text(encoding="utf-8"))
    feature_policy = json.loads(FEATURE_SETS.read_text(encoding="utf-8"))
    checksum = hashlib.sha256(RAW.read_bytes()).hexdigest()
    if checksum != metadata["raw_csv_sha256"] or checksum != feature_policy["raw_csv_sha256"]:
        raise RuntimeError("Raw CSV checksum mismatch. STOP: investigate data provenance.")
    years = (metadata.get("train_year"), metadata.get("validation_year"), metadata.get("locked_test_year"))
    if years != (1994, 1995, 1996):
        raise RuntimeError(f"Unexpected frozen temporal-proxy split: {years}")

    features = feature_policy["feature_sets"]["core_early_claim_research"]
    decisions = pd.read_csv(TIMING_DECISIONS, keep_default_na=False)
    provisional = set(decisions.loc[decisions.proposed_status.eq("PROVISIONAL"), "feature"])
    forbidden = {"PolicyNumber", "Year", "FraudFound"} | set(decisions.loc[
        ~decisions.proposed_status.eq("PROVISIONAL"), "feature"])
    if len(features) != 15 or len(features) != len(set(features)):
        raise RuntimeError("Core feature set unexpectedly changed; check Phase 5 files")
    if set(features) & forbidden or not set(features).issubset(provisional):
        raise RuntimeError("Leakage gate failed: core features contain forbidden or unreviewed columns")
    if feature_policy.get("status") != "RESEARCH_ONLY_ASSUMPTIONS_NOT_VALIDATED_PRODUCTION_FEATURES":
        raise RuntimeError("Feature policy status unexpected: review before running")

    # Only the 1994 subset is used for target-aware computation and fitting.
    df = pd.read_csv(RAW)
    if not set(features + ["Year", "FraudFound"]).issubset(df.columns):
        raise RuntimeError("Missing model input, split column, or target")
    train = df.loc[df["Year"].eq(1994), features + ["FraudFound"]].copy()
    if len(train) != 6142 or not train["FraudFound"].isin(["Yes", "No"]).all():
        raise RuntimeError("Unexpected 1994 training data shape or target encoding")
    X = train[features].reset_index(drop=True)
    y = train["FraudFound"].eq("Yes").astype(int).to_numpy()
    if int(y.sum()) != 409:
        raise RuntimeError("1994 positive-label count changed; stop and investigate")

    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in features if c not in numeric]
    preprocessing = ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]), numeric),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]), categorical),
        ], remainder="drop", sparse_threshold=0.3,
    )

    candidates = {
        "dummy_prior": DummyClassifier(strategy="prior"),
        "logreg_standard": LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs", random_state=SEED),
        "logreg_balanced": LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced",
                                               solver="lbfgs", random_state=SEED),
    }
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = list(cv.split(X, y))  # Splits defined using the 1994 training labels ONLY.
    for train_ix, valid_ix in folds:
        if np.intersect1d(train_ix, valid_ix).size or len(np.unique(y[valid_ix])) != 2:
            raise RuntimeError("CV split invalid")

    fold_records = []
    summary_records = []
    oof_records = []
    oof_scores = {}
    print("\nFRAUDLENS | PHASE 6 — TRAIN-ONLY BASELINE MODELS")
    print("=" * 64)
    print("Dataset fingerprint:", checksum[:16] + "…")
    print(f"Training: 1994 only | rows={len(X):,} | detected fraud labels={int(y.sum()):,} ({y.mean():.2%})")
    print("Validation labels (1995): NOT READ | Locked-test labels (1996): NOT READ")
    print(f"Core provisional features: {len(features)} ({len(numeric)} numeric, {len(categorical)} categorical)")
    print("5-fold stratified training-only CV. Preprocessing FIT WITHIN each fold.")
    print("Threshold 0.50 is informational; 5% review capacity is fixed, NOT optimized.\n")

    for name, estimator in candidates.items():
        scores = np.full(len(y), np.nan, dtype=float)
        fold_for_row = np.full(len(y), -1, dtype=int)
        for fold, (train_ix, valid_ix) in enumerate(folds, start=1):
            pipeline = Pipeline([("preprocess", clone(preprocessing)), ("classifier", clone(estimator))])
            pipeline.fit(X.iloc[train_ix], y[train_ix])
            p_train = pipeline.predict_proba(X.iloc[train_ix])[:, 1]
            p_val = pipeline.predict_proba(X.iloc[valid_ix])[:, 1]
            scores[valid_ix] = p_val
            fold_for_row[valid_ix] = fold
            train_m = clf_metrics(y[train_ix], p_train)
            valid_m = clf_metrics(y[valid_ix], p_val)
            fold_records.append({
                "model": name, "fold": fold,
                "fit_n": len(train_ix), "holdout_n": len(valid_ix),
                "fit_prevalence": y[train_ix].mean(), "holdout_prevalence": y[valid_ix].mean(),
                **{f"fit_{k}": v for k, v in train_m.items()},
                **{f"cv_{k}": v for k, v in valid_m.items()},
                "ap_generalization_gap": train_m["average_precision"] - valid_m["average_precision"],
            })
        if np.isnan(scores).any() or (fold_for_row < 1).any():
            raise RuntimeError("Out-of-fold predictions are incomplete")
        oof_scores[name] = scores
        overall = clf_metrics(y, scores)
        capacity = review_top_fraction(y, scores)
        if name == "dummy_prior":
            # Cross-fold class priors differ slightly; ranking them against each
            # other would manufacture a meaningless top-k ordering.
            capacity.update(precision_top5pct=np.nan, recall_top5pct=np.nan,
                            frauds_top5pct=np.nan, lift_top5pct=np.nan)
        summary_records.append({"model": name, "cv_folds": N_FOLDS, "n_training": len(y),
                                "positive_label_rate": float(y.mean()),
                                **overall, **capacity})
        oof_records.extend({"train_row_index": i, "cv_fold": int(fold_for_row[i]),
                            "model": name, "true_label": int(y[i]),
                            "oof_fraud_probability": float(scores[i])}
                           for i in range(len(y)))
        print(f"{name:>20}  AP={overall['average_precision']:.4f}  ROC-AUC={overall['roc_auc']:.4f}  "
              f"Recall@0.50={overall['recall_at_0_50']:.3f}  F1@0.50={overall['f1_at_0_50']:.3f}")

    REPORTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(summary_records)
    summary.to_csv(REPORTS / "06_baseline_cv_summary.csv", index=False)
    pd.DataFrame(fold_records).to_csv(REPORTS / "06_baseline_cv_folds.csv", index=False)
    pd.DataFrame(oof_records).to_csv(REPORTS / "06_train_only_oof_predictions.csv", index=False)

    # Curves computed exclusively from out-of-fold predictions on 1994 rows.
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for name, scores in oof_scores.items():
        pr, rc, _ = precision_recall_curve(y, scores)
        ax.step(rc, pr, where="post", label=f"{name} (AP={average_precision_score(y, scores):.3f})")
    ax.axhline(y.mean(), linestyle="--", linewidth=1, color="black", alpha=.5, label="1994 prevalence")
    ax.set(xlabel="Recall", ylabel="Precision", title="FraudLens | 1994 out-of-fold precision-recall")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=.15)
    fig.tight_layout()
    fig.savefig(FIGURES / "06_oof_precision_recall.png", dpi=170)
    plt.close(fig)

    notes = {
        "phase": 6, "dataset_sha256": checksum, "sklearn_version": sklearn.__version__,
        "seed": SEED, "train_year": 1994, "validation_year": 1995, "locked_test_year": 1996,
        "n_folds": N_FOLDS, "feature_set_name": "core_early_claim_research",
        "features": features, "numeric_features": numeric, "categorical_features": categorical,
        "threshold_at_reporting": THRESHOLD, "top_k_capacity_fraction": CAPACITY_FRACTION,
        "modeling_status": "EXPLORATORY_RESEARCH_ONLY_NOT_PRODUCTION_APPROVED",
        "cautions": [
            "1995 and 1996 labels are deliberately not used in this script; evaluate 1995 in the next phase.",
            "CV is stratified and shuffled within 1994, NOT a forward-out-of-time validation.",
            "No feature has confirmed time-of-availability provenance; 15 columns are PROVISIONAL only.",
            "Potential repeated policyholder/claimant leakage cannot be audited without reliable group keys.",
            "Balanced logistic probabilities can be badly calibrated; no probability claims for production.",
            "Observed target is detected fraud, and is subject to detection/investigation biases.",
            "Threshold 0.50 and 5% capacity are pre-specified illustrations, not optimized decisions.",
            "No resampling, encoding, scaling, or imputation occurs outside cross-validation folds.",
            "Do not interpret in-sample fold scores as independent estimates of generalization.",
        ],
    }
    (DOCS / "06_baseline_experiment.json").write_text(json.dumps(notes, indent=2), encoding="utf-8")

    print("\nReview 5% of 1994 claims using out-of-fold scores (reference, not policy):")
    print(summary[["model", "review_n", "precision_top5pct", "frauds_top5pct", "lift_top5pct"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("Dummy prior has no meaningful ranking: its top-5% result is shown as NaN, not fabricated.")
    print("\nInterpretation: compare AP/PR curves with the positive-label prevalence (~6.66%).")
    print("The balanced logistic model may trade precision/calibration for recall; inspect Brier score.")
    print("1995/1996 labels STILL UNTOUCHED. No production approval, no threshold optimization.")
    print("\nFiles saved:")
    for p in [REPORTS / "06_baseline_cv_summary.csv",
              REPORTS / "06_baseline_cv_folds.csv",
              REPORTS / "06_train_only_oof_predictions.csv",
              FIGURES / "06_oof_precision_recall.png",
              DOCS / "06_baseline_experiment.json"]:
        print("-", p)
    print("\nNEXT: Review CV metrics and overfit gaps; only then assess 1995 forward validation.")


if __name__ == "__main__":
    main()
