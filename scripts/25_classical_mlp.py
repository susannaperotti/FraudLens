"""Compare fixed classical candidates and a PyTorch MLP on historical claims."""
import hashlib
import importlib
import json
import math
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

# PyTorch and XGBoost can otherwise load conflicting OpenMP runtimes on macOS.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import joblib
import mlflow
import numpy as np
import pandas as pd
import torch
from scipy.stats import ks_2samp
from sklearn.dummy import DummyClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from torch import nn

audit = importlib.import_module("24_label_audit")
forward = importlib.import_module("08_forward_validation")
ROOT = audit.ROOT
CALENDAR = {
    "WeekOfMonth", "DayOfWeek", "DayOfWeekClaimed", "MonthClaimed", "WeekOfMonthClaimed",
}
SEEDS = (42, 43, 44, 45, 46)
CONFIGS = {
    "baseline": (False, 0.0),
    "weighted": (True, 0.0),
    "weight_decay": (False, 0.001),
}


def review_count(scores, fraction=0.05):
    return math.ceil(fraction * len(scores))


def hits(labels, scores, count):
    return int(labels[np.argsort(-scores, kind="stable")[:count]].sum())


def selection_key(labels, scores):
    return hits(labels, scores, review_count(scores)), average_precision_score(labels, scores)


def tensor(preprocessor, claims):
    matrix = preprocessor.transform(claims)
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    return torch.as_tensor(matrix, dtype=torch.float32)


def network(width):
    return nn.Sequential(nn.Linear(width, 32), nn.ReLU(), nn.Linear(32, 1), nn.Flatten(0))


def probability(model, features):
    model.eval()
    with torch.no_grad():
        return model(features).sigmoid().numpy()


def train_network(train_x, train_y, valid_x, valid_y, seed, config, log_epoch=None):
    weighted, decay = CONFIGS["baseline" if config == "baseline_ap" else config]
    use_ap = config == "baseline_ap"
    patience_limit = 20 if use_ap else 10
    torch.manual_seed(seed)
    model = network(train_x.shape[1])
    targets = torch.as_tensor(train_y, dtype=torch.float32)
    validation_targets = torch.as_tensor(valid_y, dtype=torch.float32)
    weight = torch.tensor((len(train_y) - train_y.sum()) / train_y.sum()) if weighted else None
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=decay)
    generator = torch.Generator().manual_seed(seed)
    history = []
    best = (-1, -1.0)
    checkpoint_epoch = 0
    patience = 0
    for epoch in range(1, 81):
        model.train()
        for batch in torch.randperm(len(targets), generator=generator).split(128):
            optimizer.zero_grad()
            loss_fn(model(train_x[batch]), targets[batch]).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            logits = model(valid_x)
            scores = logits.sigmoid().numpy()
            training_loss = float(loss_fn(model(train_x), targets))
            validation_loss = float(loss_fn(logits, validation_targets))
        key = selection_key(valid_y, scores)
        history.append({
            "config": config, "seed": seed, "epoch": epoch,
            "training_loss": training_loss, "validation_loss": validation_loss,
            "validation_hits_at_5pct": key[0], "validation_ap": key[1],
            "validation_roc_auc": roc_auc_score(valid_y, scores),
        })
        if log_epoch is not None:
            log_epoch({name: value for name, value in history[-1].items()
                       if name not in ("config", "seed", "epoch")}, step=epoch)
        if use_ap:
            key = (key[1],)
        if key > best:
            best = key
            checkpoint_epoch = epoch
            checkpoint = {name: value.clone() for name, value in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience == patience_limit:
                break
    model.load_state_dict(checkpoint)
    history[checkpoint_epoch - 1]["checkpoint"] = True
    for row in history:
        row.setdefault("checkpoint", False)
    return model, history


def metric_rows(partition, model, labels, scores):
    for capacity, count in [("100", min(100, len(labels))), ("5%", review_count(scores))]:
        found = hits(labels, scores, count)
        yield {
            "partition": partition, "model": model, "capacity": capacity,
            "claims": len(labels), "recorded_frauds": int(labels.sum()), "reviewed": count,
            "found": found, "missed": int(labels.sum()) - found,
            "reviewed_without_recorded_fraud": count - found,
            "ap": average_precision_score(labels, scores),
            "roc_auc": roc_auc_score(labels, scores),
            "brier": brier_score_loss(labels, scores),
        }


def diagnostics(claims, labels, scores_by_model):
    rows = []
    for name, scores in scores_by_model.items():
        frame = pd.DataFrame({
            "month": claims["Month"].to_numpy(),
            "base_policy": claims["BasePolicy"].to_numpy(),
            "labels": labels, "scores": scores,
            "score_band": pd.cut(scores, bins=[0, .025, .05, .1, .2, .5, 1],
                                 include_lowest=True),
        })
        for dimension in ("month", "base_policy", "score_band"):
            for group, sample in frame.groupby(dimension, observed=True):
                outcomes = sample["labels"]
                predictions = sample["scores"]
                rows.append({
                    "model": name, "dimension": dimension, "group": group,
                    "claims": len(sample), "recorded_frauds": int(outcomes.sum()),
                    "recorded_rate": outcomes.mean(), "mean_score": predictions.mean(),
                    "ap": average_precision_score(outcomes, predictions) if outcomes.sum() else None,
                    "brier": brier_score_loss(outcomes, predictions),
                })
    return pd.DataFrame(rows)


def historical_monitor(test, validation_scores, test_scores):
    monthly = []
    drift = []
    for name, scores in test_scores.items():
        reference = validation_scores[name]
        threshold = np.sort(reference)[-review_count(reference)]
        # Quantile bands use the reference year; the outer bounds include drift.
        cuts = np.unique(np.quantile(reference, np.linspace(0.1, 0.9, 9)))
        edges = np.r_[-np.inf, cuts, np.inf]
        reference_counts = np.histogram(reference, bins=edges)[0] + 0.5
        observed_counts = np.histogram(scores, bins=edges)[0] + 0.5
        expected = reference_counts / reference_counts.sum()
        observed = observed_counts / observed_counts.sum()
        drift.append({
            "model": name, "score_ks": ks_2samp(reference, scores).statistic,
            "score_psi": np.sum((observed - expected) * np.log(observed / expected)),
            "validation_threshold": threshold,
            "validation_at_or_above_threshold": int((reference >= threshold).sum()),
            "validation_review_budget": review_count(reference),
        })
        frame = test.assign(above_threshold=scores >= threshold)
        for month, sample in frame.groupby("Month", sort=False):
            labels = sample["recorded_fraud"]
            monthly.append({
                "model": name, "month": month, "claims": len(sample),
                "recorded_frauds": int(labels.sum()), "recorded_rate": labels.mean(),
                "review_label_capture": labels.mean() < 0.01,
                "at_or_above_threshold": int(sample["above_threshold"].sum()),
                "review_budget": review_count(sample),
            })
    return pd.DataFrame(monthly), pd.DataFrame(drift)


def explanation_summary(classical, classical_name, neural, neural_name, preprocessor,
                        train_x, test_x, train_tensor, test_tensor):
    import shap

    rng = np.random.default_rng(42)
    sample = rng.choice(len(test_x), size=256, replace=False)
    background = rng.choice(len(train_x), size=32, replace=False)
    classical_preprocessor = classical.named_steps["preprocess"]
    encoded = classical_preprocessor.transform(test_x.iloc[sample])
    if hasattr(encoded, "toarray"):
        encoded = encoded.toarray()
    classifier = classical.named_steps["classifier"]
    if classical_name == "xgboost_regularized":
        classical_values = shap.TreeExplainer(classifier).shap_values(encoded)
    else:
        background_matrix = classical_preprocessor.transform(train_x.iloc[background])
        if hasattr(background_matrix, "toarray"):
            background_matrix = background_matrix.toarray()
        classical_values = shap.LinearExplainer(classifier, background_matrix).shap_values(encoded)

    class MeanProbability(nn.Module):
        def __init__(self, members):
            super().__init__()
            self.members = nn.ModuleList(members)

        def forward(self, features):
            probabilities = [model(features).sigmoid() for model in self.members]
            return torch.stack(probabilities).mean(dim=0).unsqueeze(1)

    explainer = shap.GradientExplainer(MeanProbability(neural).eval(), train_tensor[background])
    neural_values = explainer.shap_values(test_tensor[sample], nsamples=64, rseed=42)
    return pd.concat([
        pd.DataFrame({
            "model": name, "encoded_feature": columns,
            "mean_absolute_shap": np.abs(values).mean(axis=0),
        }).sort_values("mean_absolute_shap", ascending=False)
        for name, columns, values in [
            (classical_name, classical_preprocessor.get_feature_names_out(), classical_values),
            (neural_name, preprocessor.get_feature_names_out(), np.squeeze(neural_values, axis=-1)),
        ]
    ], ignore_index=True)


def disagreement_summary(claims, labels, classical, neural):
    count = review_count(labels)
    classical_top = np.argsort(-classical, kind="stable")[:count]
    neural_top = np.argsort(-neural, kind="stable")[:count]
    groups = {
        "both": np.intersect1d(classical_top, neural_top),
        "classical_only": np.setdiff1d(classical_top, neural_top),
        "mlp_only": np.setdiff1d(neural_top, classical_top),
    }
    rows = []
    for name, indices in groups.items():
        rows.append({
            "group": name, "claims": len(indices), "recorded_frauds": int(labels[indices].sum()),
            "claims_in_low_rate_months": int(
                claims.iloc[indices]["Month"].isin(audit.LOW_RATE_1996).sum()
            ),
        })
    return pd.DataFrame(rows)


def paired_bootstrap(labels, classical, neural, months):
    rng = np.random.default_rng(42)
    blocks = [np.flatnonzero(months == month) for month in pd.unique(months)]
    differences = []
    for _ in range(1000):
        indices = np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))])
        sampled = labels[indices]
        differences.append([
            hits(sampled, neural[indices], count) - hits(sampled, classical[indices], count)
            for count in (min(100, len(indices)), review_count(indices))
        ])
    limits = np.quantile(differences, [0.025, 0.975], axis=0)
    return pd.DataFrame({"capacity": ["100", "5%"], "low": limits[0], "high": limits[1]})


def fit_classical(model, name, train_x, train_y, eval_x, eval_y, fit_period, partition):
    estimator = model.steps[-1][1] if hasattr(model, "steps") else model
    with mlflow.start_run(run_name=f"{name} · {partition}"):
        mlflow.log_params({
            "model": name,
            "estimator": type(estimator).__name__,
            "fit_period": fit_period,
            "evaluation_partition": partition,
            "features": json.dumps(list(train_x.columns)),
            "training_claims": len(train_y),
            "training_frauds": int(train_y.sum()),
            **{f"estimator.{key}": value
               for key, value in estimator.get_params(deep=False).items()},
        })
        started = perf_counter()
        model.fit(train_x, train_y)
        mlflow.log_metric("training_seconds", perf_counter() - started)
        scores = model.predict_proba(eval_x)[:, 1]
        top_100, top_5pct = metric_rows(partition, name, eval_y, scores)
        mlflow.log_metrics({
            "ap": top_5pct["ap"], "roc_auc": top_5pct["roc_auc"], "brier": top_5pct["brier"],
            "frauds_at_100": top_100["found"], "frauds_at_5pct": top_5pct["found"],
            "reviewed_at_5pct": top_5pct["reviewed"], "evaluation_claims": len(eval_y),
            "evaluation_frauds": int(eval_y.sum()),
        })
        with TemporaryDirectory() as directory:
            path = os.path.join(directory, "pipeline.joblib")
            joblib.dump(model, path)
            mlflow.log_artifact(path)
    return scores


def run():
    torch.set_num_threads(1)
    claims, freeze = audit.read_claims()
    features = [feature for feature in freeze["features"] if feature not in CALENDAR]
    train, valid, test = [claims.loc[claims["Year"].eq(year)] for year in (1994, 1995, 1996)]
    train_y, valid_y, test_y = [split["recorded_fraud"].to_numpy() for split in (train, valid, test)]
    train_x, valid_x, test_x = [split[features] for split in (train, valid, test)]

    candidates = forward.candidates(train_x)
    classical = {name: candidates[name] for name in ("logreg_standard", "xgboost_regularized")}
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}"))
    mlflow.set_experiment("FraudLens Classical")
    cv_rows = []
    validation_scores = {}
    months = train["Month"].map({month: i for i, month in enumerate(audit.MONTHS)})
    for name, model in classical.items():
        for start in (3, 6, 9):
            fit = months < start
            evaluate = (months >= start) & (months < start + 3)
            partition = f"1994_months_{start + 1}_{start + 3}"
            scores = fit_classical(model, name, train_x.loc[fit], train_y[fit],
                                   train_x.loc[evaluate], train_y[evaluate],
                                   f"1994_months_1_{start}", partition)
            cv_rows.extend(metric_rows(partition, name, train_y[evaluate], scores))
        validation_scores[name] = fit_classical(
            model, name, train_x, train_y, valid_x, valid_y, "1994", "1995_selection",
        )
    for variant, columns in {
        "xgboost_with_calendar": freeze["features"],
        "xgboost_with_fault": [*features, "Fault"],
    }.items():
        sensitivity = forward.candidates(train[columns])["xgboost_regularized"]
        validation_scores[variant] = fit_classical(
            sensitivity, variant, train[columns], train_y, valid[columns], valid_y,
            "1994", "1995_sensitivity",
        )
    name = max(classical, key=lambda key: selection_key(valid_y, validation_scores[key]))
    baseline = DummyClassifier(strategy="prior")
    dummy_validation = fit_classical(
        baseline, "dummy_prior", train_x, train_y, valid_x, valid_y, "1994", "1995_selection",
    )
    combined_x = pd.concat([train_x, valid_x])
    refit = forward.candidates(combined_x)["xgboost_regularized"]
    refit_name = "xgboost_regularized_1994_1995"
    refit_scores = fit_classical(
        refit, refit_name, combined_x, np.concatenate([train_y, valid_y]), test_x, test_y,
        "1994–1995", "1996_post_hoc_refit",
    )

    preprocessor = forward.preprocess(train_x).fit(train_x)
    train_tensor, valid_tensor, test_tensor = [
        tensor(preprocessor, data) for data in (train_x, valid_x, test_x)
    ]
    mlflow.set_experiment("FraudLens MLP")
    ensembles = {}
    history = []
    timings = []
    for config in (*CONFIGS, "baseline_ap"):
        base = "baseline" if config == "baseline_ap" else config
        weighted, decay = CONFIGS[base]
        ensembles[config] = []
        for seed in SEEDS:
            with mlflow.start_run(run_name=f"{config}-{seed}"):
                mlflow.log_params({
                    "config": config, "seed": seed, "hidden_units": 32, "learning_rate": 0.001,
                    "batch_size": 128, "max_epochs": 80, "weight_decay": decay,
                    "pos_weight": float((len(train_y) - train_y.sum()) / train_y.sum()) if weighted else 1,
                    "optimizer": "Adam", "loss": "BCEWithLogitsLoss",
                    "train_year": 1994, "validation_year": 1995,
                    "patience": 20 if config == "baseline_ap" else 10,
                    "checkpoint_metric": "AP" if config == "baseline_ap" else "top_5pct_then_AP",
                })
                started = perf_counter()
                model, epochs = train_network(
                    train_tensor, train_y, valid_tensor, valid_y, seed, config, mlflow.log_metrics,
                )
                elapsed = perf_counter() - started
                selected = next(row for row in epochs if row["checkpoint"])
                mlflow.log_metrics({"checkpoint_epoch": selected["epoch"],
                                    "stop_epoch": len(epochs), "training_seconds": elapsed})
                with TemporaryDirectory() as directory:
                    model_path = os.path.join(directory, "checkpoint.pt")
                    torch.save({"input_width": train_tensor.shape[1], "features": features,
                                "weights": model.state_dict()}, model_path)
                    joblib.dump(preprocessor, os.path.join(directory, "preprocessor.joblib"))
                    mlflow.log_artifacts(directory)
            ensembles[config].append(model)
            history.extend(epochs)
            timings.append({"config": config, "seed": seed, "training_seconds": elapsed})

    def ensemble(models, data):
        return np.mean([probability(model, data) for model in models], axis=0)

    mlp_validation = {config: ensemble(models, valid_tensor)
                      for config, models in ensembles.items()}
    config = max(CONFIGS, key=lambda key: selection_key(valid_y, mlp_validation[key]))
    classical_test = classical[name].predict_proba(test_x)[:, 1]
    mlp_test = ensemble(ensembles[config], test_tensor)
    partitions = {
        "1995_selection": (valid_y, {
            **validation_scores, "dummy_prior": dummy_validation,
            **{f"mlp_{key}": scores for key, scores in mlp_validation.items()},
        }),
        "1996_retrospective": (test_y, {
            name: classical_test, f"mlp_{config}": mlp_test,
            "dummy_prior": baseline.predict_proba(test_x)[:, 1],
            **{f"mlp_{config}_seed_{seed}": probability(model, test_tensor)
               for seed, model in zip(SEEDS, ensembles[config])},
        }),
    }
    subset = ~test["Month"].isin(audit.LOW_RATE_1996).to_numpy()
    partitions["1996_higher_recorded_rate_sensitivity"] = (
        test_y[subset], {key: scores[subset] for key, scores in partitions["1996_retrospective"][1].items()}
    )
    partitions["1996_post_hoc_refit"] = (test_y, {refit_name: refit_scores})
    reports = ROOT / "reports"
    metrics = pd.DataFrame([
        row for partition, (labels, models) in partitions.items()
        for key, scores in models.items() for row in metric_rows(partition, key, labels, scores)
    ])
    metrics.to_csv(reports / "25_classical_mlp_metrics.csv", index=False)
    curves = pd.DataFrame(history).merge(pd.DataFrame(timings), on=["config", "seed"])
    curves.to_csv(reports / "25_mlp_training_curves.csv", index=False)
    pd.DataFrame(cv_rows).to_csv(reports / "25_classical_temporal_cv.csv", index=False)
    diagnostics(test, test_y, {name: classical_test, f"mlp_{config}": mlp_test}).to_csv(
        reports / "25_retrospective_diagnostics.csv", index=False
    )
    explanation_summary(
        classical[name], name, ensembles[config], f"mlp_{config}", preprocessor,
        train_x, test_x, train_tensor, test_tensor,
    ).to_csv(reports / "25_retrospective_shap.csv", index=False)
    disagreement_summary(test, test_y, classical_test, mlp_test).to_csv(
        reports / "25_retrospective_disagreements.csv", index=False
    )
    monthly, drift = historical_monitor(
        test,
        {name: validation_scores[name], f"mlp_{config}": mlp_validation[config]},
        {name: classical_test, f"mlp_{config}": mlp_test},
    )
    monthly.to_csv(reports / "25_monitoring_monthly.csv", index=False)
    drift.to_csv(reports / "25_monitoring_score_drift.csv", index=False)
    paired_bootstrap(test_y, classical_test, mlp_test, test["Month"].to_numpy()).to_csv(
        reports / "25_paired_bootstrap.csv", index=False
    )

    artifact = ROOT / "models/25_classical_research.joblib"
    artifact.parent.mkdir(exist_ok=True)
    joblib.dump({"model": classical[name], "features": features, "name": name}, artifact)
    torch.save({"config": config, "input_width": train_tensor.shape[1], "features": features,
                "weights": [model.state_dict() for model in ensembles[config]]},
               ROOT / "models/25_mlp_research.pt")
    joblib.dump(preprocessor, ROOT / "models/25_mlp_preprocessor.joblib")
    assert_fresh_reload(np.vstack([classical_test[:8], mlp_test[:8]]))
    fingerprint = hashlib.sha256(artifact.read_bytes()).hexdigest()[:12]
    print(f"Selected {name} ({fingerprint}) and mlp_{config}")
    return metrics, curves


def assert_fresh_reload(expected):
    reloaded = subprocess.check_output([sys.executable, __file__, "--reload-check"], text=True)
    np.testing.assert_allclose(json.loads(reloaded), expected, rtol=0, atol=1e-7)


def reload_scores():
    torch.set_num_threads(1)
    claims, _ = audit.read_claims()
    sample = claims.loc[claims["Year"].eq(1996)].head(8)
    classical = joblib.load(ROOT / "models/25_classical_research.joblib")
    scores = classical["model"].predict_proba(sample[classical["features"]])[:, 1]
    checkpoint = torch.load(ROOT / "models/25_mlp_research.pt", weights_only=True)
    preprocessor = joblib.load(ROOT / "models/25_mlp_preprocessor.joblib")
    features = tensor(preprocessor, sample[checkpoint["features"]])
    members = []
    for weights in checkpoint["weights"]:
        model = network(checkpoint["input_width"])
        model.load_state_dict(weights)
        members.append(probability(model, features))
    return np.vstack([scores, np.mean(members, axis=0)])


if __name__ == "__main__":
    if sys.argv[1:] == ["--reload-check"]:
        print(json.dumps(reload_scores().tolist()))
    else:
        run()
