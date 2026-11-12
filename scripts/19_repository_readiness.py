"""FraudLens Phase 19 — repository publishing readiness (NO git actions).

Place in scripts/ in your existing FraudLens_Starter directory.
From project root:
    uv run python scripts/19_repository_readiness.py --check
    uv run python scripts/19_repository_readiness.py --prepare

--check: read-only file/metadata inventory and git staging safety checks.
--prepare: appends privacy-sensitive .gitignore patterns and creates NEW
           documentation in docs/. Never overwrites existing docs.

Neither command trains/models, accesses claim contents, scores predictions,
reruns the 1996 test, stages files, commits, pushes, or uploads anything.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
DOCS = ROOT / "docs"
REPORTS = ROOT / "reports"

# One pattern per line. These are for user-controlled, local evidence not for
# public repositories. The data license/permission must be checked separately.
IGNORE = [
    ".venv/", "__pycache__/", "*.py[cod]", ".pytest_cache/", ".ruff_cache/",
    ".ipynb_checkpoints/", ".DS_Store", ".env", ".env.*", "!.env.example",
    "mlflow.db", "mlflow.db-*", "mlruns/", "mlartifacts/",
    "*.sqlite", "*.sqlite3", "models/", "*.joblib",
    "data/raw/", "data/processed/", "data/splits/",
    "reports/*predictions*.csv", "reports/*oof*.csv",
    "reports/05_policytype_disagreements.csv",
    "reports/06_train_only_oof_predictions.csv",
    "reports/07_advanced_oof_predictions.csv",
    "reports/08_validation_predictions.csv",
    "reports/10_locked_1996_predictions.csv",
]

# Files that, if already tracked, need explicit human review.
RISKY = [
    ".env", ".env.*", ".venv/*", "mlflow.db", "mlflow.db-*",
    "mlruns/*", "mlartifacts/*", "models/*", "*.joblib", "*.sqlite", "*.sqlite3",
    "data/raw/*", "data/processed/*", "data/splits/*",
    "reports/*predictions*.csv", "reports/*oof*.csv",
    "reports/05_policytype_disagreements.csv",
]

DOCUMENTS = {
    "19_repository_checklist.md": """# FraudLens — Repository publishing checklist

## Before any commit or push

- [ ] Confirm the course dataset can be redistributed. **Do not publish `data/raw/carclaims.csv` without permission.** Current `.gitignore` excludes it by default.
- [ ] Check all source code, scripts, exported notebooks and docs for passwords, keys, personal data, local absolute paths and sensitive comments.
- [ ] Keep the **1996 final test frozen**; the SVM selected on 1995 had 0/205 top-5% hits on 1996 and is **NOT DEPLOYABLE**.
- [ ] Keep all 1996 row-level predictions and any serialized model binaries out of a public repository unless explicitly approved.
- [ ] Review `git status --short` and `git diff --cached --name-only` before committing.
- [ ] Ensure `.gitignore` was created/updated **before** staging. Git will not automatically untrack files already committed.
- [ ] Document how a reviewer can request the original dataset and frozen model artifacts for a complete local verification.

## Recommended first commit (only after reviewing the listing)

```bash
git init
git status --short
git add .gitignore README.md pyproject.toml uv.lock scripts/ src/ tests/ docs/ reports/
git diff --cached --name-only
```

The `git add` command may complain if `uv.lock`, `src/`, `tests/`, or a path is absent; in that case stage only what exists. **Inspect the staged listing** to ensure it contains no sensitive files, then run:

```bash
git commit -m "Document FraudLens models, reliability checks and dashboard"
```

Creating a repository on GitHub and pushing are **separate actions**, after permissions and contents are reviewed. Do not use `git add -f` to override the ignore rules.

## GitHub summary

FraudLens is a research prototype for insurance-claim fraud prioritization. It compares Dummy, logistic regression, linear SVM, XGBoost and stacking. It documents temporal validation, data leakage risks, class imbalance, explainability, an illustrative economic simulator and an interactive read-only FastAPI dashboard. The frozen 1996 holdout **failed**, so its model is not suitable for operational decisions.
""",
    "19_reproducibility_and_limits.md": """# FraudLens — Reproducibility and limitations

## Environment

Install Python and `uv`; from the project root run `uv sync` with `pyproject.toml` and `uv.lock` under version control. Python 3.13 was used during the original project. On Apple Silicon, XGBoost may require `brew install libomp`.

## Data and artifacts

The course-provided `carclaims.csv` and the frozen trained `.joblib` are intentionally excluded from public GitHub commits by default. They must be supplied via a permitted, separate mechanism for a complete reproduction. Aggregate CSV/JSON reports and dashboard code can be shared if reviewed. This is **not** a fully self-contained reproduction without those artifacts.

- 1994: training and out-of-fold CV (model fitting, preprocessing within folds).
- 1995: one-time forward validation and model selection.
- 1996: one-time locked holdout, **not** to be repeated or tuned against.
- Selected model: calibrated linear SVM; **0 fraud labels found among 205 highest-scored claims** in the frozen 1996 test; ROC-AUC ~0.475. **NOT DEPLOYABLE**.
- Feature timing remains **provisional**: no production availability approval. Interpretability SHAP used just 16 training-year cases and is exploratory.
- MLflow contains **seven retrospectively imported runs**, not original live-tracked training.
- The business simulator uses **assumptions**, not proven financial return or evidence of model effectiveness.

## Safe commands (on the original working directory containing local artifacts)

```bash
uv sync
uv run python scripts/18_quality_gate.py --check
uv run python scripts/17_integrated_dashboard.py --check
uv run python scripts/17_integrated_dashboard.py
```

Open http://127.0.0.1:8002; stop server with Control+C. The dashboard reads aggregate reports rather than scoring new claims. Do **not** rerun `scripts/10_locked_final_test.py --run-final`.

## Governance

Document potential post-investigation fields (`Fault`, `NumberOfSuppliments`, and others), class imbalance, historically limited coverage (1994–96), and external-validity limitations. No automated accusation, denial or investigation decision should rely on the prototype.
""",
}


def tracked_paths() -> tuple[bool, list[str]]:
    proc = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        return False, []
    return True, [p.decode("utf-8", errors="replace") for p in proc.stdout.split(b"\0") if p]


def risky_tracked(p: str) -> bool:
    return any(fnmatch.fnmatch(p, mask) for mask in RISKY)


def summary() -> tuple[bool, list[str]]:
    print("\nFRAUDLENS | PHASE 19 — GITHUB READINESS (NO UPLOAD)")
    print("=" * 68)
    scripts = sorted(f.name for f in SCRIPTS.glob("[0-9][0-9]_*.py")) if SCRIPTS.exists() else []
    print(f"Available phase scripts: {len(scripts)} ({', '.join(s[:2] for s in scripts)})")
    required = [ROOT / "README.md", ROOT / "pyproject.toml",
                DOCS / "08_model_selection_freeze.json",
                DOCS / "10_final_test_complete.json",
                DOCS / "15_explainability_metadata.json",
                DOCS / "16_mlflow_logging_receipt.json",
                REPORTS / "18_quality_gate_results.json"]
    missing = [str(p.relative_to(ROOT)) for p in required if not p.is_file()]
    print(f"Required files located: {len(required)-len(missing)}/{len(required)}")
    if missing: print("Missing: " + ", ".join(missing))
    print("Dataset exists locally:", (ROOT / "data/raw/carclaims.csv").is_file(),
          "(excluded from publication by default)")
    print("Frozen model exists locally:", (ROOT / "models/08_selected_1994_trained_model.joblib").is_file(),
          "(excluded from publication by default)")
    try:
        repo, tracked = tracked_paths()
    except FileNotFoundError:
        print("Git command unavailable; install Git or Xcode command line tools.")
        return False, missing
    if not repo:
        print("Git repository not initialized (normal before 'git init').")
    else:
        print(f"Git tracked files: {len(tracked)}")
        risky = [p for p in tracked if risky_tracked(p)]
        if risky:
            print("STOP: Sensitive/local artifacts already tracked (review before pushing):")
            for p in risky[:30]: print(" -", p)
            if len(risky)>30: print(f" ... and {len(risky)-30} more")
        else:
            print("No obvious high-risk files found in Git index (manual review still needed).")
    print("No claim contents, row-level predictions, models or test outcomes read.")
    print("No Git actions, no uploads, no model fit/score, no final-test rerun.")
    return not missing, missing


def prepare() -> None:
    ignore = ROOT / ".gitignore"
    ignore.parent.mkdir(parents=True, exist_ok=True)
    old = ignore.read_text(encoding="utf-8") if ignore.exists() else ""
    existing = {s.strip() for s in old.splitlines()}
    additions = [s for s in IGNORE if s not in existing]
    if additions:
        with ignore.open("a", encoding="utf-8") as f:
            if old and not old.endswith("\n"): f.write("\n")
            f.write("\n# FraudLens Phase 19 — local/private assets\n")
            f.write("\n".join(additions) + "\n")
    DOCS.mkdir(parents=True, exist_ok=True)
    created = []
    for name, content in DOCUMENTS.items():
        target = DOCS / name
        if not target.exists():
            target.write_text(content, encoding="utf-8")
            created.append(str(target.relative_to(ROOT)))
    print(f"Added {len(additions)} .gitignore patterns; created {len(created)} documents")
    for name in created: print(" -", name)
    print("No existing README/docs overwritten; no Git commit/push performed.")
    print("NOW run 'git status --short' and inspect before staging.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="Read-only inventory")
    group.add_argument("--prepare", action="store_true", help="Safely prepare Git ignore and docs")
    args = parser.parse_args()
    ok, missing = summary()
    if args.check:
        print("CHECK COMPLETE" + ("" if ok else " — missing items should be reviewed"))
    if args.prepare:
        prepare()


if __name__ == "__main__":
    main()
