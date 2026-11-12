# FraudLens — Repository publishing checklist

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
