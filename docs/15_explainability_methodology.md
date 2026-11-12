# Phase 15 — Frozen Model Explainability (Research Only)

**Model:** originally selected SVM, trained on 1994 and frozen before the 1996 test. No retraining, rescore of 1996, new model selection, or threshold changes.

## Method

- Model-agnostic Kernel SHAP, 16 explained training observations, 25 training-background observations, 96 coalition samples each.
- Original categorical features are encoded for masker interoperability, then decoded to source labels before the frozen model predicts.
- Output: absolute magnitude of local contribution to the *predicted* fraud probability, averaged across the tiny demonstration sample.
- Maximum additive reconstruction discrepancy: 0.000000.

## Essential caveats

- Findings are **descriptive explanations of the model**, not causes of fraud, validation metrics or proof that a feature is safe for deployment.
- With few background and explained samples, the ranking is unstable and exploratory.
- Correlated and redundant features can share their attribution unpredictably.
- SHAP on **1994 training cases** cannot explain why the model failed on the locked 1996 test.
- The 1996 test reported zero frauds found in the top 5%; this unchanged result remains the official result. No post-test tuning or model improvement is claimed.
- Source variables still lack certified point-in-time availability; model NOT DEPLOYABLE.
- Model probabilities require separate calibration review before any operational use.
