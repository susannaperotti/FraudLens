# FraudLens — Scientific Conclusions

## Research Question

Can machine learning reliably prioritize potentially fraudulent insurance claims under limited investigation capacity?

## Experimental Design

The dataset contains 15,420 insurance claims from 1994 to 1996.

The evaluation follows a chronological protocol:

- 1994: Training and cross-validation.
- 1995: Forward validation and model selection.
- 1996: Locked independent final test.

Six candidate models were evaluated, including Logistic Regression, calibrated linear SVM, XGBoost and stacking.

## Model Selection

The calibrated linear SVM was selected using 1995 validation results.

The primary selection criterion was the number of fraud cases detected within the highest-priority 5% of claims.

In 1995, the SVM detected 29 fraud cases among 260 reviewed claims.

Its Average Precision was approximately 0.099 and its ROC-AUC was approximately 0.648.

## Final Holdout Results

The selected SVM was evaluated on the locked 1996 holdout.

Results:

- Total 1996 claims: 4,083.
- Fraud cases: 213.
- Investigation capacity: 205 claims.
- Fraud cases detected in the top 5%: 0.
- Average Precision: 0.0449.
- ROC-AUC: 0.4752.

The model did not demonstrate reliable temporal generalization.

Final decision: NOT DEPLOYABLE.

## Interpretation

The deterioration between 1995 and 1996 highlights the limitations of selecting models using historical validation performance alone.

Potential explanations include changes in feature distributions, changes in relationships between features and fraud, sampling variability, and limitations in feature availability.

These remain hypotheses rather than established causal explanations.

The 1996 test cannot be reused for tuning or selecting a replacement model.

## Explainability

Training-only model-agnostic SHAP analysis provides an illustrative view of the selected model.

The limited explanation sample cannot establish global feature importance, causality, or the reason for the 1996 failure.

## Economic Implications

FraudLens includes a hypothetical investigation-budget simulator.

Its financial outputs represent assumed scenarios, not observed economic benefits of the selected SVM.

No operational return on investment has been demonstrated.

## Governance and Limitations

The research identifies important deployment barriers:

- Unsuccessful temporal generalization.
- Incomplete verification of scoring-time feature availability.
- Potential post-claim information leakage.
- Historical data that may not reflect contemporary portfolios.
- No independently validated economic benefit.

Nine local quality-gate tests confirmed the consistency of frozen research artifacts, not the predictive validity of the model.

## Final Conclusion

FraudLens demonstrates that building a machine learning model is not equivalent to building a reliable decision-support system.

The project's contribution is its transparent temporal evaluation, explicit recognition of model failure, and separation of scientific evidence from hypothetical business scenarios.

The selected model must not be deployed for real-world insurance claim decisions.

## Future Research

Future research should investigate temporal distribution changes, improve feature-timing documentation, and develop alternative models under a newly defined evaluation protocol with a new independent holdout.

The original 1996 test results must remain unchanged.
