# Classical model and PyTorch MLP follow-up

This follow-up compares research models retrospectively. The original
[locked SVM result](10_final_test_report.md) remains the basis for the
**NOT DEPLOYABLE** decision. An independent confirmation of the revised design
requires a new time period.

## Reproduce

With the authorized CSV in `data/raw/`, run from the repository root.

```sh
uv sync --extra neural
OMP_NUM_THREADS=1 uv run --extra neural python scripts/25_classical_mlp.py
uv run python -m unittest discover -s tests
```

The thread cap avoids a native OpenMP crash observed with PyTorch and XGBoost
on macOS. Use the same environment to start the Python kernel for the
[notebook](../notebooks/25_classical_mlp.ipynb). The separate
`scripts/24_label_audit.py` also requires the signed-off SVM artifact to
verify the original ranking. The follow-up builds its own local artifacts from
the CSV and checks that both produce matching scores after a fresh-process
reload.

## Comparison design

- Fit on 1994 and select on 1995. Include every month in the main comparison.
  The revised 1996 comparison is retrospective because the year was examined
  during the investigation of the original model failure.
- Use the same ten features and training-only preprocessing for logistic
  regression, XGBoost and the MLP. The five remaining calendar fields in the
  frozen feature list are excluded. XGBoost runs with the calendar fields and
  with `Fault` as separate 1995 sensitivities, outside candidate selection.
- Classical diagnostics use expanding 1994 training windows and the next three
  months for evaluation. The model selection rule on 1995 maximizes recorded
  frauds found at 5% review capacity and breaks ties with AP. The same rule
  chooses the original MLP checkpoints and configuration. The AP checkpoint
  experiment is a 1995-only sensitivity.
- Compare both selected models at 100 claims and at the top 5%, rounding the
  review count up. The paired 95% bootstrap resamples whole accident months and
  recomputes the ranking from the same resampled claims for both models.
  Twelve months give limited information about uncertainty across future periods.
- The dummy model has constant scores. Its top-k row follows input order,
  so use prevalence times the budget for the expected random-review count.
- Evaluate the subset outside January–March and December 1996 as a sensitivity.
  These months were identified from recorded label rates, which do not directly
  measure investigation coverage.

## MLP experiments

One hidden layer of 32 ReLU units provides capacity for interactions among the
encoded features while keeping the network small for 6,142 training claims
and 409 recorded frauds. Adam uses a learning rate of 0.001 as a standard
starting point and batches of 128, giving 48 updates per epoch and avoiding
very small batches with few positives. These settings were held fixed across
runs. The final linear unit emits one logit per claim. Binary cross-entropy
with logits trains on those logits, and sigmoid converts them to scores.
The weighted configuration multiplies the positive loss term by 5,733 / 409,
about 14.0. All runs keep the natural class distribution and use the same five
seeds. The original configurations train for at most 80 epochs with patience 10.

Average precision (AP) summarizes the precision–recall curve across ranking
thresholds and focuses attention on recorded positives in an imbalanced
sample. Frauds in the top 5% measures the count the review team can find at
its operating capacity. The 1995 budget is 260 claims and the 1996 budget is 205.

### Experiment diary

| Experiment | Observation | Hypothesis | Action | Result | Conclusion |
|---|---|---|---|---|---|
| Baseline | Seed 43 kept epoch 3, while validation loss fell from 0.219 there to 0.207 at epoch 13. Seed 42 kept epoch 79. | A small unweighted model can produce a useful reference ranking despite seed-to-seed variation. | Train without weighting or weight decay and checkpoint by top-5% count, breaking ties with AP. | The ensemble found 42 of the 1995 recorded frauds at 5% and reached AP 0.115. Members found 38–43. | Use this as the original ensemble reference and show member results alongside it. |
| Weighted BCE | Seed 44's weighted training loss kept falling while validation loss rose after about epoch 11. | Giving rare positives more influence may improve the ranking at review capacity. | Set the positive loss weight to the 1994 negative-to-positive ratio. | Members found 34–45 and the ensemble found 37 with AP 0.111. Brier loss rose to 0.201 on the raw sigmoid scores. | The yield overlaps the baseline seed spread. The uncalibrated weighted scores had poorer probability accuracy on 1995. |
| Weight decay | Seed 44 kept epoch 4 even as validation loss fell from 0.212 to 0.206 by epoch 14. | An L2 penalty may improve 1995 ranking by limiting weight growth. | Set Adam weight decay to 0.001 with unweighted BCE. | Members found 38–43 and the ensemble found 41 with AP 0.107. | The observed yield difference fits within seed variation. |
| AP checkpoint sensitivity | Eight of the 15 original runs kept epochs 1–6 and stopped at epochs 11–16. Several still showed falling validation loss. | AP and longer patience may allow ranking improvements beyond the first top-260 plateau. | Re-run the same five unweighted seeds with validation AP and patience 20, holding other settings fixed. | Checkpoints changed from 79, 3, 11, 6, 4 to 78, 5, 65, 5, 76 in seed order. Member yield changed from 38–43 to 37–47. Ensemble yield rose from 42 to 51 and AP from 0.115 to 0.124 on 1995. | The checkpoint metric and patience changed together, so their individual effects are unknown. Seeds 42, 44 and 46 reached the 80-epoch cap before patience expired, with late AP fluctuations. A higher cap could affect checkpoint choice. |

The baseline remains the final MLP because using the AP result to switch checkpoint rules would tune that rule on the same 1995 claims used for selection.

The original ensemble counts of 42, 37 and 41 are within the observed
seed-to-seed variability. The five seeds provide a descriptive spread and
share the same validation claims. See the [executed notebook](../notebooks/25_classical_mlp.ipynb)
for individual checkpoints, counts and curves.

### Troubleshooting diary

| Problem | Observation | Hypothesis | Action | Result | Conclusion |
|---|---|---|---|---|---|
| macOS OpenMP crash | The process crashed when running PyTorch and XGBoost together. | The native OpenMP runtimes were conflicting with multiple threads. | Set `OMP_NUM_THREADS=1` before importing either library. | The full pipeline completed, including the fresh-process reload. | Start the notebook kernel or script with the cap in place on macOS. |
| Early stopping | The top-260 count is discrete and sensitive to a few rank swaps. Weighted seed 44 selected epoch 77 while validation loss rose from about 1.07 near epoch 11 to 1.17 at the checkpoint and 1.19 at the stop. | Capacity-based selection can retain a checkpoint with overfitting in the loss and can stop while BCE is improving. | Inspect each seed separately and run the AP checkpoint experiment described above. | AP and longer patience moved three of five baseline checkpoints to epoch 65 or later, and two still selected epoch 5. | Report rank and loss curves together. The weighted loss pattern indicates overfitting in BCE even though its capacity metric improved. |

The [comparison metrics](../reports/25_classical_mlp_metrics.csv),
[epoch logs](../reports/25_mlp_training_curves.csv) and
[paired intervals](../reports/25_paired_bootstrap.csv) provide the reported values.
MLflow records each MLP seed under `FraudLens MLP`, with settings, per-epoch
metrics, a checkpoint and its fitted preprocessor. The separate
`FraudLens Classical` experiment logs the temporal folds, 1995 candidates,
calendar and fault sensitivities, dummy baseline and post-hoc refit. Each run
stores the fit and evaluation periods, features, estimator parameters,
ranking and probability metrics, and fitted pipeline. Run
`uv run mlflow ui --backend-store-uri sqlite:///mlflow.db` from the repository root.

## 1996 results and recommendation

| Model | Fit years | Frauds in first 100 | Frauds in first 205 | AP |
|---|---|---:|---:|---:|
| Original locked SVM | 1994 | — | 0 | 0.045 |
| Single XGBoost | 1994 | 14 | 19 | 0.087 |
| Five-seed MLP probability average | 1994 | 8 | 19 | 0.085 |
| XGBoost post-hoc refit | 1994–1995 | 15 | 23 | 0.096 |

The single-seed MLP scores at 5% were 19, 16, 19, 19 and 18 for seeds
42–46. Their top-100 counts were 11, 9, 10, 9 and 8. The comparison measures
the two actual scoring recipes, one XGBoost and one five-seed average.
It cannot isolate the effect of architecture from ensembling. The 1996
follow-up and refit are retrospective because that year had already been
examined during the locked SVM investigation. The refit uses the same
XGBoost settings, fits preprocessing again on 1994–1995 and keeps 1996
out of fitting.

**Use the 1994-only XGBoost served by the API for the next independent validation.** We selected it on held-out 1995 claims and can evaluate the same fitted model on a new period. The refit’s 23 versus 19 at 5% is a retrospective result on the already-examined 1996 claims.
The primary 5% result ties at 19, with a paired 95% month-bootstrap interval
of −4 to +6 frauds for MLP minus XGBoost. XGBoost finds 14 versus 8 at 100
reviews and needs one fitted model to score a claim. The median baseline
MLP run took about 0.23 s locally excluding MLflow overhead, so fitting cost
is too small to drive the choice. The
[retrospective diagnostics](../reports/25_retrospective_diagnostics.csv)
show calibration bins and performance by accident month and base policy.
All results use recorded fraud labels.

The [monthly monitoring simulation](../reports/25_monitoring_monthly.csv)
compares each month's volume at a fixed 1995 score cutoff against a 5% review
budget. Ties are included at the cutoff, so its flagged volume can exceed the
exact top-k budget even in 1995. A recorded-positive rate under 1% is an
illustrative trigger to review label capture and label maturity. The
[score drift report](../reports/25_monitoring_score_drift.csv) gives
1995-to-1996 KS and PSI for both selected models.

The [SHAP summary](../reports/25_retrospective_shap.csv) uses a deterministic
sample of 256 claims and reports mean absolute attribution by encoded
feature. Classical attributions explain log-odds. MLP attributions explain
ensemble probabilities, so compare feature order within each model. The
[disagreement report](../reports/25_retrospective_disagreements.csv) counts
overlap, recorded positives and concentration in low-rate months at the
5% capacity without exporting individual claims.
The models agree on 165 of the 205 claims each would review. Those shared
claims account for 17 recorded frauds. Each model's 40 unique selections
account for two additional recorded frauds, with 11 claims from the low-rate
months in each group.
