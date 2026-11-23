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
  chooses MLP checkpoints and the MLP configuration.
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

The network has one hidden layer of 32 ReLU units and one output logit.
Adam uses a learning rate of 0.001, batches of 128, up to 80 epochs and
patience of 10. All three configurations use the same five seeds. Selection
and final scoring use the average of the five checkpoint probabilities.

| Observation | Hypothesis | Action |
|---|---|---|
| The sample is small and positives are rare | A small MLP can provide a reference at fixed review capacity | Train with unweighted BCE and no weight decay |
| Positive rows contribute little to the unweighted loss | Upweighting may improve ranking, while changing probability calibration | Set `pos_weight` from the 1994 negative-to-positive ratio |
| A network can fit historical patterns that do not generalize | Weight decay may improve 1995 ranking | Add Adam weight decay of 0.001 to the unweighted setup |

See the [comparison metrics](../reports/25_classical_mlp_metrics.csv),
[epoch logs](../reports/25_mlp_training_curves.csv) and
[paired intervals](../reports/25_paired_bootstrap.csv). The notebook plots
losses and ranking metrics. Training duration depends on the machine.

### Experiment results

| Configuration | 1995 positives in top 260 | 1995 AP | 1995 Brier |
|---|---:|---:|---:|
| Unweighted baseline | 42 | 0.115 | 0.0531 |
| Weighted loss | 37 | 0.111 | 0.2011 |
| Weight decay | 41 | 0.107 | 0.0533 |

The unweighted baseline led at the review capacity. Class weighting reduced
top-5% yield and increased Brier loss. Weight decay also reduced yield in this
experiment. The XGBoost calendar sensitivity reduced yield from 42 to 24 on
1995. Adding `Fault` increased AP from 0.121 to 0.149 but reduced yield to 39.

## Retrospective results on 1996

| Model | Recorded frauds in first 100 | Recorded frauds in first 205 | Missed at 5% | Reviewed without recorded fraud at 5% |
|---|---:|---:|---:|---:|
| XGBoost | 14 | 19 | 194 | 186 |
| Five-seed MLP ensemble | 8 | 19 | 194 | 186 |

At 5% the paired interval for MLP minus XGBoost is −4 to +6 recorded frauds.
The observed tie leaves no evidence of an MLP advantage at the primary
capacity on this sample. The [retrospective diagnostics](../reports/25_retrospective_diagnostics.csv)
show calibration bins and performance by accident month and base policy.
All rates and metrics are relative to the recorded label.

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
