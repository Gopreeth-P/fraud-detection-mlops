# Results (held-out, later-in-time test set)

Split: time-ordered 60/20/20, Time dropped, deduped. Threshold and hyperparameters chosen on validation only.
Test set: 56746 transactions, 74 frauds. Model version: `v1-5b24b33a`.

| Metric | XGBoost | Logistic regression baseline |
|---|---|---|
| Test PR-AUC | 0.704 (95% CI 0.581-0.821) | 0.696 (95% CI 0.586-0.795) |
| Test ROC-AUC | 0.976 | - |
| Recall at precision >= 0.90 | 0.676 | - |
| Precision at threshold | 0.532 | - |
| Recall at threshold | 0.797 | - |
| Expected cost at threshold (FP cost 5) | 2658 | - |
| Flags per 10k transactions | 19.6 | - |

Paired bootstrap (2000 resamples, same indices for both models, 0 skipped for no positives):
PR-AUC difference XGBoost - LR = +0.013 (95% CI -0.075 to +0.095); XGBoost ahead in 63% of resamples.

Chosen params: `{"max_depth": 6, "n_estimators": 400, "learning_rate": 0.1, "eval_metric": "aucpr", "tree_method": "hist", "random_state": 42, "n_jobs": 1}`; validation PR-AUC 0.779.

Validation cost curve: minimum cost 4032; over thresholds in [0.003, 0.5] cost ranges 4032 to 4755; with no model (all fraud missed) cost is 12231.

At threshold t=0.0074 — a cost-optimal ranking cutoff under Amount-weighted miss cost vs a flat review cost of 5, not a calibrated probability — the model catches 80% of fraud on the later-in-time test set while flagging 20 per 10k transactions.

## Caveats

- Only 74 frauds in the test set, so confidence intervals are wide.
- The logistic regression baseline is statistically tied with XGBoost (see paired difference CI above).
- Scores are not calibrated at low values; the threshold is a ranking cutoff, not a probability.
- Hyperparameters and threshold were chosen on 57 validation frauds; differences between configs are within noise.
- The iid bootstrap ignores temporal dependence between transactions.
- The model is not refit on train+val.
