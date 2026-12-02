"""Train the fraud model with a time-ordered, leakage-free evaluation.

- exact duplicates dropped, sorted by Time, 60/20/20 time-ordered split
- Time is NOT a feature (not available at serving time)
- grid search + threshold selection on VALIDATION only; TEST reported once
"""
import hashlib
import itertools
import json
import os
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from src.data import FEATURES, load_data, time_split  # noqa: E402

DATA_PATH = os.path.join(ROOT, "data", "creditcard.csv")
MODEL_DIR = os.path.join(ROOT, "models")

# Cost of a false positive = fixed manual-review cost (currency units).
# Cost of a false negative = the Amount of the missed fraudulent transaction.
FP_COST = 5.0
GRID = {"max_depth": [4, 6, 8], "n_estimators": [200, 400]}
LEARNING_RATE = 0.1
N_JOBS = 1
N_BOOT = 2000
SPLIT_DESC = "time-ordered 60/20/20, Time dropped, deduped"


def expected_cost(y, flagged, amount) -> float:
    y = np.asarray(y).astype(bool)
    flagged = np.asarray(flagged).astype(bool)
    fn = float(np.asarray(amount)[y & ~flagged].sum())
    fp = int((~y & flagged).sum())
    return fn + FP_COST * fp


def cost_by_threshold(y, score, amount):
    """Exact cost for every candidate threshold (flag score >= t).

    Returns (thresholds, costs), thresholds sorted descending, via cumulative sums.
    """
    y = np.asarray(y).astype(bool)
    score = np.asarray(score)
    amount = np.asarray(amount, dtype=float)
    order = np.argsort(-score, kind="stable")
    s, yy, aa = score[order], y[order], amount[order]
    fp = np.cumsum(~yy)
    fn_amt = amount[y].sum() - np.cumsum(np.where(yy, aa, 0.0))
    last = np.r_[s[:-1] != s[1:], True]  # end of each tie group
    return s[last], fn_amt[last] + FP_COST * fp[last]


def choose_threshold(y, score, amount):
    """Exact min-cost threshold; ties go to the higher threshold. Returns (t, note)."""
    t, c = cost_by_threshold(y, score, amount)
    i = int(np.argmin(c))  # t is descending, argmin returns first (highest) minimum
    band = (t >= 0.003) & (t <= 0.5)
    note = {
        "min_cost": float(c[i]),
        "min_cost_threshold": float(t[i]),
        "cost_range_over_thresholds_0.003_0.5": [float(c[band].min()), float(c[band].max())]
        if band.any() else None,
        "cost_no_model": float(np.asarray(amount, dtype=float)[np.asarray(y).astype(bool)].sum()),
    }
    return float(t[i]), note


def bootstrap(y, score_a, score_b, n=N_BOOT, seed=42):
    """iid bootstrap of PR-AUC for two score vectors with the SAME resampled indices."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    a_vals, b_vals, skipped = [], [], 0
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            skipped += 1
            continue
        a_vals.append(average_precision_score(y[idx], score_a[idx]))
        b_vals.append(average_precision_score(y[idx], score_b[idx]))
    a_vals, b_vals = np.array(a_vals), np.array(b_vals)
    d = a_vals - b_vals
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    print(f"bootstrap: {len(d)} used, {skipped} skipped (no positives)")
    return {
        "n_resamples": n, "n_skipped": skipped, "seed": seed,
        "xgb_ci95": ci(a_vals), "lr_ci95": ci(b_vals),
        "diff_mean": float(d.mean()), "diff_ci95": ci(d),
        "frac_diff_gt_0": float((d > 0).mean()),
    }


def recall_at_precision(y, score, min_precision=0.90) -> float:
    p, r, _ = precision_recall_curve(y, score)
    ok = p >= min_precision
    return float(r[ok].max()) if ok.any() else 0.0


def evaluate(y, score, amount, threshold) -> dict:
    y = np.asarray(y)
    flagged = score >= threshold
    tp = int((flagged & (y == 1)).sum())
    m = {
        "pr_auc": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        "recall_at_precision_0.90": recall_at_precision(y, score),
        "precision_at_threshold": tp / max(int(flagged.sum()), 1),
        "recall_at_threshold": tp / max(int(y.sum()), 1),
        "expected_cost": expected_cost(y, flagged, amount),
        "flags_per_10k": float(flagged.mean() * 10000),
        "n_frauds": int(y.sum()),
        "n_rows": int(len(y)),
    }
    return m


def git_sha() -> str:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL
        ).decode().strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=ROOT, stderr=subprocess.DEVNULL
        ).decode().strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def main():
    df = load_data(DATA_PATH)
    train, val, test = time_split(df)
    n = len(df)
    Xtr, ytr = train[FEATURES], train["Class"]
    Xva, yva = val[FEATURES], val["Class"]
    Xte, yte = test[FEATURES], test["Class"]
    print(f"rows after dedupe: {n}  train/val/test = {len(train)}/{len(val)}/{len(test)}")
    print(f"frauds train/val/test = {ytr.sum()}/{yva.sum()}/{yte.sum()}")

    best = None
    for depth, n_est in itertools.product(GRID["max_depth"], GRID["n_estimators"]):
        m = XGBClassifier(max_depth=depth, n_estimators=n_est, learning_rate=LEARNING_RATE,
                          eval_metric="aucpr", tree_method="hist", random_state=42,
                          n_jobs=N_JOBS)
        m.fit(Xtr, ytr)
        ap = average_precision_score(yva, m.predict_proba(Xva)[:, 1])
        print(f"  depth={depth} n_estimators={n_est} val PR-AUC={ap:.4f}")
        if best is None or ap > best[0]:
            best = (ap, depth, n_est, m)
    _, depth, n_est, model = best
    params = {"max_depth": depth, "n_estimators": n_est, "learning_rate": LEARNING_RATE,
              "eval_metric": "aucpr", "tree_method": "hist", "random_state": 42,
              "n_jobs": N_JOBS}

    sva = model.predict_proba(Xva)[:, 1]
    ste = model.predict_proba(Xte)[:, 1]
    threshold, cost_note = choose_threshold(yva.values, sva, val["Amount"].values)
    val_metrics = evaluate(yva, sva, val["Amount"].values, threshold)
    test_metrics = evaluate(yte, ste, test["Amount"].values, threshold)

    base = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    base.fit(Xtr, ytr)
    lr_scores = base.predict_proba(Xte)[:, 1]
    baseline_pr = float(average_precision_score(yte, lr_scores))
    boot = bootstrap(yte.values, ste, lr_scores)
    test_metrics["pr_auc_ci95"] = boot["xgb_ci95"]

    print("params:", params, "threshold:", round(threshold, 6))
    print("cost note:", json.dumps(cost_note))
    print("VAL :", json.dumps(val_metrics, indent=1))
    print("TEST:", json.dumps(test_metrics, indent=1))
    print("baseline LR test PR-AUC:", round(baseline_pr, 4))
    print("bootstrap:", json.dumps(boot))

    sha = git_sha()
    now = datetime.now(timezone.utc)
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, "model.json")
    meta_path = os.path.join(MODEL_DIR, "model_meta.json")
    model.save_model(model_path)
    with open(model_path, "rb") as f:
        version = "v1-" + hashlib.sha256(f.read()).hexdigest()[:8]
    meta = {
        "model_version": version, "git_sha": sha, "trained_at": now.isoformat(),
        "xgboost_version": xgboost.__version__, "sklearn_version": sklearn.__version__,
        "n_jobs": N_JOBS,
        "threshold": threshold, "fp_cost": FP_COST, "feature_names": FEATURES,
        "params": params, "val_metrics": val_metrics, "test_metrics": test_metrics,
        "baseline_test_pr_auc": baseline_pr, "baseline_test_pr_auc_ci95": boot["lr_ci95"],
        "paired_bootstrap": boot, "cost_curve_note": cost_note,
        "n_train": len(train), "n_val": len(val), "n_test": len(test),
        "split": SPLIT_DESC,
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    lo, hi = boot["xgb_ci95"]
    llo, lhi = boot["lr_ci95"]
    dlo, dhi = boot["diff_ci95"]
    t = test_metrics
    nr = cost_note
    rng_lo, rng_hi = nr["cost_range_over_thresholds_0.003_0.5"] or (float("nan"),) * 2
    md = f"""# Results (held-out, later-in-time test set)

Split: {SPLIT_DESC}. Threshold and hyperparameters chosen on validation only.
Test set: {t['n_rows']} transactions, {t['n_frauds']} frauds. Model version: `{version}`.

| Metric | XGBoost | Logistic regression baseline |
|---|---|---|
| Test PR-AUC | {t['pr_auc']:.3f} (95% CI {lo:.3f}-{hi:.3f}) | {baseline_pr:.3f} (95% CI {llo:.3f}-{lhi:.3f}) |
| Test ROC-AUC | {t['roc_auc']:.3f} | - |
| Recall at precision >= 0.90 | {t['recall_at_precision_0.90']:.3f} | - |
| Precision at threshold | {t['precision_at_threshold']:.3f} | - |
| Recall at threshold | {t['recall_at_threshold']:.3f} | - |
| Expected cost at threshold (FP cost {FP_COST:g}) | {t['expected_cost']:.0f} | - |
| Flags per 10k transactions | {t['flags_per_10k']:.1f} | - |

Paired bootstrap ({boot['n_resamples']} resamples, same indices for both models, {boot['n_skipped']} skipped for no positives):
PR-AUC difference XGBoost - LR = {boot['diff_mean']:+.3f} (95% CI {dlo:+.3f} to {dhi:+.3f}); XGBoost ahead in {boot['frac_diff_gt_0']*100:.0f}% of resamples.

Chosen params: `{json.dumps(params)}`; validation PR-AUC {val_metrics['pr_auc']:.3f}.

Validation cost curve: minimum cost {nr['min_cost']:.0f}; over thresholds in [0.003, 0.5] cost ranges {rng_lo:.0f} to {rng_hi:.0f}; with no model (all fraud missed) cost is {nr['cost_no_model']:.0f}.

At threshold t={threshold:.4f} — a cost-optimal ranking cutoff under Amount-weighted miss cost vs a flat review cost of {FP_COST:g}, not a calibrated probability — the model catches {t['recall_at_threshold']*100:.0f}% of fraud on the later-in-time test set while flagging {t['flags_per_10k']:.0f} per 10k transactions.

## Caveats

- Only {t['n_frauds']} frauds in the test set, so confidence intervals are wide.
- The logistic regression baseline is statistically tied with XGBoost (see paired difference CI above).
- Scores are not calibrated at low values; the threshold is a ranking cutoff, not a probability.
- Hyperparameters and threshold were chosen on {val_metrics['n_frauds']} validation frauds; differences between configs are within noise.
- The iid bootstrap ignores temporal dependence between transactions.
- The model is not refit on train+val.
"""
    with open(os.path.join(MODEL_DIR, "metrics.md"), "w") as f:
        f.write(md)
    print("saved", model_path, meta_path)

    try:
        import mlflow
        mlflow.set_tracking_uri(f"sqlite:///{os.path.join(ROOT, 'mlflow.db')}")
        mlflow.set_experiment("fraud-detection")
        with mlflow.start_run(run_name=version):
            mlflow.log_params({**params, "threshold": threshold, "fp_cost": FP_COST,
                               "model_version": version})
            mlflow.log_metric("val_pr_auc", val_metrics["pr_auc"])
            for k, v in test_metrics.items():
                if isinstance(v, (int, float)):
                    mlflow.log_metric(f"test_{k}", v)
            mlflow.log_metric("test_pr_auc_ci_lo", lo)
            mlflow.log_metric("test_pr_auc_ci_hi", hi)
            mlflow.log_metric("baseline_test_pr_auc", baseline_pr)
            mlflow.log_artifact(model_path)
            mlflow.log_artifact(meta_path)
    except Exception as e:  # MLflow must never break training
        print("MLflow logging skipped:", e)


if __name__ == "__main__":
    main()
