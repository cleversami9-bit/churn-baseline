"""Train, cross-validate, calibrate-check, export and document the churn model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split

from .data import FEATURES, TARGET, dataset_summary, load_frame, split_xy
from .model import (build_boosting, build_logistic, export_for_browser, score,
                    threshold_sweep)


def cross_validate(factory, X, y, folds: int = 5, seed: int = 0) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score

    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    aucs, prs = [], []
    for train_idx, test_idx in skf.split(X, y):
        model = factory()
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        proba = model.predict_proba(X.iloc[test_idx])[:, 1]
        aucs.append(roc_auc_score(y.iloc[test_idx], proba))
        prs.append(average_precision_score(y.iloc[test_idx], proba))
    return {"roc_auc_mean": round(float(np.mean(aucs)), 4),
            "roc_auc_std": round(float(np.std(aucs)), 4),
            "pr_auc_mean": round(float(np.mean(prs)), 4),
            "folds": folds,
            "per_fold_roc_auc": [round(float(a), 4) for a in aucs]}


def model_card(report: dict) -> str:
    holdout = report["holdout"]
    cv = report["cross_validation"]["logistic"]
    return f"""# Model card — Telco churn

## What this model is

A logistic regression that estimates the probability a telecom customer
churns. Input: {len(FEATURES)} features from the IBM Telco Customer Churn
dataset (tenure, monthly and total charges, contract type, internet service,
payment method, support and security add-ons, paperless billing, partner,
dependents, senior citizen). Output: one probability.

## Data

- Source: IBM Telco Customer Churn public sample, {report['dataset']['rows']} rows,
  downloaded by `fetch_data.py` (sha256 {report['dataset']['sha256'][:16]}…).
- Base rate: {report['dataset']['churn_rate']:.1%} of customers churned.
- Split: {int((1 - report['test_size']) * 100)}% train / {int(report['test_size'] * 100)}% test,
  stratified on the label, seed {report['seed']}.
- `TotalCharges` arrives as text with 11 blanks (zero-tenure customers); those are
  filled with 0.0. No other cleaning, no row dropped.

## Measured performance

5-fold stratified cross-validation on the training split:

| ROC AUC | PR AUC |
| --- | --- |
| {cv['roc_auc_mean']:.3f} ± {cv['roc_auc_std']:.3f} | {cv['pr_auc_mean']:.3f} |

Held-out test split ({holdout['rows']} rows) at the tuned threshold
{report['threshold']}:

| ROC AUC | PR AUC | Brier | accuracy | precision | recall | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| {holdout['roc_auc']:.3f} | {holdout['pr_auc']:.3f} | {holdout['brier']:.3f} | {holdout['accuracy']:.3f} | {holdout['precision']:.3f} | {holdout['recall']:.3f} | {holdout['f1']:.3f} |

## Intended use and limits

- Intended for ranking customers by churn risk so a retention team can look at
  the top of the list first. Not for denying service, pricing individuals, or
  any automated decision about a person.
- Trained on one telecom's sample from one period. It will not transfer to
  another market without re-fitting, and the 7,043 rows are far too few to
  claim generalisation.
- Known bias: the dataset is a single company's customers; the "senior citizen"
  flag and payment method carry real-world correlation with protected
  characteristics. Treat any per-group deployment with care and measure it
  first.
- No drift monitoring, no fairness audit, no probability recalibration beyond
  the Brier score reported above.
"""


def choose_threshold(y_true, y_proba) -> float:
    """Pick the threshold with the best F1 on out-of-fold predictions."""
    from sklearn.metrics import f1_score

    best, best_f1 = 0.5, -1.0
    for t in np.arange(0.20, 0.71, 0.01):
        f1 = f1_score(y_true, (y_proba >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best, best_f1 = float(round(t, 2)), f1
    return best


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Train the Telco churn model.")
    p.add_argument("--csv", default=None)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--model-out", default="models/churn.joblib")
    p.add_argument("--report-out", default="reports/metrics.json")
    p.add_argument("--export-out", default="docs/model.json")
    p.add_argument("--card-out", default="MODEL_CARD.md")
    args = p.parse_args(argv)

    import hashlib

    csv_path = args.csv or str(Path(__file__).resolve().parents[1] / "data" / "telco_churn.csv")
    frame = load_frame(csv_path)
    X, y = split_xy(frame)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=args.seed)

    report = {
        "dataset": {**dataset_summary(frame),
                    "sha256": hashlib.sha256(Path(csv_path).read_bytes()).hexdigest()},
        "seed": args.seed,
        "test_size": args.test_size,
        "cross_validation": {
            "logistic": cross_validate(build_logistic, X_train, y_train, args.folds, args.seed),
            "boosting": cross_validate(build_boosting, X_train, y_train, args.folds, args.seed),
        },
    }

    # Out-of-fold probabilities on the training split, used only to pick a threshold.
    from sklearn.model_selection import cross_val_predict
    oof = cross_val_predict(build_logistic(), X_train, y_train, cv=5,
                            method="predict_proba", n_jobs=1)[:, 1]
    threshold = choose_threshold(y_train.values, oof)
    report["threshold"] = threshold

    model = build_logistic()
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    report["holdout"] = score(y_test, (proba >= threshold).astype(int), proba)
    report["holdout"]["rows"] = int(len(y_test))
    report["threshold_sweep"] = threshold_sweep(y_test.values, proba)

    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES, "threshold": threshold}, args.model_out)

    Path(args.export_out).parent.mkdir(parents=True, exist_ok=True)
    export = export_for_browser(model)
    export["threshold"] = threshold
    export["holdout_roc_auc"] = report["holdout"]["roc_auc"]
    Path(args.export_out).write_text(json.dumps(export, indent=1), encoding="utf-8")

    Path(args.report_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    Path(args.card_out).write_text(model_card(report), encoding="utf-8")

    print(json.dumps({k: report[k] for k in ("dataset", "cross_validation", "threshold", "holdout")},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
