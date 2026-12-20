"""Train, cross-validate and save the churn model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split

from .data import FEATURES, TARGET, make_dataset
from .model import build_forest, build_logistic, score


def cross_validate(factory, X, y, folds: int = 5, seed: int = 0) -> dict:
    """Stratified k-fold ROC AUC: mean and spread across folds."""
    from sklearn.metrics import roc_auc_score

    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    aucs = []
    for train_idx, test_idx in skf.split(X, y):
        model = factory()
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        proba = model.predict_proba(X.iloc[test_idx])[:, 1]
        aucs.append(roc_auc_score(y.iloc[test_idx], proba))
    return {"roc_auc_mean": round(float(np.mean(aucs)), 4),
            "roc_auc_std": round(float(np.std(aucs)), 4),
            "folds": folds, "per_fold": [round(float(a), 4) for a in aucs]}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Train the churn baseline.")
    p.add_argument("--rows", type=int, default=4000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--model-out", default="models/churn.joblib")
    p.add_argument("--report-out", default="reports/metrics.json")
    args = p.parse_args(argv)

    frame = make_dataset(n=args.rows, seed=args.seed)
    X, y = frame[FEATURES], frame[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=args.seed)

    report = {"rows": len(frame), "churn_rate": round(float(y.mean()), 4),
              "features": FEATURES, "cross_validation": {}}

    for name, factory in (("logistic", build_logistic), ("random_forest", build_forest)):
        report["cross_validation"][name] = cross_validate(factory, X_train, y_train,
                                                          folds=args.folds, seed=args.seed)

    model = build_logistic()
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    report["holdout"] = score(y_test, (proba >= 0.5).astype(int), proba)
    report["holdout"]["rows"] = int(len(y_test))

    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    import joblib
    joblib.dump({"model": model, "features": FEATURES}, args.model_out)

    Path(args.report_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
