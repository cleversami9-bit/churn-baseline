"""Models, metrics and the export used by the browser demo."""
from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             brier_score_loss, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import BINARY, CATEGORICAL, NUMERIC


def preprocess() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ("bin", "passthrough", BINARY),
    ])


def build_logistic(C: float = 1.0) -> Pipeline:
    return Pipeline([("prep", preprocess()),
                     ("clf", LogisticRegression(max_iter=2000, C=C, random_state=0))])


def build_boosting() -> Pipeline:
    return Pipeline([("prep", preprocess()),
                     ("clf", GradientBoostingClassifier(random_state=0))])


def score(y_true, y_pred, y_proba) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_proba)), 4),
        "brier": round(float(brier_score_loss(y_true, y_proba)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def threshold_sweep(y_true, y_proba, thresholds=(0.2, 0.3, 0.4, 0.5, 0.6)) -> list[dict]:
    y_proba = np.asarray(y_proba, dtype=float)
    rows = []
    for t in thresholds:
        pred = (y_proba >= t).astype(int)
        rows.append({
            "threshold": t,
            "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
            "flagged_rate": round(float(pred.mean()), 4),
        })
    return rows


def export_for_browser(pipeline: Pipeline) -> dict:
    """Flatten a fitted logistic pipeline into plain numbers a browser can use.

    Only works for the logistic model: the score is a linear combination of
    scaled numerics, one-hot columns and the binary feature, so the whole
    pipeline reduces to an intercept plus one coefficient per possible value.
    """
    prep = pipeline.named_steps["prep"]
    clf = pipeline.named_steps["clf"]
    if not isinstance(clf, LogisticRegression):
        raise TypeError("export_for_browser only supports LogisticRegression")
    names = list(prep.get_feature_names_out())
    coefficients = dict(zip(names, clf.coef_[0].tolist()))

    scaler = prep.named_transformers_["num"]
    numeric = []
    for column, mean, scale in zip(NUMERIC, scaler.mean_, scaler.scale_):
        numeric.append({"name": column, "mean": float(mean),
                        "scale": float(scale),
                        "coef": float(coefficients[f"num__{column}"])})

    encoder = prep.named_transformers_["cat"]
    categorical = []
    for column, values in zip(CATEGORICAL, encoder.categories_):
        categorical.append({
            "name": column,
            "values": [{"value": str(v), "coef": float(coefficients[f"cat__{column}_{v}"])}
                       for v in values],
        })

    binary = [{"name": column, "coef": float(coefficients[f"bin__{column}"])}
              for column in BINARY]

    return {"intercept": float(clf.intercept_[0]), "numeric": numeric,
            "categorical": categorical, "binary": binary}


def predict_from_export(export: dict, row: dict) -> float:
    """The same arithmetic the demo page does, in Python, for cross-checking."""
    z = export["intercept"]
    for item in export["numeric"]:
        z += item["coef"] * (float(row[item["name"]]) - item["mean"]) / item["scale"]
    for item in export["categorical"]:
        value = str(row[item["name"]])
        match = [v for v in item["values"] if v["value"] == value]
        if not match:
            raise ValueError(f"unknown value {value!r} for {item['name']}")
        z += match[0]["coef"]
    for item in export["binary"]:
        z += item["coef"] * float(row[item["name"]])
    return float(1.0 / (1.0 + np.exp(-z)))
