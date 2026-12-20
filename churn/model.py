"""Two models and the metrics used to compare them."""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import FEATURES

NUMERIC = ["tenure_months", "monthly_charges", "support_calls", "late_payments"]
CATEGORICAL = ["plan", "contract", "channel"]


def _preprocess() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("bool", "passthrough", ["autopay"]),
    ])


def build_logistic() -> Pipeline:
    """The baseline: a linear model, which is what you compare everything to."""
    return Pipeline([
        ("prep", _preprocess()),
        ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=0)),
    ])


def build_forest(n_estimators: int = 200) -> Pipeline:
    return Pipeline([
        ("prep", _preprocess()),
        ("clf", RandomForestClassifier(n_estimators=n_estimators, min_samples_leaf=5,
                                       random_state=0, n_jobs=-1)),
    ])


def score(y_true, y_pred, y_proba) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
