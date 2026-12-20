import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from churn.data import FEATURES, TARGET, churn_probability, make_dataset
from churn.model import build_logistic, score
from churn.predict import predict_frame
from churn.train import cross_validate

ROOT = Path(__file__).resolve().parents[1]


def test_generator_is_deterministic():
    a = make_dataset(200, seed=7)
    b = make_dataset(200, seed=7)
    pd.testing.assert_frame_equal(a, b)


def test_different_seeds_give_different_data():
    a = make_dataset(200, seed=1)
    b = make_dataset(200, seed=2)
    assert not a.equals(b)


def test_dataset_shape_and_balance():
    frame = make_dataset(4000, seed=42)
    assert list(frame.columns) == FEATURES + [TARGET]
    rate = frame[TARGET].mean()
    assert 0.10 < rate < 0.40, f"unexpected churn rate {rate}"


def test_target_is_not_a_feature():
    assert TARGET not in FEATURES
    assert set(FEATURES) == {"tenure_months", "monthly_charges", "support_calls",
                             "late_payments", "plan", "contract", "autopay", "channel"}


def test_generating_probability_is_a_probability():
    frame = make_dataset(500, seed=3)
    p = churn_probability(frame)
    assert p.min() > 0 and p.max() < 1
    assert len(p) == len(frame)


def test_documented_signal_shows_up_in_the_data():
    frame = make_dataset(4000, seed=42)
    risky = frame[frame["late_payments"] >= 3][TARGET].mean()
    safe = frame[frame["late_payments"] == 0][TARGET].mean()
    assert risky > safe + 0.10


def test_pipeline_fits_and_predicts_probabilities():
    frame = make_dataset(300, seed=11)
    model = build_logistic().fit(frame[FEATURES], frame[TARGET])
    proba = model.predict_proba(frame[FEATURES])[:, 1]
    assert proba.shape == (300,)
    assert proba.min() >= 0 and proba.max() <= 1


def test_score_of_perfect_predictions():
    metrics = score([0, 0, 1, 1], [0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert metrics["roc_auc"] == 1.0
    assert metrics["accuracy"] == 1.0
    assert metrics["confusion"] == {"tn": 2, "fp": 0, "fn": 0, "tp": 2}


def test_cross_validation_beats_chance():
    frame = make_dataset(1200, seed=5)
    cv = cross_validate(build_logistic, frame[FEATURES], frame[TARGET], folds=3, seed=0)
    assert cv["roc_auc_mean"] > 0.70
    assert len(cv["per_fold"]) == 3


def test_predict_frame_adds_two_columns():
    frame = make_dataset(50, seed=9)
    model = {"model": build_logistic().fit(frame[FEATURES], frame[TARGET]),
             "features": FEATURES}
    out = predict_frame(model, frame[FEATURES])
    assert {"churn_probability", "churn_prediction"} <= set(out.columns)
    assert set(out["churn_prediction"].unique()) <= {0, 1}


def test_predict_frame_rejects_missing_columns():
    frame = make_dataset(10, seed=9)[["tenure_months"]]
    model = {"model": build_logistic().fit(make_dataset(50, seed=9)[FEATURES],
                                           make_dataset(50, seed=9)[TARGET]),
             "features": FEATURES}
    with pytest.raises(ValueError):
        predict_frame(model, frame)


def test_cli_train_then_predict(tmp_path):
    model_path = tmp_path / "m.joblib"
    report_path = tmp_path / "r.json"
    subprocess.run([sys.executable, "-m", "churn", "train", "--rows", "800",
                    "--folds", "2", "--model-out", str(model_path),
                    "--report-out", str(report_path)],
                   cwd=ROOT, check=True, capture_output=True, text=True)
    report = json.loads(report_path.read_text())
    assert report["rows"] == 800
    assert "logistic" in report["cross_validation"]

    out_csv = tmp_path / "scored.csv"
    subprocess.run([sys.executable, "-m", "churn", "predict",
                    "--model", str(model_path),
                    "--input", str(ROOT / "data" / "customers_sample.csv"),
                    "--out", str(out_csv)],
                   cwd=ROOT, check=True, capture_output=True, text=True)
    scored = pd.read_csv(out_csv)
    assert len(scored) == 200
    assert scored["churn_probability"].between(0, 1).all()
