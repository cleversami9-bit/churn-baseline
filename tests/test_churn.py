import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from churn.data import (CATEGORICAL, FEATURES, NUMERIC, TARGET, dataset_summary,
                        load_frame, split_xy)
from churn.model import (build_logistic, export_for_browser, predict_from_export,
                         score, threshold_sweep)

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "telco_churn.csv"


@pytest.fixture(scope="module")
def frame():
    return load_frame(CSV)


def test_dataset_loads_with_the_documented_shape(frame):
    summary = dataset_summary(frame)
    assert summary["rows"] == 7043
    assert 0.20 < summary["churn_rate"] < 0.30
    assert set(FEATURES) <= set(frame.columns)
    assert TARGET not in FEATURES


def test_total_charges_blanks_become_zero(frame):
    assert frame["TotalCharges"].dtype.kind == "f"
    assert frame["TotalCharges"].isna().sum() == 0
    assert (frame["TotalCharges"] == 0).sum() == 11


def test_target_matches_the_original_label(frame):
    original = pd.read_csv(CSV)
    assert (frame[TARGET] == (original["Churn"] == "Yes").astype(int)).all()


def test_split_xy_returns_the_declared_columns(frame):
    X, y = split_xy(frame)
    assert list(X.columns) == FEATURES
    assert set(y.unique()) == {0, 1}
    assert len(X) == len(y) == 7043


def test_split_xy_rejects_a_missing_column(frame):
    with pytest.raises(ValueError):
        split_xy(frame.drop(columns=["tenure"]))


def test_pipeline_predicts_probabilities(frame):
    X, y = split_xy(frame)
    model = build_logistic().fit(X, y)
    proba = model.predict_proba(X)[:, 1]
    assert proba.min() >= 0 and proba.max() <= 1
    assert proba.shape == (7043,)


def test_score_and_threshold_sweep():
    y = [0, 0, 1, 1]
    metrics = score(y, [0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert metrics["roc_auc"] == 1.0
    assert metrics["confusion"] == {"tn": 2, "fp": 0, "fn": 0, "tp": 2}
    sweep = threshold_sweep(y, [0.1, 0.2, 0.8, 0.9], thresholds=(0.5, 0.9))
    assert [row["threshold"] for row in sweep] == [0.5, 0.9]
    assert sweep[0]["recall"] == 1.0
    assert sweep[1]["precision"] == 1.0


def test_export_matches_the_pipeline(frame):
    """The browser demo does its own arithmetic; this is the cross-check."""
    X, y = split_xy(frame)
    model = build_logistic().fit(X, y)
    export = export_for_browser(model)
    sample = X.head(25)
    expected = model.predict_proba(sample)[:, 1]
    for (_, row), want in zip(sample.iterrows(), expected):
        got = predict_from_export(export, row.to_dict())
        assert abs(got - want) < 1e-9


def test_export_rejects_a_non_linear_model(frame):
    from churn.model import build_boosting
    X, y = split_xy(frame)
    with pytest.raises(TypeError):
        export_for_browser(build_boosting().fit(X.head(200), y.head(200)))


def test_committed_demo_model_matches_the_pipeline_shape():
    export = json.loads((ROOT / "docs" / "model.json").read_text())
    assert export["threshold"] > 0
    assert {item["name"] for item in export["categorical"]} == set(CATEGORICAL)
    assert {item["name"] for item in export["numeric"]} == set(NUMERIC)


def test_api_predicts_and_reports_health():
    from app import app
    client = TestClient(app)
    health = client.get("/health").json()
    assert health["status"] == "ok"
    payload = {"tenure": 1, "MonthlyCharges": 95.0, "TotalCharges": 95.0,
               "Contract": "Month-to-month", "InternetService": "Fiber optic",
               "PaymentMethod": "Electronic check", "OnlineSecurity": "No",
               "TechSupport": "No", "PaperlessBilling": "Yes", "Partner": "No",
               "Dependents": "No", "SeniorCitizen": 1}
    body = client.post("/predict", json=payload).json()
    assert 0 <= body["churn_probability"] <= 1
    assert isinstance(body["flagged"], bool)


def test_api_rejects_an_out_of_range_value():
    from app import app
    client = TestClient(app)
    payload = {"tenure": -5, "MonthlyCharges": 70, "TotalCharges": 100,
               "Contract": "Two year", "InternetService": "DSL",
               "PaymentMethod": "Mailed check", "OnlineSecurity": "Yes",
               "TechSupport": "Yes", "PaperlessBilling": "No", "Partner": "Yes",
               "Dependents": "Yes", "SeniorCitizen": 0}
    assert client.post("/predict", json=payload).status_code == 422


def test_cli_train_then_predict(tmp_path):
    model_path = tmp_path / "m.joblib"
    report_path = tmp_path / "r.json"
    subprocess.run([sys.executable, "-m", "churn", "train", "--folds", "2",
                    "--model-out", str(model_path), "--report-out", str(report_path),
                    "--export-out", str(tmp_path / "model.json"),
                    "--card-out", str(tmp_path / "MODEL_CARD.md")],
                   cwd=ROOT, check=True, capture_output=True, text=True)
    report = json.loads(report_path.read_text())
    assert report["dataset"]["rows"] == 7043
    assert report["cross_validation"]["logistic"]["roc_auc_mean"] > 0.75
    assert (tmp_path / "MODEL_CARD.md").exists()

    out_csv = tmp_path / "scored.csv"
    result = subprocess.run([sys.executable, "-m", "churn", "predict",
                             "--model", str(model_path), "--out", str(out_csv),
                             "--top", "3"],
                            cwd=ROOT, check=True, capture_output=True, text=True)
    assert "rows scored" in result.stdout
    assert len(pd.read_csv(out_csv)) == 7043
