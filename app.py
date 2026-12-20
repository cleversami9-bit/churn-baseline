"""FastAPI service around the churn model."""
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from churn.data import BINARY, CATEGORICAL, FEATURES, NUMERIC, load_frame, split_xy
from churn.model import build_logistic

MODEL_PATH = Path("models/churn.joblib")
app = FastAPI(title="Telco Churn API", version="0.2.0",
              description="Logistic-regression churn probability on the IBM Telco sample.")


def load_model() -> dict:
    """Load the trained model, training it first if the artefact is missing."""
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    frame = load_frame()
    X, y = split_xy(frame)
    model = build_logistic().fit(X, y)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES, "threshold": 0.5}, MODEL_PATH)
    return joblib.load(MODEL_PATH)


MODEL = load_model()


class Customer(BaseModel):
    tenure: int = Field(..., ge=0, le=100, examples=[12])
    MonthlyCharges: float = Field(..., ge=0, le=200, examples=[70.5])
    TotalCharges: float = Field(..., ge=0, le=10000, examples=[846.0])
    Contract: str = Field(..., examples=["Month-to-month"])
    InternetService: str = Field(..., examples=["Fiber optic"])
    PaymentMethod: str = Field(..., examples=["Electronic check"])
    OnlineSecurity: str = Field(..., examples=["No"])
    TechSupport: str = Field(..., examples=["No"])
    PaperlessBilling: str = Field(..., examples=["Yes"])
    Partner: str = Field(..., examples=["No"])
    Dependents: str = Field(..., examples=["No"])
    SeniorCitizen: int = Field(..., ge=0, le=1, examples=[0])


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "features": len(MODEL["features"]),
            "threshold": MODEL.get("threshold", 0.5)}


@app.post("/predict")
def predict(customer: Customer) -> dict:
    frame = pd.DataFrame([customer.model_dump()])[MODEL["features"]]
    probability = float(MODEL["model"].predict_proba(frame)[0, 1])
    threshold = MODEL.get("threshold", 0.5)
    return {"churn_probability": round(probability, 4),
            "threshold": threshold,
            "flagged": probability >= threshold}
