"""Load and clean the IBM Telco Customer Churn dataset.

The raw file is public and has 7,043 customers and 21 columns. Two things need
handling before modelling: ``TotalCharges`` is a text column with 11 blank
values (customers with zero tenure), and the target is the string "Yes"/"No".
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

DEFAULT_CSV = Path(__file__).resolve().parents[1] / "data" / "telco_churn.csv"

TARGET = "churned"

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = ["Contract", "InternetService", "PaymentMethod", "OnlineSecurity",
               "TechSupport", "PaperlessBilling", "Partner", "Dependents"]
BINARY = ["SeniorCitizen"]
FEATURES = NUMERIC + CATEGORICAL + BINARY


def load_frame(path: str | Path = DEFAULT_CSV) -> pd.DataFrame:
    """Read the CSV, coerce TotalCharges, map the label to 0/1."""
    frame = pd.read_csv(path)
    frame["TotalCharges"] = pd.to_numeric(frame["TotalCharges"], errors="coerce")
    frame["TotalCharges"] = frame["TotalCharges"].fillna(0.0)
    frame[TARGET] = (frame["Churn"] == "Yes").astype(int)
    return frame


def split_xy(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    missing = [c for c in FEATURES + [TARGET] if c not in frame.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    return frame[FEATURES].copy(), frame[TARGET].copy()


def dataset_summary(frame: pd.DataFrame) -> dict:
    return {
        "rows": int(len(frame)),
        "churn_rate": round(float(frame[TARGET].mean()), 4),
        "columns_in_file": int(frame.shape[1]),
        "missing_total_charges_filled": int((frame["TotalCharges"] == 0).sum()),
        "features": FEATURES,
    }
