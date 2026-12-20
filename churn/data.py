"""A synthetic churn dataset with a documented generating process.

The point of writing the generator instead of downloading a dataset is that the
signal is known: we can check that a model recovers it. The README says this
loudly, and no number in this repo is presented as a real-world result.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PLANS = ("basic", "standard", "premium")
CONTRACTS = ("monthly", "yearly")
CHANNELS = ("web", "store", "referral")

FEATURES = [
    "tenure_months", "monthly_charges", "support_calls", "late_payments",
    "plan", "contract", "autopay", "channel",
]
TARGET = "churned"


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def churn_probability(frame: pd.DataFrame) -> np.ndarray:
    """The true generating probability, kept so tests can check the model learns it."""
    logit = (
        -1.10
        + 0.85 * frame["late_payments"].to_numpy()
        + 0.55 * (frame["support_calls"].to_numpy() >= 3)
        - 0.055 * frame["tenure_months"].to_numpy()
        + 0.006 * frame["monthly_charges"].to_numpy()
        + 1.05 * (frame["contract"].to_numpy() == "monthly")
        - 0.70 * frame["autopay"].to_numpy()
        - 0.35 * (frame["plan"].to_numpy() == "premium")
    )
    return _sigmoid(logit)


def make_dataset(n: int = 4000, seed: int = 42) -> pd.DataFrame:
    """Generate customers, then draw churn from ``churn_probability``."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        "tenure_months": rng.integers(1, 73, n),
        "monthly_charges": np.round(rng.normal(62, 18, n).clip(12, 140), 2),
        "support_calls": rng.poisson(1.4, n),
        "late_payments": rng.poisson(0.7, n).clip(0, 6),
        "plan": rng.choice(PLANS, n, p=[0.45, 0.40, 0.15]),
        "contract": rng.choice(CONTRACTS, n, p=[0.62, 0.38]),
        "autopay": rng.random(n) < 0.55,
        "channel": rng.choice(CHANNELS, n, p=[0.5, 0.3, 0.2]),
    })
    probability = churn_probability(frame)
    frame[TARGET] = (rng.random(n) < probability).astype(int)
    return frame
