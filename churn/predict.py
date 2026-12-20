"""Score a CSV of customers with the saved model."""
from __future__ import annotations

import argparse

import joblib
import pandas as pd


def predict_frame(model, frame: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in model["features"] if c not in frame.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    proba = model["model"].predict_proba(frame[model["features"]])[:, 1]
    out = frame.copy()
    out["churn_probability"] = proba.round(4)
    out["churn_prediction"] = (proba >= 0.5).astype(int)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Score customers for churn risk.")
    p.add_argument("--model", default="models/churn.joblib")
    p.add_argument("--input", required=True, help="CSV with the feature columns")
    p.add_argument("--out", help="where to write the scored CSV")
    args = p.parse_args(argv)

    model = joblib.load(args.model)
    frame = pd.read_csv(args.input)
    scored = predict_frame(model, frame)

    if args.out:
        scored.to_csv(args.out, index=False)
        print(f"wrote {len(scored)} rows to {args.out}")
    else:
        cols = ["churn_probability", "churn_prediction"]
        print(scored[cols].head(20).to_string(index=False))
        print(f"{len(scored)} rows scored, "
              f"{int(scored['churn_prediction'].sum())} flagged at 0.5")
    return 0
