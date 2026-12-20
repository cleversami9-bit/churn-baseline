"""Score customers with the saved model."""
from __future__ import annotations

import argparse

import joblib
import pandas as pd

from .data import FEATURES


def predict_frame(model, frame: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in model["features"] if c not in frame.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    proba = model["model"].predict_proba(frame[model["features"]])[:, 1]
    out = frame.copy()
    out["churn_probability"] = proba.round(4)
    out["churn_prediction"] = (proba >= model.get("threshold", 0.5)).astype(int)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Score customers for churn risk.")
    p.add_argument("--model", default="models/churn.joblib")
    p.add_argument("--input", help="CSV with the feature columns (default: the dataset)")
    p.add_argument("--out", help="where to write the scored CSV")
    p.add_argument("--top", type=int, default=10)
    args = p.parse_args(argv)

    model = joblib.load(args.model)
    if args.input:
        frame = pd.read_csv(args.input)
    else:
        from .data import load_frame
        frame = load_frame()

    scored = predict_frame(model, frame)
    if args.out:
        scored.to_csv(args.out, index=False)
        print(f"wrote {len(scored)} rows to {args.out}")

    top = scored.sort_values("churn_probability", ascending=False)
    columns = ["tenure", "Contract", "MonthlyCharges", "churn_probability", "churn_prediction"]
    print(top[columns].head(args.top).to_string(index=False))
    print(f"{len(scored)} rows scored, {int(scored['churn_prediction'].sum())} flagged "
          f"at the {model.get('threshold', 0.5)} threshold")
    return 0
