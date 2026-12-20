"""python -m churn train|predict ..."""
from __future__ import annotations

import sys

from .predict import main as predict_main
from .train import main as train_main

if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "train"
    if command == "train":
        raise SystemExit(train_main(sys.argv[2:]))
    if command == "predict":
        raise SystemExit(predict_main(sys.argv[2:]))
    raise SystemExit(f"unknown command: {command!r} (use train or predict)")
