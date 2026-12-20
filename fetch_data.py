"""Download the IBM Telco Customer Churn dataset (public, 7,043 rows).

Source: the IBM sample-data repository used by their watsonx/ICP4D tutorials.
The file has no licence header of its own; it is a widely used public sample
dataset. This script only downloads it and reports a checksum.
"""
from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

URL = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
       "master/data/Telco-Customer-Churn.csv")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/telco_churn.csv")
    args = p.parse_args()
    with urllib.request.urlopen(URL, timeout=120) as response:
        payload = response.read()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(payload)
    print(f"wrote {len(payload)} bytes to {out}")
    print("sha256:", hashlib.sha256(payload).hexdigest())
    print("rows:", payload.count(b"\n") - 1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
