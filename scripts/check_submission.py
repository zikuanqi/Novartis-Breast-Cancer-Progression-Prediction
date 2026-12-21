"""Validate a submission CSV against the official sample/test identifiers."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("submission")
    ap.add_argument("--data-root", default=str(Path(__file__).resolve().parents[1] / "data" / "raw"))
    args = ap.parse_args()
    root = Path(args.data_root)
    sub = pd.read_csv(args.submission, dtype={"USUBJID": str})
    test = pd.read_csv(root / "test.csv", dtype={"USUBJID": str})
    template = pd.read_csv(root / "sample_submission.csv", dtype={"USUBJID": str})
    assert list(sub.columns) == ["USUBJID", "prediction"], sub.columns
    assert len(sub) == len(template) == len(test), (len(sub), len(template), len(test))
    assert sub.USUBJID.is_unique and set(sub.USUBJID) == set(template.USUBJID) == set(test.USUBJID)
    assert pd.api.types.is_numeric_dtype(sub.prediction)
    assert np.isfinite(sub.prediction.to_numpy(float)).all()
    print("OK rows:", len(sub), "range:", float(sub.prediction.min()), float(sub.prediction.max()),
          "studies:", test.USUBJID.map(sub.set_index("USUBJID").prediction).notna().value_counts().to_dict())
    print(sub.head().to_string(index=False))


if __name__ == "__main__":
    main()
