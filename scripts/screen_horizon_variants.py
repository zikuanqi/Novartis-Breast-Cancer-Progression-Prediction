"""1x5 screen of IPCW multi-horizon CatBoost variants on PJW40."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("NBC_DATA", str(ROOT / "data" / "raw"))
sys.path.insert(0, str(ROOT / "src"))

from evaluate import evaluate_cached  # noqa: E402
from horizon_models import MultiHorizonRisk  # noqa: E402
from pjw_k1 import K2  # noqa: E402
from validation import load_split, make_folds  # noqa: E402


def main():
    root = ROOT / "artifacts"
    P = pd.read_parquet(root / "features_pjw_train.parquet")
    PT = pd.read_parquet(root / "features_pjw_test.parquet")
    cols = [c for c in K2 if c != "p_stageinit_na" and c in P.columns]
    X, XT = P[cols], PT[cols]
    tr, _ = load_split()
    te, _ = load_split(split="test")
    T, E = tr.PROGRESSDAY.to_numpy(float), tr.PROGRESS.to_numpy(int)
    folds = make_folds(T, E, k=5, repeats=1, seed=2026)
    study = te.STUDYTYPE.to_numpy()
    jobs = [
        ("hor_h9_s1", dict(kind="cat", seeds=(0,), horizons=(150, 220, 300, 400, 520, 660, 850, 1100, 1450))),
        ("hor_h5_s1", dict(kind="cat", seeds=(0,), horizons=(180, 300, 450, 650, 900))),
        ("hor_cat_d3_i400_s1", dict(kind="cat", seeds=(0,), iterations=400, depth=3, learning_rate=0.03, l2=12)),
        ("hor_cat_d2_i500_s1", dict(kind="cat", seeds=(0,), iterations=500, depth=2, learning_rate=0.03, l2=12)),
        ("hor_cat_d5_i200_s1", dict(kind="cat", seeds=(0,), iterations=200, depth=5, learning_rate=0.03, l2=20)),
        ("hor_cat_rsm03_s1", dict(kind="cat", seeds=(0,), rsm=0.3)),
    ]
    for name, kw in jobs:
        try:
            evaluate_cached(name, lambda k, kw=kw: MultiHorizonRisk(**kw), X, T, E, folds, XT, study)
        except Exception as exc:
            print(f"[FAILED] {name}: {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    main()
