"""Screen custom gradient-boosted pairwise logistic rankers on Cao155."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("NBC_DATA", str(ROOT / "data" / "raw"))
sys.path.insert(0, str(ROOT / "src"))

from evaluate import evaluate_cached  # noqa: E402
from model_zoo import LGBPairwiseLogit  # noqa: E402
from validation import load_split, make_folds  # noqa: E402


def main():
    root = ROOT / "artifacts"
    X = pd.read_parquet(root / "features_cao_train.parquet")
    XT = pd.read_parquet(root / "features_cao_test.parquet")
    tr, _ = load_split()
    te, _ = load_split(split="test")
    T, E = tr.PROGRESSDAY.to_numpy(float), tr.PROGRESS.to_numpy(int)
    folds = make_folds(T, E, k=5, repeats=1, seed=2026)
    study = te.STUDYTYPE.to_numpy()
    jobs = [
        ("lgp_cao_r200_d2", dict(n_estimators=200, max_depth=2, num_leaves=4, learning_rate=0.03)),
        ("lgp_cao_r400_d2_lr02", dict(n_estimators=400, max_depth=2, num_leaves=4, learning_rate=0.02)),
        ("lgp_cao_r300_d3", dict(n_estimators=300, max_depth=3, num_leaves=8, learning_rate=0.03)),
        ("lgp_cao_r500_d1", dict(n_estimators=500, max_depth=1, num_leaves=2, learning_rate=0.03)),
    ]
    for name, kw in jobs:
        try:
            evaluate_cached(name, lambda k, kw=kw: LGBPairwiseLogit(seed=k, **kw), X, T, E, folds, XT, study)
        except Exception as exc:
            print(f"[FAILED] {name}: {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    main()
