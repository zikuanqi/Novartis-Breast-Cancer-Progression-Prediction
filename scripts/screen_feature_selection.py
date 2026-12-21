"""Screen fold-internal univariate feature selection for Cao155 ridge Cox."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("NBC_DATA", str(ROOT / "data" / "raw"))
sys.path.insert(0, str(ROOT / "src"))

from cao_probit_v1 import CoxRidge  # noqa: E402
from evaluate import evaluate_cached  # noqa: E402
from metrics import harrell_c_index  # noqa: E402
from validation import load_split, make_folds  # noqa: E402


class TopKCox:
    def __init__(self, k=50, l2=1.5):
        self.k, self.l2 = k, l2

    def fit(self, X, T, E):
        scores = []
        for c in X.columns:
            v = X[c].astype(float)
            v = v.fillna(v.median()).fillna(0).to_numpy()
            ci = harrell_c_index(T, E, v)
            scores.append((abs(ci - 0.5), c))
        self.cols = [c for _, c in sorted(scores, reverse=True)[: self.k]]
        self.model = CoxRidge(l2=self.l2).fit(X[self.cols], T, E)
        return self

    def predict(self, X):
        return self.model.predict(X[self.cols])


def main():
    root = ROOT / "artifacts"
    X = pd.read_parquet(root / "features_cao_train.parquet")
    XT = pd.read_parquet(root / "features_cao_test.parquet")
    tr, _ = load_split()
    te, _ = load_split(split="test")
    T, E = tr.PROGRESSDAY.to_numpy(float), tr.PROGRESS.to_numpy(int)
    folds = make_folds(T, E, k=5, repeats=1, seed=2026)
    study = te.STUDYTYPE.to_numpy()
    for k in [25, 40, 60, 80, 110]:
        for l2 in [0.5, 1.5, 4.0]:
            name = f"sel_cao_top{k}_cox_l2_{l2:g}"
            evaluate_cached(name, lambda _, k=k, l2=l2: TopKCox(k=k, l2=l2), X, T, E, folds, XT, study)


if __name__ == "__main__":
    main()
