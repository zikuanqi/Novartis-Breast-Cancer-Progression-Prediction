"""Small, fixed grid over the pairwise-kernel ranker on the 155 Cao features."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaluate import evaluate_cached  # noqa: E402
from model_zoo import PairwiseKernel  # noqa: E402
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
    configs = []
    for l2 in [0.004, 0.008, 0.012, 0.02, 0.035, 0.06]:
        configs.append(dict(l2=l2, c_poly=0.30, alpha=0.0, kernel="poly2"))
    for cp in [0.12, 0.20, 0.50, 0.80, 1.20]:
        configs.append(dict(l2=0.02, c_poly=cp, alpha=0.0, kernel="poly2"))
    for alpha in [0.20, 0.35, 0.55, 0.80]:
        configs.append(dict(l2=0.02, c_poly=0.30, alpha=alpha, kernel="poly2"))
    for l2 in [0.012, 0.02, 0.035]:
        for alpha in [0.35, 0.55]:
            configs.append(dict(l2=l2, c_poly=0.30, alpha=alpha, kernel="poly2"))
    for cp in [0.2, 0.35]:
        configs.append(dict(l2=0.02, c_poly=cp, alpha=0.0, kernel="poly3"))
    seen = set()
    for kw in configs:
        key = (kw["kernel"], kw["l2"], kw["c_poly"], kw["alpha"])
        if key in seen:
            continue
        seen.add(key)
        name = f"k_cao_{kw['kernel']}_l2{kw['l2']:g}_c{kw['c_poly']:g}_a{kw['alpha']:g}"
        try:
            evaluate_cached(name, lambda k, kw=kw: PairwiseKernel(**kw, maxiter=100),
                            X, T, E, folds, XT, study)
        except Exception as exc:
            print(f"[FAILED] {name}: {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    main()
