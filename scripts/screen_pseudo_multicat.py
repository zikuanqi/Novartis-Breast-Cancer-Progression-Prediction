"""Explore CatBoost MultiRMSE on jackknife pseudo-observation targets (Cao155)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaluate import evaluate_cached  # noqa: E402
from model_zoo import PseudoRidge  # noqa: E402
from validation import load_split, make_folds  # noqa: E402


class PseudoMultiCat:
    def __init__(self, iterations=550, depth=2, l2=40.0, seed=0):
        self.iterations, self.depth, self.l2, self.seed = iterations, depth, l2, seed

    def fit(self, X, T, E):
        from catboost import CatBoostRegressor
        helper = PseudoRidge(target="mh")
        h = helper._jackknife(np.asarray(T, float), np.asarray(E, bool), helper.HORIZONS)
        self.model = CatBoostRegressor(
            loss_function="MultiRMSE", iterations=self.iterations, depth=self.depth,
            learning_rate=0.02, l2_leaf_reg=self.l2, rsm=0.35,
            bootstrap_type="Bernoulli", subsample=0.75, random_seed=self.seed,
            thread_count=4, verbose=False, allow_writing_files=False)
        self.model.fit(np.asarray(X, float), h)
        return self

    def predict(self, X):
        return self.model.predict(np.asarray(X, float)).mean(axis=1)


def main():
    root = ROOT / "artifacts"
    X = pd.read_parquet(root / "features_cao_train.parquet")
    XT = pd.read_parquet(root / "features_cao_test.parquet")
    tr, _ = load_split()
    te, _ = load_split(split="test")
    T, E = tr.PROGRESSDAY.to_numpy(float), tr.PROGRESS.to_numpy(int)
    folds = make_folds(T, E, k=5, repeats=1, seed=2026)
    study = te.STUDYTYPE.to_numpy()
    evaluate_cached("pseudo_multicat_cao", lambda k: PseudoMultiCat(seed=k), X, T, E, folds, XT, study)


if __name__ == "__main__":
    main()
