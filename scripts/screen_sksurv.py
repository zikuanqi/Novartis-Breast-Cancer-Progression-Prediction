"""Optional local screen of scikit-survival tree ensembles."""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from evaluate import evaluate_cached  # noqa: E402
from validation import load_split, make_folds  # noqa: E402


class SKSurvWrapper:
    def __init__(self, kind="rsf", seed=0, **kw):
        self.kind, self.seed, self.kw = kind, seed, kw

    def fit(self, X, T, E):
        from sksurv.ensemble import (ExtraSurvivalTrees, GradientBoostingSurvivalAnalysis,
                                      RandomSurvivalForest)
        from sksurv.linear_model import CoxPHSurvivalAnalysis, CoxnetSurvivalAnalysis
        y = np.empty(len(T), dtype=[("event", bool), ("time", float)])
        y["event"], y["time"] = np.asarray(E, bool), np.asarray(T, float)
        Xv = np.asarray(X, float)
        if self.kind == "rsf":
            self.m = RandomSurvivalForest(random_state=self.seed, n_jobs=4, **self.kw)
        elif self.kind == "est":
            self.m = ExtraSurvivalTrees(random_state=self.seed, n_jobs=4, **self.kw)
        elif self.kind == "gbs":
            self.m = GradientBoostingSurvivalAnalysis(random_state=self.seed, **self.kw)
        elif self.kind == "coxph":
            self.m = CoxPHSurvivalAnalysis(**self.kw)
        elif self.kind == "coxnet":
            self.m = CoxnetSurvivalAnalysis(**self.kw)
        self.m.fit(Xv, y)
        return self

    def predict(self, X):
        return np.asarray(self.m.predict(np.asarray(X, float)), float)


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
        ("sk_rsf_500", lambda k: SKSurvWrapper("rsf", seed=k, n_estimators=500, min_samples_leaf=15, max_features="sqrt")),
        ("sk_rsf_500_l30", lambda k: SKSurvWrapper("rsf", seed=k, n_estimators=500, min_samples_leaf=30, max_features=0.3)),
        ("sk_est_500", lambda k: SKSurvWrapper("est", seed=k, n_estimators=500, min_samples_leaf=15, max_features="sqrt")),
        ("sk_gbs_d2", lambda k: SKSurvWrapper("gbs", seed=k, n_estimators=300, learning_rate=0.03, max_depth=2, min_samples_leaf=15, subsample=0.8)),
        ("sk_gbs_d1", lambda k: SKSurvWrapper("gbs", seed=k, n_estimators=400, learning_rate=0.03, max_depth=1, min_samples_leaf=15, subsample=0.8)),
        ("sk_coxph", lambda k: SKSurvWrapper("coxph", alpha=1.0)),
        ("sk_coxnet", lambda k: SKSurvWrapper("coxnet", l1_ratio=0.5, alphas=[1e-3, 1e-2, 0.1])),
    ]
    for name, factory in jobs:
        try:
            evaluate_cached(name, factory, X, T, E, folds, XT, study)
        except Exception as exc:
            print(f"[FAILED] {name}: {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    main()
