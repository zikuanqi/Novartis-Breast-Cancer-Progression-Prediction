"""IPCW-weighted multi-horizon progression classifiers.

This is a reusable version of the compact horizon members introduced in the
public notebook by goodpjw2008 (Apache-2.0 attribution in README).  For each
landmark-relative horizon h, patients with an observed progression before h
are positives; patients still at risk at h are controls; patients censored
before h are excluded, and inverse probability of censoring weights correct
for informative dropout.  A patient's risk score is the average predicted
probability across horizons and classifier seeds.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


def censor_survival(duration, observed, query):
    """Kaplan-Meier estimate of censoring survival, evaluated for each query."""
    duration = np.asarray(duration, dtype=float)
    observed = np.asarray(observed, dtype=bool)
    times, inverse, counts = np.unique(duration, return_inverse=True, return_counts=True)
    at_risk = np.cumsum(counts[::-1])[::-1]
    censored = np.bincount(inverse, weights=~observed)
    surv_after = np.r_[1.0, np.cumprod(1.0 - censored / at_risk)]
    return surv_after[np.searchsorted(times, np.asarray(query, dtype=float), side="left")]


class MultiHorizonRisk:
    def __init__(self, horizons=(180, 250, 350, 450, 600, 800, 1100),
                 kind: str = "cat", seeds=(0, 1, 2), iterations: int = 250,
                 depth: int = 4, learning_rate: float = 0.035, l2: float = 12.0,
                 thread_count: int = 4, **kwargs):
        self.horizons = tuple(horizons)
        self.kind = kind
        self.seeds = tuple(seeds)
        self.iterations = iterations
        self.depth = depth
        self.learning_rate = learning_rate
        self.l2 = l2
        self.thread_count = thread_count
        self.kwargs = kwargs

    def _make_classifier(self, seed):
        if self.kind == "cat":
            from catboost import CatBoostClassifier
            return CatBoostClassifier(
                iterations=self.iterations, depth=self.depth, learning_rate=self.learning_rate,
                l2_leaf_reg=self.l2, random_seed=seed, verbose=False,
                thread_count=self.thread_count, allow_writing_files=False, **self.kwargs)
        if self.kind == "xgb":
            import xgboost as xgb
            return xgb.XGBClassifier(
                objective="binary:logistic", n_estimators=self.iterations, max_depth=self.depth,
                learning_rate=self.learning_rate, reg_lambda=self.l2, subsample=0.8,
                colsample_bytree=0.8, min_child_weight=self.kwargs.get("min_child_weight", 5),
                tree_method="hist", random_state=seed, n_jobs=self.thread_count,
                eval_metric="logloss", **self.kwargs)
        if self.kind == "lgbm":
            import lightgbm as lgb
            return lgb.LGBMClassifier(
                objective="binary", n_estimators=self.iterations, max_depth=self.depth,
                num_leaves=min(31, 2 ** self.depth), learning_rate=self.learning_rate,
                reg_lambda=self.l2, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                min_child_samples=self.kwargs.get("min_child_samples", 15),
                random_state=seed, n_jobs=self.thread_count, verbosity=-1, **self.kwargs)
        if self.kind == "et":
            from sklearn.ensemble import ExtraTreesClassifier
            return ExtraTreesClassifier(n_estimators=300, max_depth=self.depth,
                                        min_samples_leaf=9, max_features=0.5,
                                        random_state=seed, n_jobs=self.thread_count)
        raise ValueError(self.kind)

    def fit(self, X, T, E):
        self.cols = list(X.columns)
        Xv = np.asarray(X, dtype=float)
        T = np.asarray(T, dtype=float)
        E = np.asarray(E, dtype=bool)
        self.med = np.nanmedian(Xv, axis=0)
        self.med = np.where(np.isnan(self.med), 0.0, self.med)
        Xv = np.where(np.isnan(Xv), self.med, Xv)
        self.models = []
        self.group_sizes = []
        for seed in self.seeds:
            before = len(self.models)
            for h in self.horizons:
                prog = E & (T < h)
                sel = prog | (T >= h)
                if sel.sum() < 20 or prog[sel].sum() == 0 or prog[sel].sum() == sel.sum():
                    continue
                w = 1.0 / censor_survival(T, E, np.minimum(T[sel], h)).clip(min=0.2)
                m = self._make_classifier(seed)
                m.fit(Xv[sel], prog[sel].astype(int), sample_weight=w)
                self.models.append(m)
            self.group_sizes.append(len(self.models) - before)
        return self

    def predict(self, X):
        Xv = np.asarray(X[self.cols], dtype=float)
        Xv = np.where(np.isnan(Xv), self.med, Xv)
        # Reproduce the published Bag-of-Horizons combination: average each
        # seed's horizon probabilities, convert that seed's patients to ranks,
        # then average the per-seed rank vectors.
        by_seed = []
        pos = 0
        for count in self.group_sizes:
            if count == 0:
                continue
            s = np.mean([m.predict_proba(Xv)[:, 1] for m in self.models[pos:pos + count]], axis=0)
            pos += count
            by_seed.append(pd.Series(s).rank(method="average").to_numpy() / len(s))
        return np.mean(by_seed, axis=0) if by_seed else np.zeros(len(Xv))
