"""Additional survival / ranking learners used in the local experiments.

All learners expose fit(X, T, E) and predict(X), where X is a patient-level
feature frame and a larger prediction means a higher risk of earlier
progression.  The pairwise kernel and Efron Cox implementations are adapted
from public Apache-2.0 notebooks credited in README.md.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor

from cao_probit_v1 import CoxRidge, MultiScaleCatAFT, prep_apply, prep_fit

warnings.filterwarnings("ignore")


def _pair_matrix(T, E, alpha: float = 0.0):
    """Dense matrix W[i, j] of weighted permissible pairs (i earlier, j later)."""
    t = np.asarray(T, dtype=np.float64)
    e = np.asarray(E, dtype=np.int64).astype(bool)
    allowed = (t[:, None] < t[None, :]) | ((t[:, None] == t[None, :]) & (~e[None, :]))
    allowed &= e[:, None]
    if alpha:
        gap = np.maximum(np.log(np.maximum(t[None, :], 1.0) / np.maximum(t[:, None], 1.0)), 1e-3)
        w = allowed.astype(np.float64) * np.where(allowed, gap ** alpha, 0.0)
    else:
        w = allowed.astype(np.float64)
    return w / w.sum()


def _pair_arrays(T, E, alpha: float = 0.0):
    """Weighted permissible pairs as index vectors (much faster than an n x n matrix)."""
    t = np.asarray(T, dtype=np.float64)
    e = np.asarray(E, dtype=np.int64).astype(bool)
    allowed = ((t[:, None] < t[None, :]) | ((t[:, None] == t[None, :]) & (~e[None, :]))) & e[:, None]
    i, j = np.nonzero(allowed)
    if alpha:
        gap = np.maximum(np.log(np.maximum(t[j], 1.0) / np.maximum(t[i], 1.0)), 1e-3)
        w = gap ** alpha
    else:
        w = np.ones(len(i), dtype=np.float64)
    w = w / w.sum()
    return i.astype(np.int64), j.astype(np.int64), w.astype(np.float64)


class PairwiseKernel:
    """Kernel pairwise logistic ranker (smooth surrogate for Harrell's C).

    Depends only on a kernel Gram matrix and supports a clean no-torch
    L-BFGS-B implementation.  kernel in {"linear", "poly2", "poly3", "rbf"}.
    """

    def __init__(self, kernel: str = "poly2", l2: float = 0.015, c_poly: float = 0.30,
                 alpha: float = 0.0, gamma: float | None = None, maxiter: int = 200):
        self.kernel, self.l2, self.c_poly, self.alpha, self.gamma = kernel, l2, c_poly, alpha, gamma
        self.maxiter = maxiter

    def _gram(self, A, B):
        lin = (A @ B.T) / A.shape[1]
        if self.kernel == "linear":
            return lin
        if self.kernel == "poly2":
            return lin + self.c_poly * (lin ** 2)
        if self.kernel == "poly3":
            return lin + self.c_poly * (lin ** 2) + 0.1 * (lin ** 3)
        if self.kernel == "rbf":
            aa = np.sum(A * A, axis=1)[:, None]
            bb = np.sum(B * B, axis=1)[None, :]
            d2 = np.maximum(aa + bb - 2.0 * (A @ B.T), 0.0)
            gamma = self.gamma if self.gamma is not None else 0.5 / A.shape[1]
            return np.exp(-gamma * d2)
        raise ValueError(f"unknown kernel {self.kernel}")

    def fit(self, X, T, E):
        self.st = prep_fit(X, clip=True, rank_gauss=True)
        self.Z_tr = prep_apply(self.st, X)
        K = self._gram(self.Z_tr, self.Z_tr)
        i_idx, j_idx, w = _pair_arrays(T, E, self.alpha)
        self.l2_eff = self.l2
        n = len(T)

        def objective(a):
            s = K @ a
            diff = s[j_idx] - s[i_idx]
            loss = float(np.dot(w, np.logaddexp(0.0, diff))) + 0.5 * self.l2_eff * float(a @ s)
            p = w * expit(diff)
            grad_s = (np.bincount(j_idx, weights=p, minlength=n)
                      - np.bincount(i_idx, weights=p, minlength=n))
            return loss, K @ grad_s + self.l2_eff * s

        a0 = np.zeros(n, dtype=np.float64)
        res = minimize(objective, a0, jac=True, method="L-BFGS-B",
                       options={"maxiter": self.maxiter, "ftol": 1e-10, "gtol": 1e-6})
        self.a = res.x
        self.opt_result = res
        return self

    def predict(self, X):
        Z = prep_apply(self.st, X)
        return self._gram(Z, self.Z_tr) @ self.a


class LinearPairwise:
    """Pairwise logistic ranker in an explicit (possibly spline-expanded) feature space."""

    def __init__(self, l2: float = 2.0, alpha: float = 0.0, spline_cols: list[str] | None = None,
                 n_knots: int = 4, degree: int = 2):
        self.l2, self.alpha, self.spline_cols = l2, alpha, spline_cols
        self.n_knots, self.degree = n_knots, degree

    def _xform(self, X, fit=False):
        if fit:
            self.st = prep_fit(X, clip=True, rank_gauss=True)
            cols = self.st["cols"]
            self.spline_idx = [i for i, c in enumerate(cols) if self.spline_cols and c in self.spline_cols]
            if self.spline_idx:
                from sklearn.preprocessing import SplineTransformer
                self.sp = SplineTransformer(n_knots=self.n_knots, degree=self.degree, include_bias=False)
                Z = prep_apply(self.st, X)
                S = self.sp.fit_transform(Z[:, self.spline_idx])
                self.s_mu, self.s_sd = S.mean(0), np.where(S.std(0) > 1e-6, S.std(0), 1.0)
        Z = prep_apply(self.st, X)
        if self.spline_idx:
            S = self.sp.transform(Z[:, self.spline_idx])
            Z = np.hstack([Z, 0.5 * (S - self.s_mu) / self.s_sd])
        return np.ascontiguousarray(Z, dtype=np.float64)

    @staticmethod
    def _pairs(T, E, alpha=0.0):
        t, e = np.asarray(T, float), np.asarray(E, int)
        allowed = (t[:, None] < t[None, :]) | ((t[:, None] == t[None, :]) & (~e.astype(bool)[None, :]))
        allowed &= e[:, None].astype(bool)
        if alpha:
            gap = np.maximum(np.log(np.maximum(t[None, :], 1.0) / np.maximum(t[:, None], 1.0)), 1e-3)
            w = allowed * np.where(allowed, gap ** alpha, 0.0)
        else:
            w = allowed.astype(float)
        w = w / w.sum()
        return w, allowed

    def fit(self, X, T, E):
        Z = self._xform(X, fit=True)
        i_idx, j_idx, pair_w = _pair_arrays(T, E, self.alpha)
        n = len(T)

        def obj(coef):
            s = np.clip(Z @ coef, -30, 30)
            diff = s[j_idx] - s[i_idx]
            loss = float(np.dot(pair_w, np.logaddexp(0.0, diff))) + 0.5 * self.l2 * (coef @ coef)
            p = pair_w * expit(diff)
            grad_s = np.bincount(j_idx, weights=p, minlength=n) - np.bincount(i_idx, weights=p, minlength=n)
            return loss, Z.T @ grad_s + self.l2 * coef

        res = minimize(obj, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B",
                       options={"maxiter": 500, "ftol": 1e-12})
        self.w = res.x
        return self

    def predict(self, X):
        return self._xform(X, fit=False) @ self.w


class PairwiseSquaredLinear(LinearPairwise):
    """Graph-Laplacian / pairwise squared-loss linear ranker.

    Minimises mean((1 - (s_i - s_j))^2) over comparable pairs with L2 ridge.
    The margin-1 least-squares loss is a different convex surrogate for the
    C-index than pairwise logistic; idea from dulnithliyanage's public notebook.
    """

    def fit(self, X, T, E):
        Z = self._xform(X, fit=True)
        i_idx, j_idx, pair_w = _pair_arrays(T, E, self.alpha)
        n, p = Z.shape
        def obj(coef):
            s = np.clip(Z @ coef, -30, 30)
            r = 1.0 - s[i_idx] + s[j_idx]
            loss = float(np.dot(pair_w, r * r)) + 0.5 * self.l2 * (coef @ coef)
            wr = pair_w * r
            gs = 2.0 * (np.bincount(j_idx, weights=wr, minlength=n)
                        - np.bincount(i_idx, weights=wr, minlength=n))
            return loss, Z.T @ gs + self.l2 * coef

        res = minimize(obj, np.zeros(p), jac=True, method="L-BFGS-B",
                       options={"maxiter": 500, "ftol": 1e-12})
        self.w = res.x
        return self


class LGBPairwiseLogit:
    """Gradient-boosted shallow trees directly optimizing pairwise logistic rank loss.

    LightGBM's callable objective receives the current raw margins.  For every
    permissible pair (i earlier than j) the loss is log(1+exp(s_j-s_i)); its
    diagonal gradient/Hessian are aggregated per patient.  This complements
    linear/kernel pairwise rankers by allowing nonlinear, higher-order feature
    interactions without any external survival library.
    """

    def __init__(self, n_estimators=200, learning_rate=0.03, max_depth=2, num_leaves=4,
                 min_child_samples=20, subsample=0.8, colsample_bytree=0.5,
                 reg_lambda=5.0, alpha=0.0, seed=0, n_jobs=4):
        self.params = dict(n_estimators=n_estimators, learning_rate=learning_rate,
                           max_depth=max_depth, num_leaves=num_leaves,
                           min_child_samples=min_child_samples, subsample=subsample,
                           colsample_bytree=colsample_bytree, reg_lambda=reg_lambda,
                           alpha=alpha, seed=seed, n_jobs=n_jobs)

    def fit(self, X, T, E):
        import lightgbm as lgb
        kw = self.params
        i_idx, j_idx, w = _pair_arrays(T, E, kw["alpha"])
        w = w * len(i_idx)
        n = len(T)
        self.cols = list(X.columns)

        def objective(preds, train_data=None):
            s = np.asarray(preds, float)
            p = w * expit(s[j_idx] - s[i_idx])
            grad = np.bincount(j_idx, weights=p, minlength=n) - np.bincount(i_idx, weights=p, minlength=n)
            hp = w * p * (1.0 - p)
            hess = (np.bincount(j_idx, weights=hp, minlength=n)
                    + np.bincount(i_idx, weights=hp, minlength=n))
            return grad, np.maximum(hess, 1e-4)

        params = {
            "objective": objective,
            "learning_rate": kw["learning_rate"], "max_depth": kw["max_depth"],
            "num_leaves": kw["num_leaves"], "min_child_samples": kw["min_child_samples"],
            "subsample": kw["subsample"], "subsample_freq": 1,
            "colsample_bytree": kw["colsample_bytree"], "reg_lambda": kw["reg_lambda"],
            "random_state": kw["seed"], "n_jobs": kw["n_jobs"], "verbosity": -1,
        }
        d = lgb.Dataset(np.asarray(X, float), label=np.zeros(n), free_raw_data=False)
        self.booster = lgb.train(params, d, num_boost_round=kw["n_estimators"])
        return self

    def predict(self, X):
        return self.booster.predict(np.asarray(X, float), raw_score=True)


class MiceCox:
    """Iterative Bayesian-ridge imputation fitted inside each training fold, then Cao Cox ridge."""

    def __init__(self, l2: float = 0.5, max_iter: int = 5, seed: int = 0):
        self.l2, self.max_iter, self.seed = l2, max_iter, seed
        self.cols = None

    def fit(self, X, T, E):
        from sklearn.experimental import enable_iterative_imputer  # noqa: F401
        from sklearn.impute import IterativeImputer
        from sklearn.linear_model import BayesianRidge
        self.cols = list(X.columns)
        imp = IterativeImputer(estimator=BayesianRidge(), max_iter=self.max_iter,
                               random_state=self.seed, sample_posterior=False,
                               keep_empty_features=True)
        Xi = imp.fit_transform(np.asarray(X, float))
        self.imp = imp
        self.model = CoxRidge(l2=self.l2).fit(pd.DataFrame(Xi, columns=self.cols), T, E)
        return self

    def predict(self, X):
        Xi = self.imp.transform(np.asarray(X[self.cols], float))
        return self.model.predict(pd.DataFrame(Xi, columns=self.cols))


class PseudoRidge:
    """Ridge regression on exact leave-one-out KM pseudo-observations.

    Targets: jackknife RMST at 1600 days, mean jackknife failure probability
    over horizons 250/450/730/1095/1460 days, or conditional KM risk.
    The pure-Python helper loops are adapted from superduperspacezebra's public
    notebook; they are only used for local exploratory validation.
    """

    HORIZONS = (250, 450, 730, 1095, 1460)

    def __init__(self, target="mh", alpha=200.0, rank_gauss=True):
        self.target, self.alpha, self.rank_gauss = target, alpha, rank_gauss

    @staticmethod
    def _km_rmst(T, E, tau):
        n = len(T)
        surv, prev, rmst, i = 1.0, 99.0, 0.0, 0
        while i < n:
            t = T[i]
            if t > tau:
                break
            j, d = i, 0
            while j < n and T[j] == t:
                if E[j] == 1:
                    d += 1
                j += 1
            if d > 0:
                rmst += surv * (t - prev)
                surv *= 1.0 - d / float(n - i)
                prev = t
            i = j
        if tau > prev:
            rmst += surv * (tau - prev)
        return rmst

    @staticmethod
    def _km_surv_h(T, E, horizons):
        n, out, surv, i, hi = len(T), np.empty(len(horizons)), 1.0, 0, 0
        while hi < len(horizons):
            ht = horizons[hi]
            while i < n and T[i] <= ht:
                t, j, d = T[i], i, 0
                while j < n and T[j] == t:
                    if E[j] == 1:
                        d += 1
                    j += 1
                if d > 0:
                    surv *= 1.0 - d / float(n - i)
                i = j
            out[hi] = surv
            hi += 1
        return out

    def _jackknife(self, T, E, horizons):
        n = len(T)
        order = np.argsort(T)
        Ts, Es = T[order], E[order]
        full = self._km_surv_h(Ts, Es, horizons)
        hmat = np.empty((n, len(horizons)))
        for k in range(n):
            mask = np.ones(n, bool)
            mask[k] = False
            loo = self._km_surv_h(Ts[mask], Es[mask], horizons)
            hmat[k] = 1.0 - (n * full - (n - 1) * loo)
        out = np.empty_like(hmat)
        for h in range(len(horizons)):
            col = hmat[:, h]
            out[order, h] = (col - col.mean()) / (col.std() + 1e-8)
        return out

    def fit(self, X, T, E):
        from sklearn.linear_model import Ridge
        T = np.asarray(T, float)
        E = np.asarray(E, bool)
        self.st = prep_fit(X, clip=True, rank_gauss=self.rank_gauss)
        Z = prep_apply(self.st, X)
        if self.target == "mh":
            y = self._jackknife(T, E, self.HORIZONS).mean(axis=1)
        elif self.target == "rmst":
            n = len(T)
            order = np.argsort(T)
            Ts, Es = T[order], E[order]
            full = self._km_rmst(Ts, Es, 1600.0)
            ps = np.empty(n)
            for k in range(n):
                mask = np.ones(n, bool)
                mask[k] = False
                ps[k] = n * full - (n - 1) * self._km_rmst(Ts[mask], Es[mask], 1600.0)
            # Higher risk should mean worse survival; for RMST lower is worse.
            out = np.empty(n)
            out[order] = ps
            y = -(out - out.mean()) / (out.std() + 1e-8)
        elif self.target == "km":
            from cao_probit_v1 import km_conditional_risk_target
            # Reuse conditional KM target from the vendor baseline (returns normalized y and weights).
            # km_conditional_risk_target in vendor is not normalized; use direct code here.
            uniq = np.unique(T)
            surv = np.ones(len(uniq))
            s = 1.0
            for j, t in enumerate(uniq):
                nrisk = (T >= t).sum()
                d = ((T == t) & E).sum()
                s *= 1.0 - d / max(nrisk, 1)
                surv[j] = s
            idx = np.clip(np.searchsorted(uniq, T, side="right") - 1, 0, len(uniq) - 1)
            si = surv[idx]
            y = np.where(E, si, 0.5 * si)
            y = (y - y.mean()) / (y.std() + 1e-8)
            sw = np.where(E, 1.0, np.clip(1.0 - si, 0.15, 0.85))
            self.sw = sw
        else:
            raise ValueError(self.target)
        self.model = Ridge(alpha=self.alpha)
        if self.target == "km":
            self.model.fit(Z, y, sample_weight=self.sw)
        else:
            self.model.fit(Z, y)
        return self

    def predict(self, X):
        return self.model.predict(prep_apply(self.st, X))


class XGBCox:
    def __init__(self, n_estimators: int = 400, eta: float = 0.02, max_depth: int = 2,
                 subsample: float = 0.8, colsample_bynode: float = 0.5, min_child_weight: float = 5,
                 reg_lambda: float = 5.0, seed: int = 0, nthread: int = 4, **kw):
        self.params = dict(objective="survival:cox", eta=eta, max_depth=max_depth, subsample=subsample,
                           colsample_bynode=colsample_bynode, min_child_weight=min_child_weight,
                           reg_lambda=reg_lambda, tree_method="hist", nthread=nthread, seed=seed,
                           verbosity=0, **kw)
        self.n_estimators = n_estimators

    def fit(self, X, T, E):
        import xgboost as xgb
        self.cols = list(X.columns)
        y = np.where(np.asarray(E) == 1, np.asarray(T), -np.asarray(T)).astype(float)
        d = xgb.DMatrix(np.asarray(X, dtype=float), label=y)
        self.booster = xgb.train(self.params, d, self.n_estimators)
        return self

    def predict(self, X):
        import xgboost as xgb
        return self.booster.predict(xgb.DMatrix(np.asarray(X, dtype=float)), output_margin=True)


class XGBAFT:
    def __init__(self, n_estimators: int = 400, eta: float = 0.02, max_depth: int = 2,
                 subsample: float = 0.8, colsample_bynode: float = 0.5, min_child_weight: float = 5,
                 reg_lambda: float = 5.0, seed: int = 0, nthread: int = 4, distribution: str = "normal",
                 scale: float = 1.0, **kw):
        self.params = dict(objective="survival:aft", aft_loss_distribution=distribution,
                           aft_loss_distribution_scale=scale, eta=eta, max_depth=max_depth,
                           subsample=subsample, colsample_bynode=colsample_bynode,
                           min_child_weight=min_child_weight, reg_lambda=reg_lambda,
                           tree_method="hist", nthread=nthread, seed=seed, verbosity=0, **kw)
        self.n_estimators = n_estimators

    def fit(self, X, T, E):
        import xgboost as xgb
        self.cols = list(X.columns)
        T = np.asarray(T, float)
        E = np.asarray(E, bool)
        d = xgb.DMatrix(np.asarray(X, dtype=float))
        d.set_label(T)
        d.set_float_info("label_lower_bound", T)
        d.set_float_info("label_upper_bound", np.where(E, T, np.inf))
        self.booster = xgb.train(self.params, d, self.n_estimators)
        return self

    def predict(self, X):
        import xgboost as xgb
        # AFT predicts (log) survival time; negate it to obtain a risk score.
        return -self.booster.predict(xgb.DMatrix(np.asarray(X, dtype=float)), output_margin=True)


class CatBoostCox:
    def __init__(self, iterations: int = 700, depth: int = 2, learning_rate: float = 0.02,
                 l2_leaf_reg: float = 10.0, rsm: float = 0.35, subsample: float = 0.8,
                 seed: int = 0, thread_count: int = 4, **kw):
        from catboost import CatBoostRegressor
        self.model = CatBoostRegressor(loss_function="Cox", eval_metric="Cox", iterations=iterations,
                                       depth=depth, learning_rate=learning_rate,
                                       l2_leaf_reg=l2_leaf_reg, rsm=rsm, subsample=subsample,
                                       random_seed=seed, thread_count=thread_count,
                                       verbose=False, allow_writing_files=False, **kw)
        self.cols = None

    def fit(self, X, T, E):
        self.cols = list(X.columns)
        y = np.where(np.asarray(E) == 1, np.asarray(T), -np.asarray(T)).astype(float)
        self.model.fit(np.asarray(X, dtype=float), y)
        return self

    def predict(self, X):
        return self.model.predict(np.asarray(X, dtype=float))


class CatBoostAFT:
    """Single CatBoost SurvivalAft model, matching the public multi-scale design."""

    def __init__(self, iterations: int = 600, depth: int = 2, learning_rate: float = 0.02,
                 l2_leaf_reg: float = 30.0, rsm: float = 0.35, subsample: float = 0.75,
                 seed: int = 0, scale: float = 0.6, thread_count: int = 4, **kw):
        from catboost import CatBoostRegressor
        self.model = CatBoostRegressor(
            loss_function=f"SurvivalAft:dist=Normal;scale={scale}", iterations=iterations, depth=depth,
            learning_rate=learning_rate, l2_leaf_reg=l2_leaf_reg, rsm=rsm, subsample=subsample,
            random_seed=seed, thread_count=thread_count, verbose=False,
            allow_writing_files=False, **kw)
        self.scale, self.cols = scale, None

    def fit(self, X, T, E):
        self.cols = list(X.columns)
        t = np.asarray(T, float)
        e = np.asarray(E, int)
        y = np.column_stack([t, np.where(e == 1, t, -1.0)])
        self.model.fit(np.asarray(X, dtype=float), y)
        return self

    def predict(self, X):
        return -self.model.predict(np.asarray(X, dtype=float))


class ETMart:
    def __init__(self, n_estimators: int = 600, min_samples_leaf: int = 15,
                 max_features: float = 0.3, seed: int = 0, n_jobs: int = 4,
                 target_kind: str = "martingale", rank_gauss: bool = False):
        self.n_estimators, self.min_samples_leaf, self.max_features = n_estimators, min_samples_leaf, max_features
        self.seed, self.n_jobs, self.target_kind, self.rank_gauss = seed, n_jobs, target_kind, rank_gauss

    def fit(self, X, T, E):
        self.st = prep_fit(X, clip=False, rank_gauss=self.rank_gauss)
        Z = prep_apply(self.st, X)
        T = np.asarray(T, float)
        E = np.asarray(E, int).astype(float)
        if self.target_kind == "martingale":
            ut = np.unique(T)
            d = np.array([E[T == t].sum() for t in ut])
            at_risk = np.array([(T >= t).sum() for t in ut])
            H = np.cumsum(d / at_risk)
            target = E - H[np.searchsorted(ut, T)]
        elif self.target_kind == "km":
            from cao_probit_v1 import km_conditional_risk_target
            target, weights = km_conditional_risk_target(T, E)
        else:
            raise ValueError(self.target_kind)
        self.model = ExtraTreesRegressor(n_estimators=self.n_estimators,
                                         min_samples_leaf=self.min_samples_leaf,
                                         max_features=self.max_features,
                                         n_jobs=self.n_jobs, random_state=self.seed)
        if self.target_kind == "km":
            self.model.fit(Z, target, sample_weight=weights)
        else:
            self.model.fit(Z, target)
        return self

    def predict(self, X):
        return self.model.predict(prep_apply(self.st, X))


class EfronPercentileCox:
    """Ridge Cox with Efron tie handling on training-percentile features.

    Adapted from the public Apache-2.0 notebook
    shinyanagai123/half-cox-half-trees-a-rank-blended-ensemble.
    """

    def __init__(self, penalty: float = 0.1):
        self.penalty = penalty

    def _transform(self, X):
        out = []
        for grid, b in zip(self.grids, np.asarray(X, dtype=float).T):
            lo, hi = np.searchsorted(grid, b, side="left"), np.searchsorted(grid, b, side="right")
            out.append(np.where(np.isfinite(b), (lo + hi) / (2 * len(grid)), 0.5))
        return (np.column_stack(out) - self.center) / self.scale

    def fit(self, X, T, E):
        x = np.asarray(X, dtype=float)
        self.grids = [np.sort(a[np.isfinite(a)]) for a in x.T]
        self.center, self.scale = 0, 1
        u = self._transform(x)
        self.center, self.scale = u.mean(0), u.std(0, ddof=1)
        self.scale[self.scale == 0] = 1
        a = (u - self.center) / self.scale
        order = np.argsort(T)
        a, t, e = a[order], np.asarray(T, float)[order], np.asarray(E, bool)[order]
        days, first = np.unique(t, return_index=True)
        counts = np.add.reduceat(e.astype(int), first)
        groups = np.repeat(np.arange(len(days)), counts)
        frac = (np.arange(len(groups)) - np.repeat(np.cumsum(counts) - counts, counts)) / counts[groups]
        event_sum = a[e].sum(0)

        def objective(beta):
            eta = a @ beta
            shift = eta.max()
            w = np.exp(eta - shift)
            risk = np.cumsum(w[::-1])[::-1][first]
            tied = np.add.reduceat(w * e, first)
            denom = risk[groups] - frac * tied[groups]
            loss = np.log(denom).sum() + len(groups) * shift - event_sum @ beta
            accum = np.bincount(groups, 1 / denom, minlength=len(days)).cumsum()
            corr = np.bincount(groups, frac / denom, minlength=len(days))
            row = np.searchsorted(days, t)
            grad = a.T @ (w * (accum[row] - e * corr[row])) - event_sum
            return loss / len(a) + self.penalty * (beta @ beta) / 2, grad / len(a) + self.penalty * beta

        fit = minimize(objective, np.zeros(a.shape[1]), method="L-BFGS-B", jac=True,
                       options={"ftol": 1e-12, "gtol": 1e-8})
        if not fit.success:
            raise RuntimeError(fit.message)
        self.beta = fit.x
        return self

    def predict(self, X):
        return self._transform(np.asarray(X, dtype=float)) @ self.beta


class CureWeibull(EfronPercentileCox):
    """Mixture-cure Weibull model with penalised maximum likelihood.

    Risk is P(progression by tau), higher = worse.  Adapted from
    shinyanagai123/half-cox-half-trees-a-rank-blended-ensemble (Apache-2.0).
    """

    def __init__(self, tau: float = 730.0, penalty: float = 0.1):
        super().__init__(penalty=penalty)
        self.tau = tau

    def _design(self, X, fit=False):
        x = np.asarray(X, dtype=float)
        if fit:
            self.grids = [np.sort(c[np.isfinite(c)]) for c in x.T]
            self.center, self.scale = 0, 1
            u = self._transform(x)
            self.center, self.scale = u.mean(0), u.std(0, ddof=1)
            self.scale[self.scale == 0] = 1
        return self._transform(x)

    def fit(self, X, T, E):
        t, e = np.asarray(T, float) / 365.0, np.asarray(E, bool)
        a = self._design(X, fit=True)
        n, p = a.shape
        lt = np.log(t)

        def obj(th):
            b0, b, alpha, logk, beta = th[0], th[1:p + 1], th[p + 1], th[p + 2], th[p + 3:]
            k = np.exp(logk)
            zs = b0 + a @ b
            s = expit(zs)
            lin = alpha + a @ beta
            Lam = np.exp(np.clip(lin + k * lt, -50, 50))
            eL = np.exp(-Lam)
            D = np.maximum(1 - s + s * eL, 1e-300)
            ll = np.where(e, -np.logaddexp(0, -zs) + logk + lin + (k - 1) * lt - Lam, np.log(D)).sum()
            dz = np.where(e, 1 - s, s * (1 - s) * (eL - 1) / D)
            dlin = np.where(e, 1 - Lam, -s * eL * Lam / D)
            dlogk = np.where(e, 1 + k * lt * (1 - Lam), -s * eL * Lam * k * lt / D)
            g = np.concatenate([[dz.sum()], a.T @ dz, [dlin.sum(), dlogk.sum()], a.T @ dlin])
            pen = 0.5 * self.penalty * (b @ b + beta @ beta)
            gpen = np.concatenate([[0], self.penalty * b, [0, 0], self.penalty * beta])
            return -ll / n + pen, -g / n + gpen

        th0 = np.zeros(2 * p + 3)
        th0[0] = 1.0
        fit = minimize(obj, th0, jac=True, method="L-BFGS-B", options={"maxiter": 5000, "gtol": 1e-8})
        self.b0, self.b, self.alpha = fit.x[0], fit.x[1:p + 1], fit.x[p + 1]
        self.k, self.beta = float(np.exp(fit.x[p + 2])), fit.x[p + 3:]
        return self

    def predict(self, X):
        a = self._design(X)
        p = expit(self.b0 + a @ self.b)
        return p * (1 - np.exp(-np.exp(self.alpha + a @ self.beta) * (self.tau / 365.0) ** self.k))


class StandardCox:
    """Cox ridge on explicitly selected feature columns (Efron via PercentileCox)."""

    def __init__(self, l2: float = 1.5, cols: list[str] | None = None):
        self.l2, self.cols = l2, cols

    def fit(self, X, T, E):
        self.feature_cols = self.cols if self.cols is not None else list(X.columns)
        self.model = CoxRidge(l2=self.l2).fit(X[self.feature_cols], T, E)
        return self

    def predict(self, X):
        return self.model.predict(X[self.feature_cols])
