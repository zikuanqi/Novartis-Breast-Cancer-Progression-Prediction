"""Final blend: fit selected survival rankers and score each STUDYTPYE separately."""
from __future__ import annotations

import time
import warnings
from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import norm

import wide_public as pw
from cao_probit_v1 import (CoxRidge, MultiScaleCatAFT, PairwiseElasticNet, build_features_v3,
                           probit_rank, rank01, select_usable_c3)
from horizon_models import MultiHorizonRisk
from model_zoo import CatBoostAFT, CureWeibull, LinearPairwise, PairwiseKernel, PairwiseSquaredLinear
from pjw_features import build_features as build_pjw_features
from pjw_k1 import K2, MEAS

warnings.filterwarnings("ignore")


class WideHead:
    """Replicated public wide-clinical rank ensemble (Kaliden panel through pjw's port)."""

    def fit(self, X, T, E):
        self.panel = pw.fit_clinical_rankers(X, T, E)
        return self

    def predict(self, X):
        return pw.score_clinical_panel(X, self.panel)


class ComponentBank:
    """Builds the two patient-level feature tables used by the base members."""

    def __init__(self, train, tabs, test=None, test_tabs=None):
        self.cao_cols = None
        raw = build_features_v3(train, tabs)
        self.cao_cols = select_usable_c3(raw, min_nonzero=10)
        self.X_cao = raw[self.cao_cols].reset_index(drop=True)
        raw_p = build_pjw_features(train, tabs).reset_index(drop=True)
        self.clin = [c for c in K2 if c != "p_stageinit_na" and c in raw_p.columns]
        self.clin_meas = [c for c in self.clin + MEAS if c in raw_p.columns]
        self.X_pjw_clin = raw_p[self.clin].copy()
        self.X_pjw_meas = raw_p[self.clin_meas].copy()
        self.X_wide, _ = pw.prepare(train, tabs, None, None)
        self.test = None
        if test is not None:
            self.set_test(test, test_tabs)

    def set_test(self, test, test_tabs):
        raw_t = build_features_v3(test, test_tabs)
        raw_pt = build_pjw_features(test, test_tabs).reset_index(drop=True)
        raw_wt = pw.build_features(test, test_tabs).reindex(columns=self.X_wide.columns).reset_index(drop=True)
        self.test = {
            "cao": raw_t.reindex(columns=self.cao_cols).reset_index(drop=True),
            "pjw_clin": raw_pt.reindex(columns=self.clin).reset_index(drop=True),
            "pjw_meas": raw_pt.reindex(columns=self.clin_meas).reset_index(drop=True),
            "wide": raw_wt.reset_index(drop=True),
        }


# One canonical, serialisable setting per member.  `seeds` can be overridden
# for a larger final fit, while the CV used the smaller setting.
def member_factories(full: bool = True):
    """name -> (feature space, factory) for the final candidate bank."""
    ms_seeds = ((101, 138, 175, 212, 249, 286, 323, 360, 397, 434, 471, 508) if full
                else (11, 29, 47, 73))
    hz_seeds = (0, 1, 2, 3, 4) if full else (0, 1, 2)
    return {
        "cao_kernel_poly": ("cao", lambda: PairwiseKernel(kernel="poly2", l2=0.02, c_poly=0.12,
                                                           alpha=0.0, maxiter=100)),
        "cao_kernel_gap": ("cao", lambda: PairwiseKernel(kernel="poly2", l2=0.015, c_poly=0.30,
                                                          alpha=0.35, maxiter=100)),
        "cao_cataft_ms": ("cao", lambda: MultiScaleCatAFT(seeds=ms_seeds)),
        "cao_cataft": ("cao", lambda: CatBoostAFT(iterations=600, depth=2, seed=400, scale=0.6)),
        "cao_coxridge": ("cao", lambda: CoxRidge(l2=1.5)),
        "cao_sq": ("cao", lambda: PairwiseSquaredLinear(l2=20.0)),
        "cao_splinepair": ("cao", lambda: LinearPairwise(
            l2=2.0, spline_cols=["p_logdx", "m_recency_start_730", "m_recency_end_365",
                                 "m_last_start_over_dx", "v_PULSE_PRESSURE_mean", "v_SHOCK_INDEX_mean",
                                 "v_SYSBP_mean", "v_BMI_mean", "v_wpct_last", "g_QTINTERV_delta",
                                 "g_QTCF_R_mean", "g_EGHEARTRAT_delta", "q_GLOBAL_RESERVE_mean",
                                 "q_SCORE2_mean", "q_SCORE5_mean", "e_ECOG_mean"])),
        "cao_pair_enet": ("cao", lambda: PairwiseElasticNet(l1=0.002, l2=3.0, max_iter=200)),
        "cao_cureweibull": ("cao", lambda: CureWeibull(tau=730, penalty=0.1)),
        "pjw_sq": ("pjw_clin", lambda: PairwiseSquaredLinear(l2=4.0)),
        "pjw_pair": ("pjw_clin", lambda: LinearPairwise(l2=0.5)),
        "pjw_coxridge": ("pjw_clin", lambda: CoxRidge(l2=0.5)),
        "pjw_cataft": ("pjw_clin", lambda: CatBoostAFT(iterations=600, depth=2, seed=400, scale=0.6)),
        "pjw_hz_clin": ("pjw_clin", lambda: MultiHorizonRisk(kind="cat", seeds=hz_seeds)),
        "pjw_hz_meas": ("pjw_meas", lambda: MultiHorizonRisk(kind="cat", seeds=hz_seeds)),
        "kaliden_wide": ("wide", lambda: WideHead()),
    }


class FinalEnsemble:
    def __init__(self, weights: dict, full_fit: bool = False, verbose: bool = True):
        """weights is either a flat {member: weight} dict or {study: {member: weight}}."""
        self.weights_by_study = None
        if weights and all(isinstance(v, dict) for v in weights.values()):
            self.weights_by_study = {
                int(st): {k: float(v) for k, v in wd.items() if float(v) > 0}
                for st, wd in weights.items()
            }
            self.weights = {}
            for st_w in self.weights_by_study.values():
                for k, v in st_w.items():
                    self.weights[k] = max(self.weights.get(k, 0.0), v)
        else:
            self.weights = {k: float(v) for k, v in weights.items() if float(v) > 0}
            if not self.weights:
                raise ValueError("at least one positive member weight is required")
        self.full_fit = full_fit
        self.verbose = verbose

    def fit(self, train, tabs, T, E):
        self.bank = ComponentBank(train, tabs)
        all_defs = member_factories(full=self.full_fit)
        self.models = {}
        for name, weight in self.weights.items():
            if name not in all_defs:
                raise KeyError(f"unknown member {name}")
            space, factory = all_defs[name]
            X = {"cao": self.bank.X_cao, "pjw_clin": self.bank.X_pjw_clin,
                 "pjw_meas": self.bank.X_pjw_meas, "wide": self.bank.X_wide}[space]
            t0 = time.perf_counter()
            self.models[name] = factory().fit(X, np.asarray(T, float), np.asarray(E, int))
            if self.verbose:
                print(f"[fit] {name:18s} weight={weight:.3f} n_feat={X.shape[1]:3d} "
                      f"{time.perf_counter() - t0:.1f}s", flush=True)
        return self

    def predict_member_scores(self, test, test_tabs):
        self.bank.set_test(test, test_tabs)
        study = test["STUDYTYPE"].to_numpy()
        spaces = {"cao": self.bank.test["cao"], "pjw_clin": self.bank.test["pjw_clin"],
                  "pjw_meas": self.bank.test["pjw_meas"], "wide": self.bank.test["wide"]}
        defs = member_factories(full=self.full_fit)
        raw_preds = {}
        for name, model in self.models.items():
            space = defs[name][0]
            raw_preds[name] = np.asarray(model.predict(spaces[space]), dtype=float)

        # Transform each member to probit-normal ranks within each study type.
        # Study types never compete, exactly matching the competition metric.
        normalized = {}
        for name, p in raw_preds.items():
            q = np.full(len(p), np.nan)
            for st in np.unique(study):
                mask = study == st
                q[mask] = probit_rank(p[mask])
            normalized[name] = q
        blend = np.empty(len(study), dtype=float)
        if self.weights_by_study is None:
            wsum = sum(self.weights.values())
            blend[:] = sum((self.weights[n] / wsum) * normalized[n] for n in self.models)
        else:
            for st in np.unique(study):
                sti = int(st)
                if sti not in self.weights_by_study:
                    raise KeyError(f"no weights configured for STUDYTPYE={sti}")
                wd = self.weights_by_study[sti]
                missing = [n for n in wd if n not in self.models]
                if missing:
                    raise KeyError(f"weights refer to unfitted members: {missing}")
                wsum = sum(wd.values())
                mask = study == st
                blend[mask] = sum((wd[n] / wsum) * normalized[n][mask] for n in wd)
        self.last_member_scores = normalized
        return raw_preds, normalized, blend

    def make_submission(self, test, test_tabs, template):
        raw, normalized, blend = self.predict_member_scores(test, test_tabs)
        study = test["STUDYTYPE"].to_numpy()
        final = np.empty(len(test), dtype=float)
        for st in np.unique(study):
            mask = study == st
            final[mask] = rank01(blend[mask])
        pmap = pd.Series(final, index=test["USUBJID"].astype(str).to_numpy())
        sub = pd.DataFrame({
            "USUBJID": template["USUBJID"].astype(str).to_numpy(),
            "prediction": template["USUBJID"].astype(str).map(pmap).to_numpy(dtype=float),
        })
        assert list(sub.columns) == ["USUBJID", "prediction"]
        assert len(sub) == len(template) == len(test)
        assert sub["USUBJID"].is_unique
        assert set(sub["USUBJID"]) == set(test["USUBJID"].astype(str))
        assert np.isfinite(sub["prediction"]).all()
        return sub


def self_test_inputs(root):
    """Minimal reader used only by the standalone final submission script."""
    from pathlib import Path
    root = Path(root)
    base = pd.read_csv(root / "train.csv")
    test = pd.read_csv(root / "test.csv")
    template = pd.read_csv(root / "sample_submission.csv")
    tables = ["VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"]
    tabs = {t: pd.read_csv(root / "train" / f"{t}.csv") for t in tables}
    tt = {t: pd.read_csv(root / "test" / f"{t}.csv") for t in tables}
    return base, tabs, test, tt, template
