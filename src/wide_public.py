"""Public recipes, reused under Apache 2.0 (project copy of goodpjw2008's port).
Feature builder and base survival models: prvsiyan, "Breasts and Hope."
Wide clinical panel (blend weights, boosted Cox bag, clinical booster): kalidenaiarys, "Clinical Cox + Domain Ranks"
Day-100 heads (IPCW horizons for the registry, low-shrinkage clinical Cox for the trial): AlekseiProvorov, "Novartis Day 100 Risk Set"
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
CORE, NOSCHED, clinical_fields = [], [], []

DAYCOL = {"VS": "VSTESTDAY", "ECOG": "ECOGDAY", "ECG": "ECGDAY", "QS1": "QSDAY", "QS2": "QSDAY"}
LONG_VARS = {
    "VS": ["HRTRATE", "DIABP", "SYSBP", "WEIGHT", "BMI"],
    "ECOG": ["ECOG"],
    "ECG": ["QTCFTIME", "QTINTERV", "RRINTERV", "EGHEARTRAT", "QTINTERCAT"],
    "QS1": ["SCORE1", "SCORE2", "SCORE3"],
    "QS2": ["SCORE4", "SCORE5"],
}
SPARSE_PREFIX = ("SAESOC_", "SAEHLG_", "CTCSOC_", "CTCHLG_", "MHSOC_", "MHHLG_", "CMATC_")
RECORDING_COLS = ("SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT") + SPARSE_PREFIX


def _long_summary(df, idcol, dcol, vcols, prefix):
    """Per patient summaries of a long table in one vectorised pass: first, last, min, max, mean, n,
    OLS slope per 30 days, baseline (nearest to day 0 within days <= 14), late (last value in days 56..99),
    late minus baseline. Slope comes from grouped sums, no Python loop over patients."""
    out = []
    df = df.sort_values([idcol, dcol])
    for v in vcols:
        d = df[[idcol, dcol, v]].dropna()
        if d.empty:
            continue
        g = d.groupby(idcol)
        x, y = d[dcol].astype(float), d[v].astype(float)
        s = pd.DataFrame({idcol: d[idcol], "x": x, "y": y, "xx": x * x, "xy": x * y})
        S = s.groupby(idcol).agg(n=("x", "size"), sx=("x", "sum"), sy=("y", "sum"), sxx=("xx", "sum"), sxy=("xy", "sum"))
        den = S.n * S.sxx - S.sx ** 2
        slope = np.where(den > 1e-9, (S.n * S.sxy - S.sx * S.sy) / den.replace(0, np.nan), np.nan) * 30.0
        r = pd.DataFrame({f"{prefix}{v}_first": g[v].first(), f"{prefix}{v}_last": g[v].last(),
                          f"{prefix}{v}_min": g[v].min(), f"{prefix}{v}_max": g[v].max(),
                          f"{prefix}{v}_mean": g[v].mean(), f"{prefix}{v}_slope": pd.Series(slope, index=S.index)})
        early = d[d[dcol] <= 14].assign(k=lambda z: np.where(z[dcol] <= 0, -z[dcol], 1000 + z[dcol]))
        base = early.sort_values([idcol, "k"]).groupby(idcol)[v].first()
        late = d[d[dcol] >= 56].groupby(idcol)[v].last()
        r[f"{prefix}{v}_base"] = base
        r[f"{prefix}{v}_late"] = late
        r[f"{prefix}{v}_dlate"] = late - base
        out.append(r)
    return pd.concat(out, axis=1) if out else pd.DataFrame()


def build_features(base, tabs):
    """Patient-level feature table, indexed like `base`. Columns are grouped by name prefix:
    p_ (patient table), v_/e_/g_/q_ (vitals, ECOG, ECG, QoL), m_/r_/s_ (prior meds, radiation, surgery),
    n_ (schedule: visit counts and has-table flags; protocol sensitive), and the raw recording blocks."""
    ids = base.USUBJID
    F = pd.DataFrame(index=ids.values)
    b = base.set_index("USUBJID")
    # patient table
    F["p_age"] = b.AGEGROUP
    F["p_meno"] = b.MENOSTAT
    F["p_eth_cauc"] = (b.ETHNIC == 1).astype(float)
    F["p_stageinit"] = b.STAGEINIT
    F["p_denovo"] = (b.STAGEINIT == 8).astype(float).where(b.STAGEINIT.notna())
    F["p_stagebsl"] = b.STAGEBSL
    F["p_dx_days"] = -b.STAGEINITDAY
    F["p_logdx"] = np.log1p(np.clip(-b.STAGEINITDAY, 0, None))
    F["p_meta"] = b.META
    F["p_loc"] = b.LOC
    for k in range(1, 7):
        F[f"p_metaloc{k}"] = b[f"METALOC{k}"]
    F["p_nmeta"] = b[[f"METALOC{k}" for k in range(1, 7)]].sum(axis=1, min_count=1)
    for k in range(1, 4):
        F[f"p_rec{k}"] = b[f"RECSTATUS{k}"]
    F["p_grade"] = b.HISTGRAD.where(b.HISTGRAD != 99)
    F["p_ae_rib1"] = (b.AEACNRIB == 1).astype(float)
    F["p_ae_rib2"] = (b.AEACNRIB == 2).astype(float)
    for k in range(1, 6):
        F[f"p_ther{k}"] = b[f"THERAPY{k}"]
    for c in ("SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT"):
        F[c] = b[c]
    sparse = [c for c in b.columns if c.startswith(SPARSE_PREFIX)]
    F[sparse] = b[sparse].fillna(0).values
    # vitals
    vs = tabs["VS"].copy()
    if len(vs):
        h = vs.groupby("USUBJID").HEIGHT.median()
        vs["BMI"] = vs.WEIGHT / (vs.USUBJID.map(h) / 100.0) ** 2
        vs["WEIGHT"] = vs.WEIGHT.astype(float)
    pre = {"VS": "v_", "ECOG": "e_", "ECG": "g_", "QS1": "q_", "QS2": "q_"}
    for t, vars_ in LONG_VARS.items():
        df = vs if t == "VS" else tabs[t].copy()
        if t == "ECG" and len(df):
            df["QTCFTIME"] = df.QTCFTIME.clip(300, 650)
        if not len(df):
            continue
        S = _long_summary(df, "USUBJID", DAYCOL[t], [v for v in vars_ if v in df.columns], pre[t])
        F = F.join(S)
        F[f"n_{t}"] = df.groupby("USUBJID").size().reindex(F.index).fillna(0)
        F[f"n_{t}_days"] = df.groupby("USUBJID")[DAYCOL[t]].nunique().reindex(F.index).fillna(0)
    for t in LONG_VARS:
        if f"n_{t}" not in F:
            F[f"n_{t}"] = 0.0
    if "v_WEIGHT_base" in F:
        F["v_wpct"] = 100 * (F.v_WEIGHT_late - F.v_WEIGHT_base) / F.v_WEIGHT_base
        F["v_wpct_last"] = 100 * (F.v_WEIGHT_last - F.v_WEIGHT_first) / F.v_WEIGHT_first
    if "e_ECOG_max" in F:
        F["e_worse"] = (F.e_ECOG_last > F.e_ECOG_first).astype(float).where(F.e_ECOG_last.notna())
    # prior systemic therapy
    m = tabs["PriorMED"]
    if len(m):
        g = m.groupby("USUBJID")
        F["m_n"] = g.size()
        F["m_nclass"] = g.PTMEDNAM.nunique()
        for k in range(1, 7):
            F[f"m_cls{k}"] = (m.PTMEDNAM == k).groupby(m.USUBJID).sum()
        for k in (1, 2, 3):
            F[f"m_set{k}"] = (m.PTMEDSET == k).groupby(m.USUBJID).sum()
        F["m_reas_prog"] = (m.PTMEDREAS == 1).groupby(m.USUBJID).sum()
        F["m_resp_pd"] = (m.PTMEDBRESP == 4).groupby(m.USUBJID).sum()
        F["m_resp_best"] = g.PTMEDBRESP.min()
        F["m_last_end"] = -g.PTMEDENDDAY.max()
        F["m_first_start"] = -g.PTMEDSTARTDAY.min()
        F["m_last_start"] = -g.PTMEDSTARTDAY.max()
        F["m_ongoing"] = (m.PTMEDENDDAY.isna() | (m.PTMEDENDDAY > 0)).groupby(m.USUBJID).sum()
        F["m_recent_met"] = ((m.PTMEDSET == 3) & (m.PTMEDSTARTDAY > -730)).groupby(m.USUBJID).sum()
    r = tabs["PriorRAD"]
    if len(r):
        g = r.groupby("USUBJID")
        F["r_n"] = g.size()
        F["r_last_end"] = -g.RADIOENDDAY.max()
        F["r_first_start"] = -g.RADIOSTARTDAY.min()
        for k in range(1, 7):
            F[f"r_loc{k}"] = (r.RADIOLOC == k).groupby(r.USUBJID).sum()
        for k in (1, 2, 3):
            F[f"r_set{k}"] = (r.RADIOSET == k).groupby(r.USUBJID).sum()
    s = tabs["PriorSUR"]
    if len(s):
        g = s.groupby("USUBJID")
        F["s_n"] = g.size()
        F["s_last"] = -g.SURGERYDAY.max()
        F["s_first"] = -g.SURGERYDAY.min()
        F["s_resid"] = (s.SURGERYRESIDIS == 1).groupby(s.USUBJID).sum()
        F["s_resid_unk"] = (s.SURGERYRESIDIS == 99).groupby(s.USUBJID).sum()
    for c in ("m_n", "r_n", "s_n"):
        if c in F:
            F[c] = F[c].fillna(0)
    for c in [c for c in F.columns if c.startswith(("m_cls", "m_set", "m_reas", "m_resp_pd", "m_ongoing", "m_recent", "r_loc", "r_set", "s_resid"))]:
        F[c] = F[c].fillna(0)
    F["n_prior_any"] = F.get("m_n", 0) + F.get("r_n", 0) + F.get("s_n", 0)
    # history length: earliest of diagnosis, first prior therapy, first surgery
    hist = [c for c in ("p_dx_days", "m_first_start", "r_first_start", "s_first") if c in F]
    F["p_hist_days"] = F[hist].max(axis=1)
    return F.astype(float)


def feature_groups(cols):
    """Name the column groups used by the feature-set switches and the stress test."""
    G = {"schedule": [c for c in cols if c.startswith("n_")],
         "recording": [c for c in cols if c.startswith(RECORDING_COLS)],
         "sparse": [c for c in cols if c.startswith(SPARSE_PREFIX)],
         "long": [c for c in cols if c[:2] in ("v_", "e_", "g_", "q_")],
         "prior": [c for c in cols if c[:2] in ("m_", "r_", "s_")],
         "patient": [c for c in cols if c.startswith("p_")]}
    return G


def usable_columns(F_train, min_nonzero=10):
    """Drop columns that are constant in train (the trial-only aliases among them) or nearly empty."""
    keep = []
    for c in F_train.columns:
        x = F_train[c]
        if x.nunique(dropna=True) <= 1:
            continue
        if (x.fillna(0) != x.fillna(0).mode().iloc[0]).sum() < min_nonzero:
            continue
        keep.append(c)
    return keep



def _prep_fit(X, clip=True):
    """Median impute + missing flags for columns with >5% missing + 1/99% clip + z-score. Returns a state dict."""
    X = X.astype(float)
    med = X.median()
    miss = [c for c in X.columns if X[c].isna().mean() > 0.05]
    lo, hi = X.quantile(0.01), X.quantile(0.99)
    Z = X.fillna(med)
    if clip:
        Z = Z.clip(lo, hi, axis=1)
    Z = pd.concat([Z, X[miss].isna().astype(float).add_prefix("isna_")], axis=1)
    mu, sd = Z.mean(), Z.std().replace(0, 1)
    return {"med": med, "miss": miss, "lo": lo, "hi": hi, "mu": mu, "sd": sd, "clip": clip}


def _prep_apply(st, X):
    X = X.astype(float)
    Z = X.fillna(st["med"])
    if st["clip"]:
        Z = Z.clip(st["lo"], st["hi"], axis=1)
    Z = pd.concat([Z, X[st["miss"]].isna().astype(float).add_prefix("isna_")], axis=1)
    return ((Z - st["mu"]) / st["sd"]).fillna(0).values


def cox_negloglik(beta, Z, T, E, l2):
    """Breslow negative log partial likelihood + 0.5*l2*|beta|^2, and its gradient. Z rows sorted by time desc."""
    eta = Z @ beta
    eta -= eta.max()
    w = np.exp(eta)
    S0 = np.cumsum(w)
    S1 = np.cumsum(w[:, None] * Z, axis=0)
    # ties: risk set at time t includes all with T >= t; with rows sorted desc, use the last index of each tie block
    last = np.searchsorted(-T, -T, side="right") - 1
    S0t, S1t = S0[last], S1[last]
    ll = np.sum(E * (eta - np.log(S0t)))
    grad = Z[E == 1].sum(0) - (S1t[E == 1] / S0t[E == 1, None]).sum(0)
    n = len(T)
    return -ll / n + 0.5 * l2 * beta @ beta, -grad / n + l2 * beta


class CoxRidge:
    """Penalised Cox model, own numpy + L-BFGS (no lifelines needed). Risk = linear predictor."""
    def __init__(self, l2=0.05, cols=None):
        self.l2, self.cols = l2, cols

    def fit(self, X, T, E):
        from scipy.optimize import minimize
        X = X[self.cols] if self.cols else X
        self.st = _prep_fit(X)
        Z = _prep_apply(self.st, X)
        o = np.argsort(-np.asarray(T), kind="stable")
        Z, T, E = Z[o], np.asarray(T, float)[o], np.asarray(E, float)[o]
        r = minimize(cox_negloglik, np.zeros(Z.shape[1]), args=(Z, T, E, self.l2), jac=True, method="L-BFGS-B",
                     options={"maxiter": 500})
        self.beta = r.x
        return self

    def predict(self, X):
        X = X[self.cols] if self.cols else X
        return _prep_apply(self.st, X) @ self.beta


def martingale_target(T, E):
    """Martingale residual E - H0(T) under the Nelson-Aalen null model: a per-patient regression target
    whose larger values mean earlier-than-expected events. Lets any regressor act as a survival ranker."""
    T = np.asarray(T, float); E = np.asarray(E, float)
    ut = np.unique(T)
    d = np.array([E[T == t].sum() for t in ut])
    nrisk = np.array([(T >= t).sum() for t in ut])
    H = np.cumsum(d / nrisk)
    return E - H[np.searchsorted(ut, T)]


class XGBCox:
    """XGBoost with the Cox partial-likelihood objective; NaN handled natively."""
    def __init__(self, cols=None, **kw):
        self.cols = cols
        self.kw = dict(objective="survival:cox", eta=0.02, max_depth=2, subsample=0.8, colsample_bynode=0.5,
                       min_child_weight=5, reg_lambda=5.0, nthread=2, verbosity=0)
        self.rounds = kw.pop("rounds", 400)
        self.kw.update(kw)

    def fit(self, X, T, E):
        import xgboost as xgb
        X = X[self.cols] if self.cols else X
        y = np.where(np.asarray(E) == 1, np.asarray(T, float), -np.asarray(T, float))
        self.m = xgb.train(self.kw, xgb.DMatrix(X.values, label=y), self.rounds)
        return self

    def predict(self, X):
        import xgboost as xgb
        X = X[self.cols] if self.cols else X
        return self.m.predict(xgb.DMatrix(X.values), output_margin=True)


class ETMart:
    """Extra-trees regression on martingale residuals (median-imputed + missing flags)."""
    def __init__(self, cols=None, n=500, leaf=20, mf=0.3, seed=0, kind="et"):
        self.cols, self.n, self.leaf, self.mf, self.seed, self.kind = cols, n, leaf, mf, seed, kind

    def fit(self, X, T, E):
        from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
        X = X[self.cols] if self.cols else X
        self.st = _prep_fit(X, clip=False)
        M = ExtraTreesRegressor if self.kind == "et" else RandomForestRegressor
        self.m = M(n_estimators=self.n, min_samples_leaf=self.leaf, max_features=self.mf, n_jobs=2,
                   random_state=self.seed).fit(_prep_apply(self.st, X), martingale_target(T, E))
        return self

    def predict(self, X):
        X = X[self.cols] if self.cols else X
        return self.m.predict(_prep_apply(self.st, X))


class RSF:
    """scikit-survival random survival forest (or extra survival trees); risk = predicted cumulative hazard sum."""
    def __init__(self, cols=None, n=300, leaf=15, mf=0.3, seed=0, extra=False):
        self.cols, self.n, self.leaf, self.mf, self.seed, self.extra = cols, n, leaf, mf, seed, extra

    def fit(self, X, T, E):
        from sksurv.ensemble import RandomSurvivalForest, ExtraSurvivalTrees
        X = X[self.cols] if self.cols else X
        self.st = _prep_fit(X, clip=False)
        y = np.array(list(zip(np.asarray(E, bool), np.asarray(T, float))), dtype=[("e", bool), ("t", float)])
        M = ExtraSurvivalTrees if self.extra else RandomSurvivalForest
        self.m = M(n_estimators=self.n, min_samples_leaf=self.leaf, max_features=self.mf, n_jobs=2,
                   random_state=self.seed, low_memory=True).fit(_prep_apply(self.st, X), y)
        return self

    def predict(self, X):
        X = X[self.cols] if self.cols else X
        return self.m.predict(_prep_apply(self.st, X))



def rank01(x):
    """Ranks scaled to (0, 1]; ties share their average rank. Only order matters for Harrell's C."""
    return pd.Series(np.asarray(x, float)).rank(method="average").values / max(len(x), 1)


class RankEnsemble:
    """Fit several survival rankers and average their within-batch ranks with fixed weights.
    Rank averaging makes members on different scales (log-hazard, martingale residual, cumulative hazard) comparable."""
    def __init__(self, members, weights=None):
        self.members, self.weights = members, weights

    def fit(self, X, T, E):
        self.fitted = [m().fit(X, T, E) for m in self.members]
        return self

    def predict_members(self, X):
        return np.column_stack([rank01(m.predict(X)) for m in self.fitted])

    def predict(self, X):
        P = self.predict_members(X)
        w = np.ones(P.shape[1]) if self.weights is None else np.asarray(self.weights, float)
        return P @ (w / w.sum())



def fit_clinical_rankers(frame, duration, observed):
    base_models = (
        CoxRidge(l2=1.0, cols=CORE).fit(frame, duration, observed),
        XGBCox(cols=NOSCHED).fit(frame, duration, observed),
        ETMart(cols=CORE).fit(frame, duration, observed),
    )
    settings = [(CORE, 31, 2, 340), (NOSCHED, 47, 2, 400),
                (NOSCHED, 89, 3, 245), (CORE, 97, 1, 540)]
    boosts = [
        XGBCox(cols=cols, seed=seed, max_depth=depth, rounds=rounds,
               min_child_weight=8, reg_lambda=8.0).fit(frame,duration,observed)
        for cols,seed,depth,rounds in settings
    ]
    trees = ETMart(cols=CORE, n=450, leaf=12, mf=.18, seed=73).fit(frame,duration,observed)
    clinical_columns = [c for c in CORE if c.startswith(("p_","m_","r_","s_","e_","q_"))]
    assert clinical_columns
    clinical = XGBCox(cols=clinical_columns, seed=57, rounds=300, max_depth=2).fit(frame,duration,observed)
    return base_models, boosts, trees, clinical


def score_clinical_panel(frame, panel):
    base_models, boosts, trees, clinical = panel
    ridge, boost, tree = [rank01(m.predict(frame)) for m in base_models]
    base_score = (ridge + boost + tree) / 3
    bagged_rank = np.mean([rank01(m.predict(frame)) for m in boosts], axis=0)
    extra_tree_rank = rank01(trees.predict(frame))
    domain_score = (.23 * ridge + .47 * (.25 * boost + .75 * bagged_rank)
                    + .30 * (.55 * tree + .45 * extra_tree_rank))
    broad_score = .65 * base_score + .35 * domain_score
    clinical_score = rank01(clinical.predict(frame))
    return rank01(.78 * broad_score + .22 * clinical_score)


def horizon_risk(frame, duration, observed, fields):
    from sklearn.ensemble import HistGradientBoostingClassifier

    models = []
    for horizon in (182, 365, 548, 730):
        known = (duration >= horizon) | (observed == 1)
        event_by_horizon = (observed == 1) & (duration < horizon)
        c_times = np.unique(duration[(observed == 0) & (duration < horizon)])
        # Kaplan-Meier estimate for the censoring distribution on training data.
        survival = np.cumprod([
            1 - np.sum((duration == t) & (observed == 0)) / np.sum(duration >= t)
            for t in c_times
        ])
        before = np.searchsorted(c_times, np.minimum(duration[known], horizon), side="left")
        weight = 1 / np.maximum(np.r_[1., survival][before], .2)
        model = HistGradientBoostingClassifier(max_iter=125, max_leaf_nodes=5,
                                               learning_rate=.045, l2_regularization=6)
        model.fit(frame.loc[known, fields], event_by_horizon[known], sample_weight=weight)
        models.append(model)
    return models



def compact_features(base, tables):
    """Measure disease burden, treatment history and change within the available landmark."""
    ids = base.USUBJID
    b = base.set_index("USUBJID")
    cols = ["AGEGROUP", "MENOSTAT", "META", "LOC", "STAGEINIT", "STAGEBSL",
            *[f"METALOC{i}" for i in range(1, 7)], *[f"RECSTATUS{i}" for i in range(1, 4)],
            *[f"THERAPY{i}" for i in range(1, 5)]]
    out = b[cols].astype(float).copy()
    grade = b.HISTGRAD.where(b.HISTGRAD.between(1, 4))
    out["grade_high"] = grade.ge(3).where(grade.notna()).astype(float)
    out["age_old"] = b.AGEGROUP.ge(4).where(b.AGEGROUP.notna()).astype(float)
    out["de_novo"] = b.STAGEINIT.eq(8).where(b.STAGEINIT.notna()).astype(float)
    out["initial_advanced"] = b.STAGEINIT.ge(5).where(b.STAGEINIT.notna()).astype(float)
    out["met_sites"] = b[[f"METALOC{i}" for i in range(1, 7)]].sum(axis=1, min_count=1)
    out["diagnosis_years"] = np.log1p((-b.STAGEINITDAY).clip(lower=0) / 365.25)
    out["recent_diagnosis"] = b.STAGEINITDAY.ge(-365).where(b.STAGEINITDAY.notna()).astype(float)

    medication = tables["PriorMED"].sort_values(["USUBJID", "PTMEDSTARTDAY"])
    prior = medication.loc[medication.PTMEDSTARTDAY.le(0)]
    g = prior.groupby("USUBJID")
    out["prior_any"] = ids.isin(prior.USUBJID).to_numpy(float)
    out["prior_classes"] = g.PTMEDNAM.nunique().reindex(out.index).fillna(0)
    out["prior_regimens"] = np.log1p(g.size().reindex(out.index).fillna(0))
    for setting in (1, 2, 3):
        out[f"prior_setting_{setting}"] = ids.isin(prior.loc[prior.PTMEDSET.eq(setting), "USUBJID"]).to_numpy(float)
    for key in ("PTMEDBRESP", "PTMEDREAS"):
        latest = prior.dropna(subset=[key]).groupby("USUBJID")[key].last()
        out[f"last_{key}"] = latest
    out["prior_progression"] = ids.isin(prior.loc[prior.PTMEDREAS.eq(1) | prior.PTMEDBRESP.eq(4), "USUBJID"]).to_numpy(float)
    last_end = prior.loc[prior.PTMEDENDDAY.le(0)].groupby("USUBJID").PTMEDENDDAY.max()
    out["treatment_free_years"] = np.log1p(-last_end / 365.25)
    out["recent_end"] = last_end.ge(-365).astype(float)
    out["prior_radiotherapy"] = ids.isin(tables["PriorRAD"].USUBJID).to_numpy(float)
    out["prior_surgery"] = ids.isin(tables["PriorSUR"].USUBJID).to_numpy(float)

    # Use clinical states and changes. Fixed windows have the same interpretation
    # even when different centres record different numbers of visits.
    domains = []
    spec = {"ECOG": ("ECOGDAY", {"ECOG": (1 / 4, 0)}),
            "QS1": ("QSDAY", {"SCORE1": (-.01, 1), "SCORE2": (-.01, 1), "SCORE3": (.01, 0)}),
            "QS2": ("QSDAY", {"SCORE4": (.01, 0), "SCORE5": (-.01, 1)})}
    for table, (day, measurements) in spec.items():
        records = tables[table]
        for code, (scale, offset) in measurements.items():
            current = records[["USUBJID", day, code]].dropna()
            current = current.assign(value=(current[code] * scale + offset).clip(0, 1))
            early = current.loc[current[day].between(-45, 14)].groupby("USUBJID").value.median()
            late = current.loc[current[day].between(56, 99)].groupby("USUBJID").value.median()
            out[f"{code}_base"] = early
            out[f"{code}_last"] = late
            out[f"{code}_change"] = late - early
            domains.append(code)
    # A combined QoL summary complements the individual symptom and function scores.
    for window in ("base", "last", "change"):
        out[f"qol_{window}"] = out[[f"{c}_{window}" for c in domains if c != "ECOG"]].mean(axis=1)
    out["ecog_nonzero_base"] = out.ECOG_base.gt(0).where(out.ECOG_base.notna()).astype(float)
    out["ecog_nonzero_last"] = out.ECOG_last.gt(0).where(out.ECOG_last.notna()).astype(float)

    vitals = tables["VS"].copy()
    vitals["pulse_pressure"] = vitals.SYSBP - vitals.DIABP
    vitals["pulse_ratio"] = vitals.HRTRATE / vitals.SYSBP.replace(0, np.nan)
    fields = ["WEIGHT", "HRTRATE", "SYSBP", "pulse_pressure", "pulse_ratio"]
    early = vitals.loc[vitals.VSTESTDAY.between(-45, 14)].groupby("USUBJID")[fields].median()
    late = vitals.loc[vitals.VSTESTDAY.between(56, 99)].groupby("USUBJID")[fields].median()
    for c in fields:
        out[f"{c}_base"] = early[c]
        out[f"{c}_last"] = late[c]
    out["weight_change_pct"] = (late.WEIGHT - early.WEIGHT) / early.WEIGHT.replace(0, np.nan)
    return out.reindex(ids).reset_index(drop=True).replace([np.inf, -np.inf], np.nan)




def load_pfn_for_trial(train, tabs, T, E, test, test_tabs):
    import hashlib
    import sys
    import tempfile
    from zipfile import ZipFile

    override = os.environ.get("NOVARTIS_PFN_PATH")
    if override:
        checkpoint = Path(override) / "survivalpfn_v0.1.pt"
    else:
        checkpoint = next(Path("/kaggle/input").rglob("survivalpfn_v0.1.pt"))
    expected_sha = "a7b844809ad2dc5a675384704f7b6d85dfb88e96b82031c4542ce90a4fd439bb"
    with checkpoint.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == expected_sha
    artifact = checkpoint.parent
    archive = artifact / "survivalpfn-inference.zip"
    if archive.exists():
        root = Path(os.environ.get("NOVARTIS_PFN_RUNTIME", tempfile.gettempdir()))
        source = root / "novartis-survivalpfn-v01"
        source.mkdir(parents=True, exist_ok=True)
        with ZipFile(archive) as bundle:
            bundle.extractall(source)
    elif (artifact / "survivalpfn" / "survival_estimator.py").exists():
        source = artifact
    else:
        source = artifact / "survivalpfn-inference"
        assert (source / "survivalpfn" / "survival_estimator.py").exists()
    sys.path.insert(0, str(source))
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
    import torch
    from survivalpfn import SurvivalEstimator

    torch.set_num_threads(3)
    torch.manual_seed(19)
    compact_train = compact_features(train, tabs)
    compact_test = compact_features(test, test_tabs)
    columns = compact_train.columns[compact_train.nunique() > 1]
    estimator = SurvivalEstimator(device="cpu", model_path=str(checkpoint))
    estimator.fit(X=compact_train[columns].to_numpy(np.float32),
                  T=(T-99).astype(np.float32), delta=E.astype(np.float32))
    return estimator, compact_test[columns]


def trial_pfn_ranks(estimator, features):
    distribution = estimator.predict_event_distribution(features.to_numpy(np.float32))
    median = -distribution.median().detach().cpu().numpy()
    rmst = -distribution.rmst().detach().cpu().numpy()
    assert np.isfinite(median).all() and np.isfinite(rmst).all()
    return .5 * rank01(median) + .5 * rank01(rmst)


def prepare(train, tabs, test, test_tabs):
    """Build the public feature table once and set the module-level column lists its models refer to."""
    global CORE, NOSCHED, clinical_fields
    F_all = build_features(train, tabs)
    keep = usable_columns(F_all)
    G = feature_groups(keep)
    CORE = [c for c in keep if c not in G["schedule"] and c not in G["sparse"]]
    NOSCHED = [c for c in keep if c not in G["schedule"]]
    clinical_fields = [c for c in CORE if c.startswith(("p_", "m_", "r_", "s_", "e_", "q_"))]
    FT = build_features(test, test_tabs).reindex(columns=F_all.columns) if test is not None else None
    return F_all[keep].reset_index(drop=True), (FT[keep].reset_index(drop=True) if FT is not None else None)
