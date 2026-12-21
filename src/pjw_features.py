# Adapted from goodpjw2008's public notebook
# "Novartis BC | Two-Study Survival Blend | LB 0.71", whose port credits
# prvsiyan, kalidenaiarys and other Apache-2.0 public recipes.
# See references/ATTRIBUTION.md.  Only this notebook's compact clinical feature
# builder/constants are used here; the original copy is kept for audit.
import warnings; warnings.filterwarnings("ignore")
"""Patient-level feature builder. One row per patient, indexed by USUBJID (same order as base)."""
import numpy as np
import pandas as pd

DAYCOL = {"VS": "VSTESTDAY", "ECOG": "ECOGDAY", "ECG": "ECGDAY", "QS1": "QSDAY", "QS2": "QSDAY"}
LONG_VARS = {
    "VS": ["HRTRATE", "DIABP", "SYSBP", "WEIGHT", "BMI", "PP"],
    "ECOG": ["ECOG"],
    "ECG": ["QTCFTIME", "QTINTERV", "RRINTERV", "EGHEARTRAT"],
    "QS1": ["SCORE1", "SCORE2", "SCORE3"],
    "QS2": ["SCORE4", "SCORE5"],
}
SPARSE_PREFIX = ("SAESOC_", "SAEHLG_", "CTCSOC_", "CTCHLG_", "MHSOC_", "MHHLG_", "CMATC_")
COUNT_BLOCKS = ["SAESOC", "SAEHLG", "CTCSOC", "CTCHLG", "MHSOC", "MHHLG", "CMATC"]


def _long_summary(df, dcol, vcols, prefix, ids):
    out = pd.DataFrame(index=ids)
    df = df.dropna(subset=[dcol])
    df = df[df[dcol] >= -365]
    # patient-day median
    vcols = [v for v in vcols if v in df.columns]
    d0 = df.groupby(["USUBJID", dcol])[vcols].median().reset_index().sort_values(["USUBJID", dcol])
    for v in vcols:
        d = d0[["USUBJID", dcol, v]].dropna()
        if d.empty:
            continue
        g = d.groupby("USUBJID")[v]
        x = d[dcol].astype(float)
        y = d[v].astype(float)
        s = pd.DataFrame({"USUBJID": d.USUBJID, "x": x, "y": y, "xx": x * x, "xy": x * y})
        S = s.groupby("USUBJID").agg(n=("x", "size"), sx=("x", "sum"), sy=("y", "sum"), sxx=("xx", "sum"), sxy=("xy", "sum"))
        den = S.n * S.sxx - S.sx ** 2
        slope = (S.n * S.sxy - S.sx * S.sy) / den.where(den > 1e-9)
        early = d[d[dcol] <= 14].copy()
        early["k"] = early[dcol].abs()
        base = early.sort_values(["USUBJID", "k"]).groupby("USUBJID")[v].first()
        late = d[d[dcol] > 14].groupby("USUBJID")[v].last()
        late56 = d[d[dcol] >= 56].groupby("USUBJID")[v].last()
        r = pd.DataFrame({
            f"{prefix}{v}_first": g.first(), f"{prefix}{v}_last": g.last(),
            f"{prefix}{v}_min": g.min(), f"{prefix}{v}_max": g.max(),
            f"{prefix}{v}_mean": g.mean(), f"{prefix}{v}_slope": slope * 30.0,
        })
        r[f"{prefix}{v}_base"] = base
        r[f"{prefix}{v}_late"] = late
        r[f"{prefix}{v}_late56"] = late56
        r[f"{prefix}{v}_chg"] = late - base
        out = out.join(r)
    return out


def build_features(base, tabs):
    ids = base.USUBJID.values
    b = base.set_index("USUBJID")
    F = pd.DataFrame(index=ids)

    # ---------------- patient table ----------------
    F["p_age"] = b.AGEGROUP
    F["p_meno"] = b.MENOSTAT
    F["p_premeno"] = (b.MENOSTAT == 1).astype(float)
    for code in (1, 2, 3, 97, 98):
        F[f"p_eth{code}"] = (b.ETHNIC == code).astype(float)
    F["p_stageinit"] = b.STAGEINIT
    F["p_stageinit_na"] = b.STAGEINIT.isna().astype(float)
    F["p_denovo"] = (b.STAGEINIT == 8).astype(float)
    F["p_early_stage"] = b.STAGEINIT.between(0, 4).astype(float)
    F["p_stage3"] = b.STAGEINIT.between(5, 7).astype(float)
    F["p_stagebsl"] = b.STAGEBSL
    F["p_stagebsl4"] = (b.STAGEBSL == 8).astype(float)
    dx = (-b.STAGEINITDAY).clip(lower=0)
    F["p_dx_days"] = dx
    F["p_logdx"] = np.log1p(dx)
    # disease-free interval proxy: recurrent patients with long time since diagnosis
    F["p_recur_dx"] = np.where(b.STAGEINIT == 8, 0.0, np.log1p(dx))
    F["p_dx_lt1y"] = (dx < 365).astype(float).where(dx.notna())
    F["p_dx_lt2y"] = (dx < 730).astype(float).where(dx.notna())
    F["p_meta"] = b.META
    F["p_loc"] = b.LOC
    ml = b[[f"METALOC{k}" for k in range(1, 7)]]
    for k in range(1, 7):
        F[f"p_metaloc{k}"] = b[f"METALOC{k}"]
    F["p_nmeta"] = ml.sum(axis=1, min_count=1)
    F["p_nmeta_na"] = ml.isna().all(axis=1).astype(float)
    for k in range(1, 4):
        F[f"p_rec{k}"] = b[f"RECSTATUS{k}"]
    F["p_grade"] = b.HISTGRAD.where(b.HISTGRAD.between(1, 4))
    F["p_grade3"] = (b.HISTGRAD >= 3).astype(float).where(b.HISTGRAD.between(1, 4))
    F["p_ae_rib1"] = (b.AEACNRIB == 1).astype(float)
    F["p_ae_rib2"] = (b.AEACNRIB == 2).astype(float)
    F["p_ae_rib_any"] = b.AEACNRIB.notna().astype(float)
    for k in range(1, 6):
        F[f"p_ther{k}"] = b[f"THERAPY{k}"]
    F["p_nther"] = b[[f"THERAPY{k}" for k in range(1, 6)]].sum(axis=1)
    for c in ("SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT"):
        F[f"c_{c}"] = b[c]
    for block in COUNT_BLOCKS:
        cols = [c for c in b.columns if c.startswith(block + "_")]
        cnt = b[cols].fillna(0)
        F[f"c_{block}_distinct"] = (cnt > 0).sum(axis=1)
    sparse = [c for c in b.columns if c.startswith(SPARSE_PREFIX)]
    S = b[sparse].fillna(0)
    S.columns = ["sp_" + c for c in sparse]
    F = F.join(S)

    # ---------------- longitudinal ----------------
    vs = tabs["VS"].copy()
    if len(vs):
        h = vs.HEIGHT.where(vs.HEIGHT.between(130, 210)).groupby(vs.USUBJID).median()
        vs["BMI"] = vs.WEIGHT / (vs.USUBJID.map(h) / 100.0) ** 2
        vs["PP"] = vs.SYSBP - vs.DIABP
    pre = {"VS": "v_", "ECOG": "e_", "ECG": "g_", "QS1": "q_", "QS2": "q_"}
    for t, vars_ in LONG_VARS.items():
        df = vs if t == "VS" else tabs[t].copy()
        if t == "ECG" and len(df):
            df["QTCFTIME"] = df.QTCFTIME.clip(300, 650)
            df["RRINTERV"] = df.RRINTERV.clip(300, 1600)
        if len(df):
            F = F.join(_long_summary(df, DAYCOL[t], vars_, pre[t], ids))
            dd = df.dropna(subset=[DAYCOL[t]])
            F[f"n_{t}"] = dd.groupby("USUBJID").size().reindex(ids).fillna(0).values
            F[f"n_{t}_days"] = dd.groupby("USUBJID")[DAYCOL[t]].nunique().reindex(ids).fillna(0).values
            F[f"n_{t}_fu"] = dd[dd[DAYCOL[t]] > 14].groupby("USUBJID")[DAYCOL[t]].nunique().reindex(ids).fillna(0).values
            F[f"n_{t}_lastday"] = dd.groupby("USUBJID")[DAYCOL[t]].max().reindex(ids).values
        else:
            F[f"n_{t}"] = 0.0
            F[f"n_{t}_days"] = 0.0
            F[f"n_{t}_fu"] = 0.0
            F[f"n_{t}_lastday"] = np.nan
    if "v_WEIGHT_base" in F:
        F["v_wpct"] = 100 * (F.v_WEIGHT_late - F.v_WEIGHT_base) / F.v_WEIGHT_base
        F["v_wpct_all"] = 100 * (F.v_WEIGHT_last - F.v_WEIGHT_first) / F.v_WEIGHT_first
    if "e_ECOG_max" in F:
        F["e_worse"] = (F.e_ECOG_last > F.e_ECOG_first).astype(float).where(F.e_ECOG_last.notna())
        F["e_ge1_base"] = (F.e_ECOG_base >= 1).astype(float).where(F.e_ECOG_base.notna())
        F["e_ge2_max"] = (F.e_ECOG_max >= 2).astype(float).where(F.e_ECOG_max.notna())
    ecg = tabs["ECG"]
    if len(ecg):
        F["g_qtcat_max"] = ecg.groupby("USUBJID").QTINTERCAT.max().reindex(ids).values
        F["g_qtcf_gt480"] = (ecg.QTCFTIME > 480).groupby(ecg.USUBJID).sum().reindex(ids).values

    # ---------------- prior systemic therapy ----------------
    m = tabs["PriorMED"].copy()
    if len(m):
        g = m.groupby("USUBJID")
        F["m_n"] = g.size()
        F["m_nclass"] = g.PTMEDNAM.nunique()
        for k in range(1, 7):
            F[f"m_cls{k}"] = (m.PTMEDNAM == k).groupby(m.USUBJID).sum()
        for k in (1, 2, 3):
            F[f"m_set{k}"] = (m.PTMEDSET == k).groupby(m.USUBJID).sum()
        F["m_setna"] = m.PTMEDSET.isna().groupby(m.USUBJID).sum()
        F["m_reas_prog"] = (m.PTMEDREAS == 1).groupby(m.USUBJID).sum()
        F["m_reas_other"] = (m.PTMEDREAS == 2).groupby(m.USUBJID).sum()
        for k in (1, 2, 3, 4):
            F[f"m_resp{k}"] = (m.PTMEDBRESP == k).groupby(m.USUBJID).sum()
        F["m_resp_best"] = g.PTMEDBRESP.min()
        F["m_resp_worst"] = g.PTMEDBRESP.max()
        F["m_last_end"] = np.log1p((-g.PTMEDENDDAY.max()).clip(lower=0))
        F["m_first_start"] = np.log1p((-g.PTMEDSTARTDAY.min()).clip(lower=0))
        F["m_last_start"] = np.log1p((-g.PTMEDSTARTDAY.max()).clip(lower=0))
        F["m_ongoing"] = (m.PTMEDENDDAY.isna() | (m.PTMEDENDDAY > 0)).groupby(m.USUBJID).sum()
        dur = (m.PTMEDENDDAY - m.PTMEDSTARTDAY)
        F["m_dur_max"] = np.log1p(dur.clip(lower=0).groupby(m.USUBJID).max())
        F["m_dur_sum"] = np.log1p(dur.clip(lower=0).groupby(m.USUBJID).sum())
        # recent therapy ended < 1y / 2y before baseline (relapse on/after adjuvant)
        F["m_end_lt1y"] = (m.PTMEDENDDAY > -365).groupby(m.USUBJID).sum()
        F["m_end_lt2y"] = (m.PTMEDENDDAY > -730).groupby(m.USUBJID).sum()
        # adjuvant endocrine-like (class != 5) ended recently -> endocrine resistance proxy
        adj = m[(m.PTMEDSET == 1)]
        F["m_adj_last_end"] = np.log1p((-adj.groupby("USUBJID").PTMEDENDDAY.max()).clip(lower=0))
        for k in (1, 2, 3, 4, 5):
            mk = m[m.PTMEDNAM == k]
            F[f"m_cls{k}_last_end"] = np.log1p((-mk.groupby("USUBJID").PTMEDENDDAY.max()).clip(lower=0))
        F["m_prog_recent"] = ((m.PTMEDREAS == 1) & (m.PTMEDENDDAY > -730)).groupby(m.USUBJID).sum()
        F["m_adv"] = ((m.PTMEDSET == 3) | (m.PTMEDREAS == 1)).groupby(m.USUBJID).sum()
    r = tabs["PriorRAD"]
    if len(r):
        g = r.groupby("USUBJID")
        F["r_n"] = g.size()
        F["r_last_end"] = np.log1p((-g.RADIOENDDAY.max()).clip(lower=0))
        F["r_first_start"] = np.log1p((-g.RADIOSTARTDAY.min()).clip(lower=0))
        for k in range(1, 7):
            F[f"r_loc{k}"] = (r.RADIOLOC == k).groupby(r.USUBJID).sum()
        for k in (1, 2, 3):
            F[f"r_set{k}"] = (r.RADIOSET == k).groupby(r.USUBJID).sum()
        F["r_recent"] = (r.RADIOSTARTDAY > -365).groupby(r.USUBJID).sum()
    s = tabs["PriorSUR"]
    if len(s):
        g = s.groupby("USUBJID")
        F["s_n"] = g.size()
        F["s_last"] = np.log1p((-g.SURGERYDAY.max()).clip(lower=0))
        F["s_first"] = np.log1p((-g.SURGERYDAY.min()).clip(lower=0))
        F["s_resid"] = (s.SURGERYRESIDIS == 1).groupby(s.USUBJID).sum()
        F["s_resid0"] = (s.SURGERYRESIDIS == 0).groupby(s.USUBJID).sum()
        F["s_resid_na"] = (s.SURGERYRESIDIS >= 98).groupby(s.USUBJID).sum()
        F["s_recent"] = (s.SURGERYDAY > -365).groupby(s.USUBJID).sum()
    zero_fill = [c for c in F.columns if c.startswith(("m_n", "m_ncl", "m_cls", "m_set", "m_reas", "m_resp1", "m_resp2",
                                                       "m_resp3", "m_resp4", "m_ongoing", "m_end_lt", "m_prog", "m_adv",
                                                       "r_n", "r_loc", "r_set", "r_recent", "s_n", "s_resid", "s_recent"))
                 and not c.endswith("_last_end")]
    for c in zero_fill:
        F[c] = F[c].fillna(0)
    for c in ("m_n", "r_n", "s_n"):
        if c not in F:
            F[c] = 0.0
    F["n_prior_any"] = F["m_n"] + F["r_n"] + F["s_n"]
    F["has_prior_med"] = (F["m_n"] > 0).astype(float)
    F["has_prior_rad"] = (F["r_n"] > 0).astype(float)
    F["has_prior_sur"] = (F["s_n"] > 0).astype(float)

    # ---------------- recency encodings (0 = never / long ago, 1 = at baseline) ----------------
    def rec(series, scale):
        yrs = (-series).clip(lower=0) / 365.25
        return np.exp(-yrs / scale).reindex(ids).fillna(0.0).values

    m = tabs["PriorMED"]
    r = tabs["PriorRAD"]
    s = tabs["PriorSUR"]
    for sc in (1.0, 3.0):
        tag = f"{int(sc)}"
        if len(m):
            g = m.groupby("USUBJID")
            F[f"x_med_end_r{tag}"] = rec(g.PTMEDENDDAY.max().fillna(g.PTMEDSTARTDAY.max()), sc)
            F[f"x_med_start_r{tag}"] = rec(g.PTMEDSTARTDAY.max(), sc)
            F[f"x_med_first_r{tag}"] = rec(g.PTMEDSTARTDAY.min(), sc)
            for k in (2, 4, 5):
                mk = m[m.PTMEDNAM == k]
                F[f"x_cls{k}_end_r{tag}"] = rec(mk.groupby("USUBJID").PTMEDENDDAY.max(), sc)
            adj = m[m.PTMEDSET == 1]
            F[f"x_adj_end_r{tag}"] = rec(adj.groupby("USUBJID").PTMEDENDDAY.max(), sc)
            pg = m[m.PTMEDREAS == 1]
            F[f"x_prog_end_r{tag}"] = rec(pg.groupby("USUBJID").PTMEDENDDAY.max(), sc)
        if len(r):
            F[f"x_rad_end_r{tag}"] = rec(r.groupby("USUBJID").RADIOENDDAY.max(), sc)
        if len(s):
            F[f"x_sur_r{tag}"] = rec(s.groupby("USUBJID").SURGERYDAY.max(), sc)
        # diagnosis recency only for recurrent (non de novo) patients
        dxr = pd.Series(b.STAGEINITDAY.values, index=ids).where(b.STAGEINIT.values != 8)
        F[f"x_dx_recur_r{tag}"] = rec(dxr, sc)
    # any prior event (therapy/rad/surgery) most recent
    allev = []
    if len(m):
        allev.append(m[["USUBJID"]].assign(d=m.PTMEDENDDAY.fillna(m.PTMEDSTARTDAY)))
    if len(r):
        allev.append(r[["USUBJID"]].assign(d=r.RADIOENDDAY.fillna(r.RADIOSTARTDAY)))
    if len(s):
        allev.append(s[["USUBJID"]].assign(d=s.SURGERYDAY))
    if allev:
        a = pd.concat(allev).groupby("USUBJID").d.max()
        F["x_any_r1"] = rec(a, 1.0)
        F["x_any_r3"] = rec(a, 3.0)
        F["x_any_yrs"] = ((-a).clip(lower=0) / 365.25).reindex(ids).values

    # ---------------- line-of-therapy flags (pretreated / endocrine-resistant proxies) ----------------
    def flag(rows):
        if not len(m):
            return np.zeros(len(ids))
        return pd.Series(ids).isin(m.loc[rows, "USUBJID"]).values.astype(float)
    if len(m):
        F["b_recent_or_ongoing"] = flag((m.PTMEDENDDAY > -365) | m.PTMEDENDDAY.isna())
        F["b_recent_6m"] = flag((m.PTMEDENDDAY > -183) | m.PTMEDENDDAY.isna())
        F["b_prog_1y"] = flag((m.PTMEDREAS == 1) & (m.PTMEDENDDAY > -365))
        F["b_adv"] = flag(m.PTMEDSET == 3)
        F["b_adv_or_prog"] = np.maximum(F["b_adv"].values, F["b_prog_1y"].values)
    else:
        for c in ("b_recent_or_ongoing", "b_recent_6m", "b_prog_1y", "b_adv", "b_adv_or_prog"):
            F[c] = 0.0
    return F.astype(float)


def groups(cols):
    return {
        "sched": [c for c in cols if c.startswith("n_")],
        "count": [c for c in cols if c.startswith("c_")],
        "sparse": [c for c in cols if c.startswith("sp_")],
        "long": [c for c in cols if c[:2] in ("v_", "e_", "g_", "q_")],
        "prior": [c for c in cols if c[:2] in ("m_", "r_", "s_", "x_", "b_")] + [c for c in cols if c.startswith("has_prior")],
        "patient": [c for c in cols if c.startswith("p_")],
    }


def usable(F, min_minor=10):
    keep = []
    for c in F.columns:
        x = F[c]
        if x.nunique(dropna=True) <= 1:
            continue
        xf = x.fillna(-999)
        if (xf != xf.mode().iloc[0]).sum() < min_minor:
            continue
        keep.append(c)
    return keep
