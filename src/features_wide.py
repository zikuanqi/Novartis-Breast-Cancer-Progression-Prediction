"""Wide clinical feature table for registry training.

Adapted from the Apache-2.0 public notebook
`kalidenaiarys/novartis-lb-0-71-clinical-cox-domain-ranks` (feature builder and
group definitions), with attribution retained for derivative work.  The
feature table intentionally has several named views so models can choose
between a schedule-free clinical view, a broad view, and the full table.
"""
from __future__ import annotations

from typing import Dict, Iterable

import numpy as np
import pandas as pd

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
    """Per-patient first/last/min/max/mean, OLS slope, baseline, late and delta."""
    out = []
    df = df.sort_values([idcol, dcol])
    for v in vcols:
        if v not in df.columns:
            continue
        d = df[[idcol, dcol, v]].dropna()
        if d.empty:
            continue
        g = d.groupby(idcol)
        x, y = d[dcol].astype(float), d[v].astype(float)
        s = pd.DataFrame({idcol: d[idcol], "x": x, "y": y, "xx": x * x, "xy": x * y})
        S = s.groupby(idcol).agg(n=("x", "size"), sx=("x", "sum"), sy=("y", "sum"), sxx=("xx", "sum"), sxy=("xy", "sum"))
        den = S.n * S.sxx - S.sx ** 2
        slope = np.where(den > 1e-9, (S.n * S.sxy - S.sx * S.sy) / den.replace(0, np.nan), np.nan) * 30.0
        r = pd.DataFrame({
            f"{prefix}{v}_first": g[v].first(), f"{prefix}{v}_last": g[v].last(),
            f"{prefix}{v}_min": g[v].min(), f"{prefix}{v}_max": g[v].max(),
            f"{prefix}{v}_mean": g[v].mean(), f"{prefix}{v}_slope": pd.Series(slope, index=S.index),
        })
        early = d[d[dcol] <= 14].assign(k=lambda z: np.where(z[dcol] <= 0, -z[dcol], 1000 + z[dcol]))
        base = early.sort_values([idcol, "k"]).groupby(idcol)[v].first()
        late = d[d[dcol] >= 56].groupby(idcol)[v].last()
        r[f"{prefix}{v}_base"] = base
        r[f"{prefix}{v}_late"] = late
        r[f"{prefix}{v}_dlate"] = late - base
        out.append(r)
    return pd.concat(out, axis=1) if out else pd.DataFrame()


def build_wide_features(base: pd.DataFrame, tabs: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return a patient-level table indexed by USUBJID.  Caller aligns column order."""
    ids = base.USUBJID.values
    F = pd.DataFrame(index=ids)
    b = base.set_index("USUBJID")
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
        if f"n_{t}_days" not in F:
            F[f"n_{t}_days"] = 0.0
    if "v_WEIGHT_base" in F:
        F["v_wpct"] = 100 * (F.v_WEIGHT_late - F.v_WEIGHT_base) / F.v_WEIGHT_base
        F["v_wpct_last"] = 100 * (F.v_WEIGHT_last - F.v_WEIGHT_first) / F.v_WEIGHT_first
    if "e_ECOG_max" in F:
        F["e_worse"] = (F.e_ECOG_last > F.e_ECOG_first).astype(float).where(F.e_ECOG_last.notna())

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
        for k in range(1, 4):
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
    count_prefixes = ("m_cls", "m_set", "m_reas", "m_resp_pd", "m_ongoing", "m_recent", "r_loc", "r_set", "s_resid")
    for c in [c for c in F.columns if c.startswith(count_prefixes)]:
        F[c] = F[c].fillna(0)
    F["n_prior_any"] = F.get("m_n", 0) + F.get("r_n", 0) + F.get("s_n", 0)
    hist = [c for c in ("p_dx_days", "m_first_start", "r_first_start", "s_first") if c in F]
    F["p_hist_days"] = F[hist].max(axis=1)
    return F.astype(float)


def feature_groups(cols: Iterable[str]) -> Dict[str, list[str]]:
    cols = list(cols)
    return {
        "schedule": [c for c in cols if c.startswith("n_")],
        "recording": [c for c in cols if c.startswith(RECORDING_COLS)],
        "sparse": [c for c in cols if c.startswith(SPARSE_PREFIX)],
        "long": [c for c in cols if c[:2] in ("v_", "e_", "g_", "q_")],
        "prior": [c for c in cols if c[:2] in ("m_", "r_", "s_")],
        "patient": [c for c in cols if c.startswith("p_")],
    }


def usable_columns(F_train: pd.DataFrame, min_nonzero: int = 10) -> list[str]:
    keep = []
    for c in F_train.columns:
        x = F_train[c]
        if x.nunique(dropna=True) <= 1:
            continue
        z = x.fillna(0)
        if int((z != z.mode().iloc[0]).sum()) < min_nonzero:
            continue
        keep.append(c)
    return keep
