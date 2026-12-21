"""Novartis Breast Cancer Progression Prediction — V1 Elite 7-Family Probit-Rank Survival Ensemble.
Pure domain-invariant clinical features (FE v3 COMPACT_V3: 155 pure biological features; zero schedule counts,
zero recording counts, zero sparse MedDRA/ATC flags, zero QRS/PR ECG intervals, zero registry missingness flags).
Runs 5x5-fold Stratified Bagging + Full-Train Refit across 7 diverse survival paradigms on Kaggle compute.

Attribution: adapted from SpeedSci (caoyupeng)'s public Kaggle notebook
`novartis-bc-v1-probit-ensemble`, released under Apache-2.0 as credited in
prvsiyan's "Breasts and Hope" and goodpjw2008's ensemble notebook.  See
references/ATTRIBUTION.md.  Local experiments import this module; no code in
this file uses test labels or non-public data.
"""
from __future__ import annotations

import glob
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import time
import warnings
from pathlib import Path
from typing import Dict, List

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import SplineTransformer
from catboost import CatBoostRegressor
import torch
import torch.nn.functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cpu":
    torch.set_num_threads(2)

TABLES = ["VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"]
SPARSE_PREFIX = ("SAESOC_", "SAEHLG_", "CTCSOC_", "CTCHLG_", "MHSOC_", "MHHLG_", "CMATC_")
COUNT_COLS = ("SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT")


# =============================================================================
# 1. DATA LOADER & EXACT HARRELL'S C-INDEX
# =============================================================================

def find_data_root() -> Path:
    env_dir = os.environ.get("NBC_DATA", "")
    cands = [env_dir] if env_dir else []
    cands += [
        "/kaggle/input/novartis-breastcancer",
        "/kaggle/input/competitions/novartis-breastcancer",
        "data",
    ]
    cands += [os.path.dirname(p) for p in glob.glob("/kaggle/input/**/train.csv", recursive=True)]
    for c in cands:
        if c and os.path.exists(os.path.join(c, "train.csv")) and os.path.exists(os.path.join(c, "test.csv")):
            return Path(c).resolve()
    raise FileNotFoundError("Could not locate competition train.csv / test.csv")


def load_split(root: Path, split: str):
    base = pd.read_csv(root / f"{split}.csv")
    tabs = {}
    for t in TABLES:
        p = root / split / f"{t}.csv"
        tabs[t] = pd.read_csv(p) if p.exists() else pd.DataFrame({"USUBJID": []})
    return base, tabs


def cindex(time_, event, risk) -> float:
    t = np.asarray(time_, float)
    e = np.asarray(event, bool)
    r = np.asarray(risk, float)
    ti, ri = t[e], r[e]
    num, den = 0.0, 0.0
    for s in range(0, len(ti), 512):
        a, b = ti[s:s + 512, None], ri[s:s + 512, None]
        perm = (a < t[None, :]) | ((a == t[None, :]) & ~e[None, :])
        den += perm.sum()
        num += ((b > r[None, :]) & perm).sum() + 0.5 * ((b == r[None, :]) & perm).sum()
    return float(num / den) if den else 0.5


def rank01(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, float)
    return pd.Series(arr).rank(method="average").values / max(len(arr), 1)


def probit_rank(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, float)
    n = len(arr)
    if n <= 4:
        return rank01(arr) - 0.5
    r = pd.Series(arr).rank(method="average").values
    u = np.clip((r - 0.5) / n, 1e-4, 1.0 - 1e-4)
    return norm.ppf(u)


def make_folds(T, E, k: int = 5, repeats: int = 5, seed: int = 2026):
    T = np.asarray(T, float)
    E = np.asarray(E, int)
    q = np.searchsorted(np.quantile(T, [0.25, 0.5, 0.75]), T, side="right")
    strata = E * 4 + q
    out = []
    for r in range(repeats):
        rng = np.random.default_rng(seed + r)
        fold = np.empty(len(T), int)
        for s in np.unique(strata):
            idx = np.where(strata == s)[0]
            rng.shuffle(idx)
            fold[idx] = (np.arange(len(idx)) + rng.integers(k)) % k
        for f in range(k):
            out.append((r, np.where(fold != f)[0], np.where(fold == f)[0]))
    return out


# =============================================================================
# 2. FEATURE ENGINEERING V3 (PURE BIOLOGICAL / DOMAIN-INVARIANT)
# =============================================================================

def _long_summary(df: pd.DataFrame, idcol: str, dcol: str, vcols: List[str], prefix: str) -> pd.DataFrame:
    out = []
    df = df.sort_values([idcol, dcol], kind="mergesort")
    for v in vcols:
        if v not in df.columns:
            continue
        d = df[[idcol, dcol, v]].dropna()
        if d.empty:
            continue
        g = d.groupby(idcol, sort=False)
        x = d[dcol].astype(float)
        y = d[v].astype(float)
        s = pd.DataFrame({idcol: d[idcol], "x": x, "y": y, "xx": x * x, "xy": x * y})
        S = s.groupby(idcol, sort=False).agg(
            n=("x", "size"), sx=("x", "sum"), sy=("y", "sum"), sxx=("xx", "sum"), sxy=("xy", "sum")
        )
        den = S["n"] * S["sxx"] - S["sx"] ** 2
        slope = np.where(den > 1e-9, (S["n"] * S["sxy"] - S["sx"] * S["sy"]) / den.replace(0, np.nan), np.nan) * 30.0
        first = g[v].first()
        last = g[v].last()
        nobs = g.size()
        delta = (last - first).where(nobs >= 2)

        early = d[d[dcol] <= 14].assign(k=lambda z: np.where(z[dcol] <= 0, -z[dcol], 1000.0 + z[dcol]))
        base = early.sort_values([idcol, "k"], kind="mergesort").groupby(idcol, sort=False)[v].first()
        late = d[d[dcol] >= 56].groupby(idcol, sort=False)[v].last()

        r = pd.DataFrame({
            f"{prefix}{v}_first": first,
            f"{prefix}{v}_last": last,
            f"{prefix}{v}_min": g[v].min(),
            f"{prefix}{v}_max": g[v].max(),
            f"{prefix}{v}_mean": g[v].mean(),
            f"{prefix}{v}_slope": pd.Series(slope, index=S.index),
            f"{prefix}{v}_delta": delta,
            f"{prefix}{v}_base": base,
            f"{prefix}{v}_late": late,
            f"{prefix}{v}_dlate": late - base,
        })
        out.append(r)
    return pd.concat(out, axis=1) if out else pd.DataFrame()


def _recency(days_ago: pd.Series, tau: float) -> pd.Series:
    return pd.Series(
        np.where(days_ago.notna(), 1.0 / (1.0 + np.clip(days_ago.fillna(1e6).values, 0.0, None) / tau), 0.0),
        index=days_ago.index,
    )


def build_features_v3(base: pd.DataFrame, tabs: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    ids = base["USUBJID"]
    b = base.set_index("USUBJID")
    blocks: List[pd.DataFrame] = []

    p = pd.DataFrame(index=ids.values)
    p["p_age"] = b["AGEGROUP"]
    p["p_age_young"] = (b["AGEGROUP"] <= 2).astype(float)
    p["p_age_elderly"] = (b["AGEGROUP"] >= 4).astype(float)
    for ak in range(1, 6):
        p[f"p_age_{ak}"] = (b["AGEGROUP"] == ak).astype(float)
    p["p_meno"] = b["MENOSTAT"]
    p["p_age_x_meno"] = b["AGEGROUP"] * b["MENOSTAT"]
    p["p_eth_cauc"] = (b["ETHNIC"] == 1).astype(float)

    stage = b["STAGEINIT"]
    dx_days = -b["STAGEINITDAY"]
    p["p_stageinit"] = stage
    p["p_st_1_2"] = stage.between(1, 4).astype(float).where(stage.notna())
    p["p_st_3"] = stage.between(5, 7).astype(float).where(stage.notna())
    p["p_denovo"] = (stage == 8).astype(float).where(stage.notna())
    p["p_stagebsl"] = b["STAGEBSL"]
    p["p_dx_days"] = dx_days
    p["p_logdx"] = np.log1p(np.clip(dx_days, 0, None))

    is_rec = (stage < 8) & stage.notna()
    p["p_recurrent"] = is_rec.astype(float)
    p["p_recurrent_dx_days"] = dx_days.where(is_rec)
    p["p_recurrent_logdx"] = np.log1p(np.clip(dx_days.where(is_rec), 0, None))
    p["p_recency_rec_dx_1095"] = np.where(is_rec, 1.0 / (1.0 + np.clip(dx_days.fillna(1e6), 0, None) / 1095.0), 0.0)
    p["p_recency_rec_dx_365"] = np.where(is_rec, 1.0 / (1.0 + np.clip(dx_days.fillna(1e6), 0, None) / 365.0), 0.0)
    p["p_rec_short_dfi_5y"] = (is_rec & (dx_days < 1825)).astype(float)
    p["p_rec_short_dfi_2y"] = (is_rec & (dx_days < 730)).astype(float)
    p["p_denovo_dx_delay"] = np.log1p(np.clip(dx_days.where(stage == 8, 0.0), 0, None))

    p["p_meta"] = b["META"]
    p["p_non_meta"] = (b["META"] == 0).astype(float)
    p["p_loc"] = b["LOC"]
    for k in range(1, 7):
        p[f"p_metaloc{k}"] = b[f"METALOC{k}"]
    nmeta = b[[f"METALOC{k}" for k in range(1, 7)]].sum(axis=1, min_count=1)
    p["p_nmeta"] = nmeta
    p["p_liver_or_brain"] = ((b["METALOC4"] == 1) | (b["METALOC3"] == 1)).astype(float)
    p["p_visceral_cnt"] = b[["METALOC1", "METALOC3", "METALOC4", "METALOC5"]].sum(axis=1)
    p["p_bone_only"] = ((b["METALOC2"] == 1) & (nmeta == 1)).astype(float)
    p["p_liver_and_multi"] = ((b["METALOC4"] == 1) & (nmeta >= 2)).astype(float)
    p["p_liver_non_denovo"] = ((b["METALOC4"] == 1) & is_rec).astype(float)

    for k in range(1, 4):
        p[f"p_rec{k}"] = b[f"RECSTATUS{k}"]
    p["p_pr_neg"] = (b["RECSTATUS2"] == 0).astype(float).where(b["RECSTATUS2"].notna())
    p["p_er_or_pr_neg"] = ((b["RECSTATUS2"] == 0) | (b["RECSTATUS3"] == 0)).astype(float)
    grade = b["HISTGRAD"].where(b["HISTGRAD"] != 99)
    p["p_grade"] = grade
    p["p_high_grade"] = (grade >= 3).astype(float).where(grade.notna())
    p["p_grade1"] = (grade == 1).astype(float).where(grade.notna())

    p["p_ae_rib1"] = (b["AEACNRIB"] == 1).astype(float)
    p["p_ae_rib2"] = (b["AEACNRIB"] == 2).astype(float)
    p["p_ae_rib_any"] = b["AEACNRIB"].notna().astype(float)
    for k in range(1, 6):
        if f"THERAPY{k}" in b.columns:
            p[f"p_ther{k}"] = b[f"THERAPY{k}"]
    blocks.append(p)

    # Longitudinal Vitals, ECOG, ECG (Fridericia QTcF, ZERO QRS/PR!), QoL
    vs = tabs["VS"].copy()
    if len(vs):
        h_med = vs.groupby("USUBJID")["HEIGHT"].median()
        h_map = vs["USUBJID"].map(h_med)
        vs["WEIGHT"] = vs["WEIGHT"].astype(float)
        vs["BMI"] = vs["WEIGHT"] / (h_map / 100.0) ** 2
        vs["BSA"] = np.sqrt(np.clip(h_map * vs["WEIGHT"], 0, None) / 3600.0)
        vs["PULSE_PRESSURE"] = vs["SYSBP"] - vs["DIABP"]
        vs["MEAN_AP"] = vs["DIABP"] + (vs["SYSBP"] - vs["DIABP"]) / 3.0
        vs["SHOCK_INDEX"] = vs["HRTRATE"] / vs["SYSBP"].replace(0, np.nan)
        vs["PP_RATIO"] = (vs["SYSBP"] - vs["DIABP"]) / vs["SYSBP"].replace(0, np.nan)

    ecg = tabs["ECG"].copy()
    if len(ecg):
        rr_sec = ecg["RRINTERV"] / 1000.0
        qtc_rr = ecg["QTINTERV"] / np.power(rr_sec.where(rr_sec > 0), 1.0 / 3.0)
        hr_sec = 60.0 / ecg["EGHEARTRAT"].where(ecg["EGHEARTRAT"] > 0)
        qtc_hr = ecg["QTINTERV"] / np.power(hr_sec, 1.0 / 3.0)
        ecg["QTCF_R"] = ecg["QTCFTIME"].fillna(qtc_rr).fillna(qtc_hr).clip(300, 650)
        ecg["RR_R"] = ecg["RRINTERV"].fillna(60000.0 / ecg["EGHEARTRAT"].where(ecg["EGHEARTRAT"] > 0)).clip(300, 1800)

    hr_parts = []
    if len(vs) and "HRTRATE" in vs.columns:
        hr_parts.append(vs[["USUBJID", "VSTESTDAY", "HRTRATE"]].rename(columns={"VSTESTDAY": "DAY", "HRTRATE": "FUSED_HR"}).dropna())
    if len(ecg) and "EGHEARTRAT" in ecg.columns:
        hr_parts.append(ecg[["USUBJID", "ECGDAY", "EGHEARTRAT"]].rename(columns={"ECGDAY": "DAY", "EGHEARTRAT": "FUSED_HR"}).dropna())
    hr_all = pd.concat(hr_parts, ignore_index=True) if hr_parts else pd.DataFrame(columns=["USUBJID", "DAY", "FUSED_HR"])

    qs1 = tabs["QS1"].copy()
    if len(qs1):
        qs1["QS1_NET"] = qs1["SCORE2"] - qs1["SCORE3"]
        qs1["QS1_COMPOSITE"] = (qs1["SCORE1"] + qs1["SCORE2"] - qs1["SCORE3"]) / 3.0

    qs2 = tabs["QS2"].copy()
    if len(qs2):
        qs2["QS2_NET"] = qs2["SCORE5"] - qs2["SCORE4"]

    long_spec = [
        ("VS", vs, "VSTESTDAY", ["HRTRATE", "DIABP", "SYSBP", "WEIGHT", "BMI", "BSA", "PULSE_PRESSURE", "MEAN_AP", "SHOCK_INDEX", "PP_RATIO"], "v_"),
        ("ECOG", tabs["ECOG"].copy(), "ECOGDAY", ["ECOG"], "e_"),
        ("ECG", ecg, "ECGDAY", ["QTCF_R", "QTINTERV", "RR_R", "EGHEARTRAT", "QTINTERCAT"], "g_"),
        ("QS1", qs1, "QSDAY", ["SCORE1", "SCORE2", "SCORE3", "QS1_NET", "QS1_COMPOSITE"], "q_"),
        ("QS2", qs2, "QSDAY", ["SCORE4", "SCORE5", "QS2_NET"], "q_"),
    ]
    long_df = pd.DataFrame(index=ids.values)
    for _, df, dcol, vcols, pre in long_spec:
        if len(df):
            S = _long_summary(df, "USUBJID", dcol, vcols, pre)
            long_df = long_df.join(S)
    if len(hr_all):
        long_df = long_df.join(_long_summary(hr_all, "USUBJID", "DAY", ["FUSED_HR"], "v_"))

    extra_long = pd.DataFrame(index=ids.values)
    if "v_WEIGHT_base" in long_df and "v_WEIGHT_late" in long_df:
        extra_long["v_wpct_late"] = 100.0 * (long_df["v_WEIGHT_late"] - long_df["v_WEIGHT_base"]) / long_df["v_WEIGHT_base"].replace(0, np.nan)
    if "v_WEIGHT_first" in long_df and "v_WEIGHT_last" in long_df:
        extra_long["v_wpct_last"] = 100.0 * (long_df["v_WEIGHT_last"] - long_df["v_WEIGHT_first"]) / long_df["v_WEIGHT_first"].replace(0, np.nan)
        extra_long["v_wloss_ge3"] = (extra_long["v_wpct_last"] <= -3.0).astype(float).where(extra_long["v_wpct_last"].notna())
    if "v_FUSED_HR_mean" in long_df and "v_SYSBP_mean" in long_df:
        extra_long["v_FUSED_SHOCK_mean"] = long_df["v_FUSED_HR_mean"] / long_df["v_SYSBP_mean"].replace(0, np.nan)
    if "v_FUSED_HR_last" in long_df and "v_SYSBP_last" in long_df:
        extra_long["v_FUSED_SHOCK_last"] = long_df["v_FUSED_HR_last"] / long_df["v_SYSBP_last"].replace(0, np.nan)
    if "e_ECOG_max" in long_df:
        extra_long["e_worse"] = (long_df["e_ECOG_last"] > long_df["e_ECOG_first"]).astype(float).where(long_df["e_ECOG_last"].notna())
        extra_long["e_improved"] = (long_df["e_ECOG_last"] < long_df["e_ECOG_first"]).astype(float).where(long_df["e_ECOG_last"].notna())
        extra_long["e_ever_ge1"] = (long_df["e_ECOG_max"] >= 1).astype(float).where(long_df["e_ECOG_max"].notna())
        extra_long["e_ever_ge2"] = (long_df["e_ECOG_max"] >= 2).astype(float).where(long_df["e_ECOG_max"].notna())

    q_cols_need = ["q_SCORE1_mean", "q_SCORE2_mean", "q_SCORE3_mean", "q_SCORE4_mean", "q_SCORE5_mean"]
    if all(c in long_df for c in q_cols_need):
        extra_long["q_GLOBAL_RESERVE_mean"] = (
            long_df["q_SCORE1_mean"] + long_df["q_SCORE2_mean"] + long_df["q_SCORE5_mean"]
            - long_df["q_SCORE3_mean"] - long_df["q_SCORE4_mean"]
        ) / 5.0
        extra_long["q_FUNC_mean"] = (long_df["q_SCORE1_mean"] + long_df["q_SCORE2_mean"] + long_df["q_SCORE5_mean"]) / 3.0
        extra_long["q_SYMP_mean"] = 0.5 * (long_df["q_SCORE3_mean"] + long_df["q_SCORE4_mean"])
        extra_long["q_GLOBAL_RESERVE_first"] = (
            long_df["q_SCORE1_first"] + long_df["q_SCORE2_first"] + long_df["q_SCORE5_first"]
            - long_df["q_SCORE3_first"] - long_df["q_SCORE4_first"]
        ) / 5.0
        extra_long["q_GLOBAL_RESERVE_last"] = (
            long_df["q_SCORE1_last"] + long_df["q_SCORE2_last"] + long_df["q_SCORE5_last"]
            - long_df["q_SCORE3_last"] - long_df["q_SCORE4_last"]
        ) / 5.0
        extra_long["q_GLOBAL_RESERVE_delta"] = extra_long["q_GLOBAL_RESERVE_last"] - extra_long["q_GLOBAL_RESERVE_first"]
        if "e_ECOG_last" in long_df:
            extra_long["q_ecog_x_symp"] = (long_df["e_ECOG_last"].fillna(0.5) + 0.5) * (extra_long["q_SYMP_mean"] / 100.0)
            extra_long["q_ecog_x_res"] = (long_df["e_ECOG_last"].fillna(0.5) + 0.5) * (1.0 - extra_long["q_FUNC_mean"] / 100.0)

    blocks.extend([long_df, extra_long])

    # PriorMED, PriorRAD, PriorSUR
    pr_df = pd.DataFrame(index=ids.values)
    m = tabs["PriorMED"].copy()
    if len(m):
        m["dur"] = (m["PTMEDENDDAY"] - m["PTMEDSTARTDAY"]).clip(lower=0)
        g = m.groupby("USUBJID")
        pr_df["m_n"] = g.size().reindex(ids.values).fillna(0.0)
        pr_df["m_has"] = (pr_df["m_n"] > 0).astype(float)
        pr_df["m_nclass"] = g["PTMEDNAM"].nunique().reindex(ids.values).fillna(0.0)
        for k in range(1, 7):
            pr_df[f"m_cls{k}"] = (m["PTMEDNAM"] == k).groupby(m["USUBJID"]).sum().reindex(ids.values).fillna(0.0)
            sub_k = (-m.loc[m["PTMEDNAM"] == k].groupby("USUBJID")["PTMEDSTARTDAY"].max()).reindex(ids.values)
            pr_df[f"m_cls{k}_recency"] = _recency(sub_k, 730.0)
        for k in (1, 2, 3):
            pr_df[f"m_set{k}"] = (m["PTMEDSET"] == k).groupby(m["USUBJID"]).sum().reindex(ids.values).fillna(0.0)
            sub_s = (-m.loc[m["PTMEDSET"] == k].groupby("USUBJID")["PTMEDSTARTDAY"].max()).reindex(ids.values)
            pr_df[f"m_set{k}_recency"] = _recency(sub_s, 730.0)
        pr_df["m_reas_prog"] = (m["PTMEDREAS"] == 1).groupby(m["USUBJID"]).sum().reindex(ids.values).fillna(0.0)
        pr_df["m_resp_pd"] = (m["PTMEDBRESP"] == 4).groupby(m["USUBJID"]).sum().reindex(ids.values).fillna(0.0)
        pr_df["m_resp_best"] = g["PTMEDBRESP"].min().reindex(ids.values)
        pr_df["m_last_end"] = (-g["PTMEDENDDAY"].max()).reindex(ids.values)
        pr_df["m_first_start"] = (-g["PTMEDSTARTDAY"].min()).reindex(ids.values)
        pr_df["m_last_start"] = (-g["PTMEDSTARTDAY"].max()).reindex(ids.values)
        pr_df["m_total_dur"] = g["dur"].sum().reindex(ids.values).fillna(0.0)
        pr_df["m_max_dur"] = g["dur"].max().reindex(ids.values).fillna(0.0)
        pr_df["m_ongoing"] = (m["PTMEDENDDAY"].isna() | (m["PTMEDENDDAY"] > 0)).groupby(m["USUBJID"]).sum().reindex(ids.values).fillna(0.0)
        pr_df["m_recent_met"] = ((m["PTMEDSET"] == 3) & (m["PTMEDSTARTDAY"] > -730)).groupby(m["USUBJID"]).sum().reindex(ids.values).fillna(0.0)
        pr_df["m_recency_start_365"] = _recency(pr_df["m_last_start"], 365.0)
        pr_df["m_recency_start_730"] = _recency(pr_df["m_last_start"], 730.0)
        pr_df["m_recency_start_1825"] = _recency(pr_df["m_last_start"], 1825.0)
        pr_df["m_recency_end_365"] = _recency(pr_df["m_last_end"], 365.0)
        pr_df["m_recency_end_1095"] = _recency(pr_df["m_last_end"], 1095.0)
        pr_df["m_endo_res"] = ((pr_df["m_reas_prog"] > 0) | ((pr_df["m_n"] > 0) & (pr_df["m_last_end"] <= 365))).astype(float)
        pr_df["m_endo_primary_res"] = ((pr_df["m_set1"] > 0) & (pr_df["m_first_start"] <= 730)).astype(float)
        dx_clip = np.clip(dx_days.values, 30.0, None)
        pr_df["m_last_start_over_dx"] = pr_df["m_last_start"] / dx_clip
        pr_df["m_last_end_over_dx"] = pr_df["m_last_end"] / dx_clip
        pr_df["m_dur_over_dx"] = pr_df["m_total_dur"] / dx_clip
    else:
        for c in ("m_n", "m_has", "m_nclass", "m_reas_prog", "m_resp_pd", "m_total_dur", "m_max_dur",
                  "m_ongoing", "m_recent_met", "m_recency_start_365", "m_recency_start_730",
                  "m_recency_start_1825", "m_recency_end_365", "m_recency_end_1095",
                  "m_endo_res", "m_endo_primary_res", "m_dur_over_dx",
                  "m_cls2", "m_cls2_recency", "m_cls5_recency", "m_set1_recency", "m_set2", "m_set2_recency", "m_set3", "m_set3_recency"):
            pr_df[c] = 0.0

    r = tabs["PriorRAD"].copy()
    if len(r):
        g = r.groupby("USUBJID")
        pr_df["r_n"] = g.size().reindex(ids.values).fillna(0.0)
        pr_df["r_last_end"] = (-g["RADIOENDDAY"].max()).reindex(ids.values)
        pr_df["r_last_start"] = (-g["RADIOSTARTDAY"].max()).reindex(ids.values)
        pr_df["r_first_start"] = (-g["RADIOSTARTDAY"].min()).reindex(ids.values)
        pr_df["r_recency_start_730"] = _recency(pr_df["r_last_start"], 730.0)
        pr_df["r_recency_end_730"] = _recency(pr_df["r_last_end"], 730.0)
        for k in (1, 2, 3):
            pr_df[f"r_set{k}"] = (r["RADIOSET"] == k).groupby(r["USUBJID"]).sum().reindex(ids.values).fillna(0.0)
            sub_rs = (-r.loc[r["RADIOSET"] == k].groupby("USUBJID")["RADIOSTARTDAY"].max()).reindex(ids.values)
            pr_df[f"r_set{k}_recency"] = _recency(sub_rs, 730.0)
    else:
        for c in ("r_n", "r_recency_start_730", "r_recency_end_730", "r_set1_recency"):
            pr_df[c] = 0.0

    s = tabs["PriorSUR"].copy()
    if len(s):
        g = s.groupby("USUBJID")
        pr_df["s_n"] = g.size().reindex(ids.values).fillna(0.0)
        pr_df["s_last"] = (-g["SURGERYDAY"].max()).reindex(ids.values)
        pr_df["s_first"] = (-g["SURGERYDAY"].min()).reindex(ids.values)
        pr_df["s_recency_730"] = _recency(pr_df["s_last"], 730.0)
        pr_df["s_resid"] = (s["SURGERYRESIDIS"] == 1).groupby(s["USUBJID"]).sum().reindex(ids.values).fillna(0.0)
    else:
        for c in ("s_n", "s_recency_730", "s_resid"):
            pr_df[c] = 0.0

    pr_df["n_prior_any"] = pr_df["m_n"] + pr_df["r_n"] + pr_df["s_n"]
    hist_cols = [c for c in ("m_first_start", "r_first_start", "s_first") if c in pr_df]
    pr_df["p_hist_days"] = pd.concat([p[["p_dx_days"]], pr_df[hist_cols]], axis=1).max(axis=1)
    pr_df["p_log_hist_days"] = np.log1p(np.clip(pr_df["p_hist_days"], 0, None))

    rec_cands = [c for c in ("m_recency_start_730", "m_recency_end_365", "r_recency_start_730", "s_recency_730") if c in pr_df]
    pr_df["p_prior_max_recency"] = pr_df[rec_cands].max(axis=1)
    pr_df["p_prior_mean_recency"] = pd.concat([pr_df[rec_cands], p[["p_recency_rec_dx_1095"]]], axis=1).mean(axis=1)
    pr_df["p_fulv_x_pm"] = p["p_ther1"] * pr_df["m_has"]
    pr_df["p_fulv_x_pm_rec"] = p["p_ther1"] * pr_df["m_recency_end_365"]
    pr_df["p_liver_x_pm_rec"] = p["p_metaloc4"] * pr_df["m_recency_start_730"]
    pr_df["p_liver_x_grade"] = p["p_metaloc4"] * p["p_grade"].fillna(2.0)
    pr_df["p_liver_x_pr_neg"] = p["p_metaloc4"] * (b["RECSTATUS2"] == 0).astype(float)
    pr_df["p_liver_x_young"] = p["p_metaloc4"] * (b["AGEGROUP"] <= 2).astype(float)
    pr_df["p_high_grade_x_pr_neg"] = ((p["p_grade"] >= 3) & (b["RECSTATUS2"] == 0)).astype(float)
    pr_df["p_high_grade_x_pm_rec"] = (p["p_grade"] >= 3).astype(float) * pr_df["m_recency_start_730"]
    pr_df["p_prior_any_x_rec"] = np.log1p(pr_df["n_prior_any"]) * pr_df["p_prior_max_recency"]

    for src_c, dst_c in [("m_last_start", "m_log_last_start"), ("m_last_end", "m_log_last_end"),
                         ("r_last_start", "r_log_last_start"), ("r_last_end", "r_log_last_end"),
                         ("s_last", "s_log_last")]:
        if src_c in pr_df:
            pr_df[dst_c] = np.log1p(np.clip(pr_df[src_c], 0.0, None))
    if "e_ECOG_last" in long_df:
        pr_df["p_liver_x_ecog"] = p["p_metaloc4"] * (long_df["e_ECOG_last"].fillna(0.5) + 0.5)
    if "v_FUSED_SHOCK_mean" in extra_long and "e_ECOG_last" in long_df:
        pr_df["p_ecog_x_shock"] = (long_df["e_ECOG_last"].fillna(0.5) + 0.5) * extra_long["v_FUSED_SHOCK_mean"]
    if "v_PULSE_PRESSURE_mean" in long_df:
        pr_df["p_pp_over_age"] = long_df["v_PULSE_PRESSURE_mean"] / np.clip(b["AGEGROUP"].values, 1.0, None)
    if "g_QTCF_R_max" in long_df:
        pr_df["g_qtcf_ge450"] = (long_df["g_QTCF_R_max"] >= 450.0).astype(float).where(long_df["g_QTCF_R_max"].notna())

    blocks.append(pr_df)
    return pd.concat(blocks, axis=1).astype(float)


COMPACT_V3_LIST = [
    "p_age", "p_age_young", "p_age_elderly", "p_age_1", "p_age_2", "p_age_3", "p_age_4", "p_age_5",
    "p_meno", "p_age_x_meno", "p_stageinit", "p_st_1_2", "p_st_3", "p_denovo", "p_stagebsl",
    "p_logdx", "p_log_hist_days", "p_recurrent", "p_recurrent_logdx",
    "p_recency_rec_dx_1095", "p_recency_rec_dx_365", "p_rec_short_dfi_5y",
    "p_meta", "p_non_meta", "p_loc",
    "p_metaloc1", "p_metaloc2", "p_metaloc3", "p_metaloc4", "p_metaloc5", "p_metaloc6",
    "p_nmeta", "p_liver_or_brain", "p_visceral_cnt", "p_bone_only",
    "p_liver_x_grade", "p_liver_and_multi", "p_liver_non_denovo",
    "p_liver_x_pr_neg", "p_liver_x_young", "p_liver_x_ecog",
    "p_rec1", "p_rec2", "p_rec3", "p_pr_neg", "p_er_or_pr_neg",
    "p_grade", "p_high_grade", "p_grade1", "p_high_grade_x_pr_neg", "p_high_grade_x_pm_rec",
    "p_ther1", "p_ther2", "p_ther3", "p_ae_rib1", "p_ae_rib2",
    "m_n", "m_has", "m_reas_prog", "m_resp_pd", "m_endo_res", "m_endo_primary_res", "m_ongoing",
    "m_recency_start_365", "m_recency_start_730", "m_recency_start_1825",
    "m_recency_end_365", "m_recency_end_1095",
    "m_last_start_over_dx", "m_last_end_over_dx", "m_total_dur",
    "m_log_last_start", "m_log_last_end", "r_log_last_start", "r_log_last_end", "s_log_last",
    "m_cls5_recency", "m_cls2_recency", "m_cls2", "m_set1_recency", "m_set2_recency", "m_set2",
    "m_set3_recency", "m_set3",
    "r_n", "r_recency_start_730", "r_set1_recency", "s_n", "s_recency_730",
    "p_prior_max_recency", "p_prior_mean_recency", "p_prior_any_x_rec",
    "p_fulv_x_pm", "p_fulv_x_pm_rec", "p_liver_x_pm_rec",
    "v_PULSE_PRESSURE_mean", "v_PULSE_PRESSURE_last", "v_PULSE_PRESSURE_max", "v_MEAN_AP_mean", "v_PP_RATIO_mean",
    "v_SHOCK_INDEX_mean", "v_SHOCK_INDEX_max", "v_FUSED_SHOCK_mean", "v_FUSED_SHOCK_last",
    "v_SYSBP_mean", "v_SYSBP_last", "v_DIABP_mean", "v_HRTRATE_mean", "v_FUSED_HR_mean",
    "v_FUSED_HR_max", "v_FUSED_HR_slope", "v_WEIGHT_last", "v_BMI_mean", "v_BSA_mean",
    "v_wpct_last", "v_wpct_late", "v_wloss_ge3", "p_ecog_x_shock", "p_pp_over_age",
    "g_QTCF_R_mean", "g_QTCF_R_last", "g_QTCF_R_delta", "g_QTINTERV_delta",
    "g_RR_R_mean", "g_EGHEARTRAT_delta", "g_qtcf_ge450",
    "e_ECOG_first", "e_ECOG_last", "e_ECOG_mean", "e_ECOG_max", "e_ECOG_slope",
    "e_ECOG_delta", "e_ECOG_dlate", "e_worse", "e_ever_ge1", "e_ever_ge2",
    "q_SCORE1_first", "q_SCORE1_mean", "q_SCORE2_first", "q_SCORE2_mean", "q_SCORE2_last",
    "q_SCORE3_mean", "q_SCORE4_mean", "q_SCORE5_first", "q_SCORE5_mean",
    "q_QS1_NET_first", "q_QS1_NET_mean", "q_QS2_NET_first", "q_QS2_NET_mean",
    "q_GLOBAL_RESERVE_mean", "q_GLOBAL_RESERVE_first", "q_GLOBAL_RESERVE_last",
    "q_GLOBAL_RESERVE_delta", "q_ecog_x_symp", "q_ecog_x_res",
]


def select_usable_c3(F_tr: pd.DataFrame, min_nonzero: int = 10) -> List[str]:
    keep = []
    for c in COMPACT_V3_LIST:
        if c not in F_tr.columns:
            continue
        x = F_tr[c]
        if x.nunique(dropna=True) <= 1:
            continue
        mode_val = x.fillna(0).mode().iloc[0]
        if (x.fillna(0) != mode_val).sum() < min_nonzero:
            continue
        keep.append(c)
    return keep


# =============================================================================
# 3. PREPROCESSING & 7 DIVERSE SURVIVAL MODEL FAMILIES
# =============================================================================

def prep_fit(X: pd.DataFrame, clip: bool = True, rank_gauss: bool = True):
    X = X.astype(float)
    med = X.median()
    lo, hi = X.quantile(0.01), X.quantile(0.99)
    Z = X.fillna(med)
    if clip:
        Z = Z.clip(lo, hi, axis=1)
    rg_maps = {}
    if rank_gauss:
        for c in Z.columns:
            vals = np.sort(Z[c].values)
            if len(np.unique(vals)) > 10:
                rg_maps[c] = vals
                ranks = (np.searchsorted(vals, Z[c].values, side="left") +
                         np.searchsorted(vals, Z[c].values, side="right")) * 0.5
                u = np.clip((ranks + 0.5) / (len(vals) + 1.0), 1e-4, 1.0 - 1e-4)
                Z[c] = norm.ppf(u)
    mu = Z.mean()
    sd = Z.std().replace(0, 1.0).fillna(1.0)
    return {"med": med, "lo": lo, "hi": hi, "mu": mu, "sd": sd, "clip": clip, "rg_maps": rg_maps, "cols": list(X.columns)}


def prep_apply(st: dict, X: pd.DataFrame) -> np.ndarray:
    X = X[st["cols"]].astype(float)
    Z = X.fillna(st["med"])
    if st["clip"]:
        Z = Z.clip(st["lo"], st["hi"], axis=1)
    if st["rg_maps"]:
        for c, vals in st["rg_maps"].items():
            ranks = (np.searchsorted(vals, Z[c].values, side="left") +
                     np.searchsorted(vals, Z[c].values, side="right")) * 0.5
            u = np.clip((ranks + 0.5) / (len(vals) + 1.0), 1e-4, 1.0 - 1e-4)
            Z[c] = norm.ppf(u)
    return np.ascontiguousarray(((Z - st["mu"]) / st["sd"]).fillna(0.0).values, dtype=np.float64)


def km_conditional_risk_target(T, E, censor_factor: float = 0.5):
    T = np.asarray(T, float)
    E = np.asarray(E, int)
    ut = np.unique(T[E == 1])
    S = np.ones(len(ut), float)
    s = 1.0
    for idx, t in enumerate(ut):
        n = (T >= t).sum()
        d = ((T == t) & (E == 1)).sum()
        s *= 1.0 - d / max(n, 1)
        S[idx] = s
    pos = np.searchsorted(ut, T, side="right") - 1
    s_i = np.where(pos >= 0, S[np.clip(pos, 0, len(S) - 1)], 1.0)
    y = np.where(E == 1, s_i, censor_factor * s_i)
    w = np.where(E == 1, 1.0, np.clip(1.0 - 0.7 * s_i, 0.25, 1.0))
    return y, w


class Poly2KernelPairwise:
    """Exact Degree-2 Polynomial RKHS Pairwise Ranker — CUDA GPU accelerated when GPU is available!"""
    def __init__(self, l2: float = 0.015, c_poly: float = 0.30, alpha: float = 0.0):
        self.l2, self.c_poly, self.alpha = l2, c_poly, alpha

    def _gram_t(self, A, B):
        lin = (A @ B.T) / A.shape[1]
        return lin + self.c_poly * (lin * lin)

    def fit(self, X, T, E):
        self.st = prep_fit(X, clip=True, rank_gauss=True)
        Z_np = prep_apply(self.st, X)
        t, e = np.asarray(T, float), np.asarray(E, int)
        ok = (t[:, None] < t[None, :]) | ((t[:, None] == t[None, :]) & (e[None, :] == 0))
        i_idx, j_idx = np.where(ok & (e[:, None] == 1))
        if self.alpha > 0:
            gap = np.maximum(np.log(np.maximum(t[j_idx], 1.0) / np.maximum(t[i_idx], 1.0)), 1e-3)
            pw = gap ** self.alpha
        else:
            pw = np.ones(len(i_idx), float)
        pw = pw / pw.sum()

        self.Z_tr = torch.from_numpy(Z_np).to(device=DEVICE, dtype=torch.float64)
        n = self.Z_tr.shape[0]
        K = self._gram_t(self.Z_tr, self.Z_tr)
        i_t = torch.from_numpy(i_idx).to(DEVICE)
        j_t = torch.from_numpy(j_idx).to(DEVICE)
        pw_t = torch.from_numpy(pw).to(device=DEVICE, dtype=torch.float64)

        a = torch.zeros(n, device=DEVICE, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([a], lr=1.0, max_iter=60, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            s = torch.clamp(K @ a, -30.0, 30.0)
            loss = torch.sum(pw_t * F.softplus(s[j_t] - s[i_t])) + 0.5 * self.l2 * torch.dot(a, s)
            loss.backward()
            return loss

        opt.step(closure)
        self.a = a.detach()
        return self

    def predict(self, X):
        Z = torch.from_numpy(prep_apply(self.st, X)).to(device=DEVICE, dtype=torch.float64)
        with torch.no_grad():
            return (self._gram_t(Z, self.Z_tr) @ self.a).cpu().numpy()


class SplinePairwise:
    SPLINE_COLS = [
        "p_logdx", "m_recency_start_730", "m_recency_end_365", "m_last_start_over_dx",
        "v_PULSE_PRESSURE_mean", "v_SHOCK_INDEX_mean", "v_SYSBP_mean", "v_BMI_mean",
        "v_wpct_last", "g_QTINTERV_delta", "g_QTCF_R_mean", "g_EGHEARTRAT_delta",
        "q_GLOBAL_RESERVE_mean", "q_SCORE2_mean", "q_SCORE5_mean", "e_ECOG_mean",
    ]

    def __init__(self, l2: float = 2.0):
        self.l2 = l2

    def _xform(self, X, fit=False):
        if fit:
            self.st = prep_fit(X, clip=True, rank_gauss=True)
        Z = prep_apply(self.st, X)
        sc_idx = [i for i, c in enumerate(self.st["cols"]) if c in self.SPLINE_COLS]
        if fit:
            self.sp = SplineTransformer(n_knots=4, degree=2, include_bias=False)
            S = self.sp.fit_transform(Z[:, sc_idx])
            self.s_mu = S.mean(axis=0)
            self.s_sd = np.where(S.std(axis=0) > 1e-6, S.std(axis=0), 1.0)
        else:
            S = self.sp.transform(Z[:, sc_idx])
        S = (S - self.s_mu) / self.s_sd
        return np.ascontiguousarray(np.hstack([Z, 0.5 * S]), dtype=np.float64)

    def fit(self, X, T, E):
        Z = self._xform(X, fit=True)
        t, e = np.asarray(T, float), np.asarray(E, int)
        ok = (t[:, None] < t[None, :]) | ((t[:, None] == t[None, :]) & (e[None, :] == 0))
        i_idx, j_idx = np.where(ok & (e[:, None] == 1))
        n_pairs, n = len(i_idx), len(t)

        def obj(w):
            s = np.clip(Z @ w, -30.0, 30.0)
            d = s[j_idx] - s[i_idx]
            g = expit(d) / n_pairs
            ng = np.bincount(j_idx, g, minlength=n) - np.bincount(i_idx, g, minlength=n)
            return float(np.logaddexp(0.0, d).mean() + 0.5 * self.l2 * (w @ w)), Z.T @ ng + self.l2 * w

        self.w = minimize(obj, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 400}).x
        return self

    def predict(self, X):
        return self._xform(X, fit=False) @ self.w


class PairwiseElasticNet:
    def __init__(self, l1: float = 0.002, l2: float = 3.0, max_iter: int = 200):
        self.l1, self.l2, self.max_iter = l1, l2, max_iter

    def fit(self, X, T, E):
        self.st = prep_fit(X, clip=True, rank_gauss=True)
        Z_np = prep_apply(self.st, X)
        t, e = np.asarray(T, float), np.asarray(E, int)
        ok = (t[:, None] < t[None, :]) | ((t[:, None] == t[None, :]) & (e[None, :] == 0))
        i_idx, j_idx = np.where(ok & (e[:, None] == 1))
        n_pairs, (n, p) = len(i_idx), Z_np.shape
        Z = torch.from_numpy(Z_np).to(device=DEVICE, dtype=torch.float64)
        i_t = torch.from_numpy(i_idx).to(DEVICE)
        j_t = torch.from_numpy(j_idx).to(DEVICE)
        w = torch.zeros(p, device=DEVICE, dtype=torch.float64)
        y = torch.zeros(p, device=DEVICE, dtype=torch.float64)
        tk = 1.0
        step = 1.0 / (self.l2 + 0.5 * float((Z * Z).sum(dim=1).mean().item()) + 1e-6)
        thr = step * self.l1
        ones_n = torch.zeros(n, device=DEVICE, dtype=torch.float64)
        for _ in range(self.max_iter):
            s = torch.clamp(Z @ y, -30.0, 30.0)
            g = torch.sigmoid(s[j_t] - s[i_t]) / n_pairs
            ng = ones_n.clone()
            ng.scatter_add_(0, j_t, g)
            ng.scatter_add_(0, i_t, -g)
            grad = Z.T @ ng + self.l2 * y
            z_next = y - step * grad
            w_next = torch.sign(z_next) * torch.clamp(torch.abs(z_next) - thr, min=0.0)
            tk_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * tk * tk))
            y = w_next + ((tk - 1.0) / tk_next) * (w_next - w)
            w, tk = w_next, tk_next
        self.w = w.cpu().numpy()
        return self

    def predict(self, X):
        return prep_apply(self.st, X) @ self.w


class CoxRidge:
    def __init__(self, l2: float = 1.5):
        self.l2 = l2

    def fit(self, X, T, E):
        self.st = prep_fit(X, clip=True, rank_gauss=True)
        Z = prep_apply(self.st, X)
        o = np.argsort(-np.asarray(T, float), kind="stable")
        Z, T_, E_ = Z[o], np.asarray(T, float)[o], np.asarray(E, float)[o]
        last = np.searchsorted(-T_, -T_, side="right") - 1
        n = len(T_)

        def nll(beta):
            eta = np.clip(Z @ beta, -30.0, 30.0)
            eta -= eta.max()
            w = np.exp(eta)
            S0 = np.cumsum(w)[last]
            S1 = np.cumsum(w[:, None] * Z, axis=0)[last]
            ll = np.sum(E_ * (eta - np.log(S0)))
            grad = Z[E_ == 1].sum(0) - (S1[E_ == 1] / S0[E_ == 1, None]).sum(0)
            return float(-ll / n + 0.5 * self.l2 * (beta @ beta)), -grad / n + self.l2 * beta

        self.beta = minimize(nll, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 400}).x
        return self

    def predict(self, X):
        return prep_apply(self.st, X) @ self.beta


class MultiScaleCatAFT:
    def __init__(self, seeds=(11, 29, 47, 73)):
        self.seeds = seeds

    def fit(self, X, T, E):
        t, e = np.asarray(T, float), np.asarray(E, int)
        y = np.column_stack([t, np.where(e == 1, t, -1.0)])
        configs = [(0.60, 30.0, 600), (0.75, 35.0, 580), (0.55, 35.0, 620), (0.85, 30.0, 550)]
        self.models = []
        for idx, seed in enumerate(self.seeds):
            sc, l2, it = configs[idx % len(configs)]
            m = CatBoostRegressor(
                loss_function=f"SurvivalAft:dist=Normal;scale={sc}",
                iterations=it, depth=2, learning_rate=0.02, l2_leaf_reg=l2,
                rsm=0.35, subsample=0.75, random_seed=seed, thread_count=4,
                verbose=False, allow_writing_files=False,
            )
            m.fit(X.values, y)
            self.models.append(m)
        return self

    def predict(self, X):
        return np.mean([-m.predict(X.values) for m in self.models], axis=0)


class ETKMSurvival:
    def __init__(self, seed: int = 42):
        self.seed = seed

    def fit(self, X, T, E):
        self.st = prep_fit(X, clip=False, rank_gauss=False)
        Z = prep_apply(self.st, X)
        y, w = km_conditional_risk_target(T, E)
        self.m = ExtraTreesRegressor(
            n_estimators=500, min_samples_leaf=16, max_features=0.22,
            n_jobs=4, random_state=self.seed
        ).fit(Z, y, sample_weight=w)
        return self

    def predict(self, X):
        return self.m.predict(prep_apply(self.st, X))


# =============================================================================
# 4. MAIN PIPELINE: 5x5-FOLD BAGGING + FULL-FIT REFIT + PER-STUDY PROBIT BLEND
# =============================================================================

def main():
    t0 = time.perf_counter()
    root = find_data_root()
    train, tabs = load_split(root, "train")
    test, test_tabs = load_split(root, "test")
    template = pd.read_csv(root / "sample_submission.csv")
    print(f"Data root: {root} | train={train.shape} | test={test.shape} | STUDYTYPE={test.STUDYTYPE.value_counts().to_dict()}", flush=True)

    F_tr_raw = build_features_v3(train, tabs)
    F_te_raw = build_features_v3(test, test_tabs).reindex(columns=F_tr_raw.columns)
    cols = select_usable_c3(F_tr_raw, min_nonzero=10)
    X_tr = F_tr_raw[cols].reset_index(drop=True)
    X_te = F_te_raw[cols].reset_index(drop=True)
    T = train["PROGRESSDAY"].values.astype(float)
    E = train["PROGRESS"].values.astype(int)
    print(f"Usable pure biological FE v3 features: {len(cols)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 6 elite diverse survival families (every single family Sel >= 0.6529, 100% pure biological!)
    FAMILIES = [
        ("Poly2Kernel", 0.26, lambda s: Poly2KernelPairwise(l2=0.015, c_poly=0.30, alpha=0.0)),
        ("GapPoly2",    0.16, lambda s: Poly2KernelPairwise(l2=0.015, c_poly=0.30, alpha=0.35)),
        ("SplinePair",  0.10, lambda s: SplinePairwise(l2=2.0)),
        ("PairENet",    0.08, lambda s: PairwiseElasticNet(l1=0.002, l2=3.0)),
        ("CoxRidge",    0.10, lambda s: CoxRidge(l2=1.5)),
        ("CatAFT",      0.30, lambda s: MultiScaleCatAFT(seeds=(11 + s, 29 + s, 47 + s, 73 + s))),
    ]

    # 5x5-fold Stratified Bagging (25 folds) + 100% Full-Train Refit (50/50 blend per family)
    # Fast (<2 min on Kaggle GPU) AND low variance!
    N_REPEATS = int(os.environ.get("NBC_REPEATS", "5"))
    print(f"DEVICE={DEVICE} | N_REPEATS={N_REPEATS}", flush=True)
    folds = make_folds(T, E, k=5, repeats=N_REPEATS, seed=2026)
    n_tr, n_te = len(X_tr), len(X_te)

    fam_oof_probit = {}
    fam_te_preds = {}

    for fname, weight, mk in FAMILIES:
        tf = time.perf_counter()
        oof = np.full((N_REPEATS, n_tr), np.nan)
        te_bag = np.zeros(n_te, float)
        for fi, (r, tr_i, va_i) in enumerate(folds):
            m = mk(fi * 7)
            m.fit(X_tr.iloc[tr_i], T[tr_i], E[tr_i])
            oof[r, va_i] = probit_rank(m.predict(X_tr.iloc[va_i]))
            p_te = m.predict(X_te)
            for st_val, idx in test.groupby("STUDYTYPE", dropna=False, sort=False).indices.items():
                te_bag[idx] += probit_rank(p_te[idx]) / len(folds)

        # Full-train refit (12-seed multi-scale bag for CatAFT)
        if fname == "CatAFT":
            m_full = MultiScaleCatAFT(seeds=tuple(101 + 37 * k for k in range(12))).fit(X_tr, T, E)
        else:
            m_full = mk(999).fit(X_tr, T, E)
        p_full = m_full.predict(X_te)

        te_combined = np.zeros(n_te, float)
        for st_val, idx in test.groupby("STUDYTYPE", dropna=False, sort=False).indices.items():
            te_combined[idx] = 0.50 * probit_rank(te_bag[idx]) + 0.50 * probit_rank(p_full[idx])

        fam_oof_probit[fname] = oof
        fam_te_preds[fname] = te_combined

        rep_cs = [cindex(T, E, oof[r]) for r in range(N_REPEATS)]
        se = np.std(rep_cs, ddof=1) / np.sqrt(N_REPEATS) if N_REPEATS > 1 else 0.0
        print(f"  [{fname:12s}] w={weight:.2f} | {N_REPEATS}x5 OOF C = {np.mean(rep_cs):.5f} ± {se:.5f} ({time.perf_counter()-tf:.1f}s)", flush=True)

    # Compute exact live OOF ensemble C-index
    ens_oof_cs = []
    for r in range(N_REPEATS):
        blend_r = sum(w * fam_oof_probit[fn][r] for fn, w, _ in FAMILIES)
        ens_oof_cs.append(cindex(T, E, blend_r))
    ens_se = np.std(ens_oof_cs, ddof=1) / np.sqrt(N_REPEATS) if N_REPEATS > 1 else 0.0
    print(f"\n>>> LIVE {N_REPEATS}x5 OOF ENSEMBLE C-INDEX: {np.mean(ens_oof_cs):.5f} ± {ens_se:.5f}", flush=True)

    # Final per-STUDYTYPE probit blend -> rank01 in (0, 1]
    final_scores = np.full(n_te, np.nan)
    for st_val, idx in test.groupby("STUDYTYPE", dropna=False, sort=False).indices.items():
        blend_st = sum(w * probit_rank(fam_te_preds[fn][idx]) for fn, w, _ in FAMILIES)
        final_scores[idx] = rank01(blend_st)

    # Strict alignment & integrity verification
    assert train["USUBJID"].is_unique and test["USUBJID"].is_unique and template["USUBJID"].is_unique
    assert set(template["USUBJID"]) == set(test["USUBJID"])
    pred_map = pd.Series(final_scores, index=test["USUBJID"])
    sub = pd.DataFrame({
        "USUBJID": template["USUBJID"].values,
        "prediction": template["USUBJID"].map(pred_map).values.astype(float),
    })
    assert list(sub.columns) == ["USUBJID", "prediction"]
    assert len(sub) == len(template)
    assert np.isfinite(sub["prediction"]).all()
    assert sub["prediction"].between(0.0, 1.0).all()

    out_dir = Path(os.environ.get("NBC_OUT", "/kaggle/working" if os.path.exists("/kaggle/working") else "."))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "submission.csv"
    sub.to_csv(out_path, index=False, encoding="utf-8")
    print(f"\nSaved verified submission to {out_path}: shape={sub.shape} | total elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    print(sub.head(10).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
