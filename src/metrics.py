"""Metric utilities for the Novartis breast-cancer progression competition.

The leaderboard averages Harrell's C-index separately inside the two STUDYTPYE
strata.  This module implements the pair definition from the official
Evaluation page directly and is intentionally independent of third-party
survival libraries.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


def harrell_c_index(time: Iterable[float], event: Iterable[int], risk: Iterable[float]) -> float:
    """Return Harrell's C-index (higher risk = shorter survival).

    A pair (i, j) is permissible when T_i < T_j and E_i = 1, or when
    T_i == T_j, E_i = 1 and E_j = 0.  The result is the fraction of permissible
    pairs for which the earlier-progressing subject receives the larger risk,
    with 0.5 credit for tied predictions.
    """
    t = np.asarray(time, dtype=np.float64)
    e = np.asarray(event, dtype=np.int64).astype(bool)
    r = np.asarray(risk, dtype=np.float64)
    if t.ndim != 1 or e.ndim != 1 or r.ndim != 1 or not (len(t) == len(e) == len(r)):
        raise ValueError("time, event and risk must be one-dimensional arrays of equal length")
    if not np.isfinite(t).all() or not np.isfinite(r).all():
        raise ValueError("time and risk must be finite")
    if len(t) == 0:
        return 0.5

    pure = np.isfinite(r)
    if not pure.all():
        raise ValueError("risk contains non-finite values")
    # Block through event rows to avoid allocating unnecessary large arrays.
    event_rows = np.flatnonzero(e)
    numerator = 0.0
    denominator = 0.0
    for offset in range(0, len(event_rows), 512):
        rows = event_rows[offset : offset + 512]
        ti = t[rows, None]
        ri = r[rows, None]
        perm = (ti < t[None, :]) | ((ti == t[None, :]) & (~e[None, :]))
        denominator += float(perm.sum())
        numerator += float(((ri > r[None, :]) & perm).sum())
        numerator += 0.5 * float(((ri == r[None, :]) & perm).sum())
    return numerator / denominator if denominator > 0 else 0.5


def brute_force_c_index(time, event, risk) -> float:
    """Slow reference implementation used by unit tests only."""
    t = np.asarray(time, float)
    e = np.asarray(event, bool)
    r = np.asarray(risk, float)
    num = den = 0.0
    for i in range(len(t)):
        if not e[i]:
            continue
        for j in range(len(t)):
            if t[i] < t[j] or (t[i] == t[j] and not e[j]):
                den += 1.0
                num += 1.0 if r[i] > r[j] else (0.5 if r[i] == r[j] else 0.0)
    return num / den if den else 0.5


def stratified_c_index(study: Iterable[int] | np.ndarray, time, event, risk) -> float:
    """Average C-index over study strata (the competition's domain-stratified C)."""
    s = np.asarray(study)
    t = np.asarray(time, float)
    e = np.asarray(event, bool)
    r = np.asarray(risk, float)
    scores = []
    for g in np.unique(s):
        mask = s == g
        if e[mask].sum() == 0:
            continue
        scores.append(harrell_c_index(t[mask], e[mask], r[mask]))
    return float(np.mean(scores)) if scores else 0.5


def rank01(x: Iterable[float]) -> np.ndarray:
    """Average ranks mapped to (0, 1]; invariant to any strictly monotone transform."""
    a = np.asarray(x, dtype=float)
    return pd.Series(a).rank(method="average").to_numpy(dtype=float) / max(len(a), 1)
