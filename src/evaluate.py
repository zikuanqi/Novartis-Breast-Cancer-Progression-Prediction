"""Repeated-CV evaluation and cached out-of-fold predictions."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from cao_probit_v1 import probit_rank
from metrics import harrell_c_index

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
OOF_DIR = ARTIFACTS / "oof"
RESULTS_PATH = ARTIFACTS / "experiment_results.json"


def _load_results() -> dict:
    if RESULTS_PATH.exists():
        return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    return {}


def save_result(name: str, payload: dict) -> None:
    # Multiple worker processes may finish at once; Use a tiny portable lock so
    # their read-modify-write updates never drop an earlier result.
    lock = RESULTS_PATH.with_suffix(".lock")
    start = time.time()
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            break
        except FileExistsError:
            if time.time() - start > 30:
                try:
                    lock.unlink()
                except OSError:
                    pass
                start = time.time()
            time.sleep(0.02)
    try:
        results = _load_results()
        results[name] = payload
        tmp = RESULTS_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, RESULTS_PATH)
    finally:
        try:
            lock.unlink()
        except OSError:
            pass


def evaluate_cached(
    name: str,
    factory: Callable[[int], object],
    X: pd.DataFrame,
    T: np.ndarray,
    E: np.ndarray,
    folds: list[tuple[int, np.ndarray, np.ndarray]],
    test_X: pd.DataFrame | None = None,
    test_study: np.ndarray | None = None,
    force: bool = False,
    verbose: bool = True,
) -> dict:
    """Fit one model per supplied fold, cache OOF probit ranks and test scores.

    For a repeat r, oof[r, i] is the probit-normal rank of patient i's raw
    risk among validation patients in its fold.  This turns scores from
    differently scaled fold models into a comparable OOF score matrix.
    """
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    path = OOF_DIR / f"{name}.npz"
    if path.exists() and not force:
        z = np.load(path)
        payload = _load_results().get(name, {})
        if verbose:
            print(f"[cache] {name}: {payload.get('summary', '')}")
        return payload

    R = max(r for r, _, _ in folds) + 1
    n = len(X)
    oof = np.full((R, n), np.nan, dtype=np.float64)
    fold_scores: list[float] = []
    fold_times: list[float] = []
    test_scores = np.zeros(len(test_X), dtype=np.float64) if test_X is not None else None
    t_start = time.perf_counter()

    for k, (r, tr, va) in enumerate(folds):
        tik = time.perf_counter()
        model = factory(k)
        model.fit(X.iloc[tr], np.asarray(T)[tr], np.asarray(E)[tr])
        pv = np.asarray(model.predict(X.iloc[va]), dtype=float)
        if not np.isfinite(pv).all():
            raise ValueError(f"{name}: non-finite validation prediction at fold {k}")
        oof[r, va] = probit_rank(pv)
        fold_scores.append(harrell_c_index(T[va], E[va], pv))
        fold_times.append(time.perf_counter() - tik)
        if test_X is not None:
            pt = np.asarray(model.predict(test_X), dtype=float)
            if not np.isfinite(pt).all():
                raise ValueError(f"{name}: non-finite test prediction at fold {k}")
            if test_study is None:
                test_scores += probit_rank(pt) / len(folds)
            else:
                for st in np.unique(test_study):
                    mask = test_study == st
                    test_scores[mask] += probit_rank(pt[mask]) / len(folds)

    if np.isnan(oof).any():
        raise ValueError(f"{name}: missing OOF entries")
    repeat_scores = [harrell_c_index(T, E, oof[r]) for r in range(R)]
    pooled = np.mean(oof, axis=0)
    payload = {
        "name": name,
        "n_folds": len(folds),
        "repeats": R,
        "fold_scores": [float(x) for x in fold_scores],
        "fold_mean": float(np.mean(fold_scores)),
        "fold_sd": float(np.std(fold_scores, ddof=1)) if len(fold_scores) > 1 else 0.0,
        "repeat_scores": [float(x) for x in repeat_scores],
        "repeat_mean": float(np.mean(repeat_scores)),
        "repeat_sd": float(np.std(repeat_scores, ddof=1)) if len(repeat_scores) > 1 else 0.0,
        "user_oof_mean": float(harrell_c_index(T, E, pooled)),
        "mean_fit_seconds": float(np.mean(fold_times)),
        "total_seconds": float(time.perf_counter() - t_start),
        "summary": f"repeat C={np.mean(repeat_scores):.5f} fold C={np.mean(fold_scores):.5f} "
                   f"fit={np.mean(fold_times):.1f}s",
    }
    save_result(name, payload)
    np.savez_compressed(path, oof=oof.astype(np.float32), fold_scores=np.asarray(fold_scores),
                        test_scores=test_scores if test_scores is not None else np.array([]))
    if verbose:
        print(f"[done] {name}: {payload['summary']} total={payload['total_seconds']:.1f}s", flush=True)
    return payload


def load_oof(name: str):
    z = np.load(OOF_DIR / f"{name}.npz")
    return z["oof"], z["fold_scores"], z["test_scores"]


def combine_oof(names: list[str], weights: list[float] | None = None) -> np.ndarray:
    weights = weights or [1.0] * len(names)
    arrs = [load_oof(n)[0].astype(np.float64) for n in names]
    if weights is None:
        weights = [1.0] * len(arrs)
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    return sum(wi * ai for wi, ai in zip(w, arrs))


def score_oof(oof: np.ndarray, T: np.ndarray, E: np.ndarray) -> dict:
    repeat_scores = [harrell_c_index(T, E, oof[r]) for r in range(len(oof))]
    return {"mean": float(np.mean(repeat_scores)), "sd": float(np.std(repeat_scores, ddof=1)) if len(repeat_scores) > 1 else 0.0,
            "scores": [float(x) for x in repeat_scores],
            "user_oof_mean": float(harrell_c_index(T, E, oof.mean(0)))}
