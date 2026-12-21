"""Three-repeat confirmation CV for the shortlisted models."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("NBC_DATA", str(ROOT / "data" / "raw"))
sys.path.insert(0, str(ROOT / "src"))

from cao_probit_v1 import CoxRidge, MultiScaleCatAFT  # noqa: E402
from evaluate import evaluate_cached  # noqa: E402
from horizon_models import MultiHorizonRisk  # noqa: E402
from pjw_k1 import K2, MEAS  # noqa: E402
from model_zoo import (CatBoostAFT, PairwiseKernel, PairwiseSquaredLinear)  # noqa: E402
from validation import load_split, make_folds  # noqa: E402


def main():
    group = sys.argv[1] if len(sys.argv) > 1 else "all"
    root = ROOT / "artifacts"
    tr, _ = load_split()
    te, _ = load_split(split="test")
    T, E = tr.PROGRESSDAY.to_numpy(float), tr.PROGRESS.to_numpy(int)
    folds = make_folds(T, E, k=5, repeats=3, seed=2026)
    study = te.STUDYTYPE.to_numpy()
    cao = pd.read_parquet(root / "features_cao_train.parquet")
    cao_t = pd.read_parquet(root / "features_cao_test.parquet")
    pjw = pd.read_parquet(root / "features_pjw_train.parquet")
    pjw_t = pd.read_parquet(root / "features_pjw_test.parquet")
    clin = [c for c in K2 if c != "p_stageinit_na" and c in pjw.columns]
    clin_meas = [c for c in clin + MEAS if c in pjw.columns]
    Xp, Xpt = pjw[clin].reset_index(drop=True), pjw_t[clin].reset_index(drop=True)
    Xm, Xmt = pjw[clin_meas].reset_index(drop=True), pjw_t[clin_meas].reset_index(drop=True)

    specs = {
        "kernels": [
            ("cv3_cao_kernel_poly", cao, cao_t, lambda k: PairwiseKernel(kernel="poly2", l2=0.02, c_poly=0.12, alpha=0.0, maxiter=100)),
            ("cv3_cao_kernel_gap", cao, cao_t, lambda k: PairwiseKernel(kernel="poly2", l2=0.015, c_poly=0.30, alpha=0.35, maxiter=100)),
        ],
        "trees": [
            ("cv3_cao_cataft_ms", cao, cao_t, lambda k: MultiScaleCatAFT(seeds=(11 + k, 29 + k, 47 + k, 73 + k))),
            ("cv3_cao_cataft", cao, cao_t, lambda k: CatBoostAFT(iterations=600, depth=2, seed=400 + k, scale=0.6)),
            ("cv3_cao_coxridge", cao, cao_t, lambda k: CoxRidge(l2=1.5)),
            ("cv3_cao_sq", cao, cao_t, lambda k: PairwiseSquaredLinear(l2=20.0)),
            ("cv3_pjw_sq", Xp, Xpt, lambda k: PairwiseSquaredLinear(l2=4.0)),
            ("cv3_pjw_coxridge", Xp, Xpt, lambda k: CoxRidge(l2=0.5)),
            ("cv3_pjw_cataft", Xp, Xpt, lambda k: CatBoostAFT(iterations=600, depth=2, seed=400 + k, scale=0.6)),
        ],
        "pjw_hz_clin": [
            ("cv3_pjw_hz_clin", Xp, Xpt, lambda k: MultiHorizonRisk(kind="cat", seeds=(0, 1, 2))),
        ],
        "pjw_hz_meas": [
            ("cv3_pjw_hz_meas", Xm, Xmt, lambda k: MultiHorizonRisk(kind="cat", seeds=(0, 1, 2))),
        ],
    }
    groups = list(specs.values()) if group == "all" else [specs.get(group, [])]
    for jobs in groups:
        for name, X, XT, factory in jobs:
            try:
                evaluate_cached(name, factory, X, T, E, folds, XT, study)
            except Exception as exc:
                print(f"[FAILED] {name}: {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    main()
