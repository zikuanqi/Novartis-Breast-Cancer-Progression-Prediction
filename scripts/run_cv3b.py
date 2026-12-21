"""Fresh split-seed confirmation (seeds 2029–2031) of the selected registry blend."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("NBC_DATA", str(ROOT / "data" / "raw"))
sys.path.insert(0, str(ROOT / "src"))

from cao_probit_v1 import MultiScaleCatAFT  # noqa: E402
from evaluate import evaluate_cached  # noqa: E402
from horizon_models import MultiHorizonRisk  # noqa: E402
from model_zoo import PairwiseKernel  # noqa: E402
from pjw_k1 import K2, MEAS  # noqa: E402
from validation import load_split, make_folds  # noqa: E402


def main():
    group = sys.argv[1] if len(sys.argv) > 1 else "all"
    root = ROOT / "artifacts"
    tr, _ = load_split()
    te, _ = load_split(split="test")
    T, E = tr.PROGRESSDAY.to_numpy(float), tr.PROGRESS.to_numpy(int)
    folds = make_folds(T, E, k=5, repeats=3, seed=2029)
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
        "kernel": [
            ("cv3b_cao_kernel_gap", cao, cao_t,
             lambda k: PairwiseKernel(kernel="poly2", l2=0.015, c_poly=0.30, alpha=0.35, maxiter=100)),
            ("cv3b_cao_cataft_ms", cao, cao_t,
             lambda k: MultiScaleCatAFT(seeds=(11 + k, 29 + k, 47 + k, 73 + k))),
        ],
        "hz_clin": [
            ("cv3b_pjw_hz_clin", Xp, Xpt, lambda k: MultiHorizonRisk(kind="cat", seeds=(0, 1, 2))),
        ],
        "hz_meas": [
            ("cv3b_pjw_hz_meas", Xm, Xmt, lambda k: MultiHorizonRisk(kind="cat", seeds=(0, 1, 2))),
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
