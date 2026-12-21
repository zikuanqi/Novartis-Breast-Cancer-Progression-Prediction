"""First screening round: classical survival learners on public/own feature views."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cao_probit_v1 import MultiScaleCatAFT  # noqa: E402
from evaluate import evaluate_cached, RESULTS_PATH  # noqa: E402
from model_zoo import (CatBoostAFT, CatBoostCox, CureWeibull, ETMart, EfronPercentileCox,  # noqa: E402
                       PairwiseKernel, XGBAFT, XGBCox)
from validation import load_split, make_folds  # noqa: E402


def main():
    train, _ = load_split()
    T = train.PROGRESSDAY.to_numpy(dtype=float)
    E = train.PROGRESS.to_numpy(dtype=int)
    folds = make_folds(T, E, k=5, repeats=1, seed=2026)
    test, _ = load_split(split="test")
    lists = json.loads((ROOT / "artifacts/feature_lists.json").read_text())
    F = {
        "cao": pd.read_parquet(ROOT / "artifacts/features_cao_train.parquet"),
        "union": pd.read_parquet(ROOT / "artifacts/features_union_train.parquet"),
    }
    WT = {
        "cao": pd.read_parquet(ROOT / "artifacts/features_cao_test.parquet"),
        "union": pd.read_parquet(ROOT / "artifacts/features_union_test.parquet"),
    }
    wide = pd.read_parquet(ROOT / "artifacts/features_wide_train.parquet")
    wide_t = pd.read_parquet(ROOT / "artifacts/features_wide_test.parquet")
    for view, cols in {
        "wide_all": lists["wide_all"],
        "wide_nosched": lists["wide_nosched"],
        "wide_core": lists["wide_core"],
        "wide_clinical": lists["wide_clinical"],
    }.items():
        F[view] = wide[cols].reset_index(drop=True)
        WT[view] = wide_t[cols].reset_index(drop=True)

    study = test.STUDYTYPE.to_numpy()
    jobs = []
    # --- fast linear/tree baselines across feature views
    for view, l2s in [("cao", [0.5, 1.5, 4.0]), ("wide_core", [0.5, 1.5, 4.0]),
                      ("wide_nosched", [1.0, 4.0, 12.0]), ("wide_all", [1.0, 4.0, 12.0]),
                      ("union", [1.5, 8.0, 25.0])]:
        for l2 in l2s:
            jobs.append((f"s1_{view}_cox_l2_{l2:g}", view,
                         lambda k, l=l2: EfronPercentileCox(penalty=l / 100.0)))
    # NOTE: EfronPercentileCox uses penalty scaled by 1/n in the objective.  The
    # penalty in that class is in the same parameterization as public code where
    # 0.1 is strong; l2/100 gives a comparable ridge sweep.
    for view, rounds, depth, eta in [
        ("cao", 400, 2, 0.02), ("wide_core", 400, 2, 0.02), ("wide_nosched", 400, 2, 0.02),
        ("wide_all", 400, 2, 0.02), ("union", 400, 2, 0.02),
    ]:
        jobs.append((f"s1_{view}_xgbcox_r{rounds}_d{depth}", view,
                     lambda k, r=rounds, d=depth, e=eta: XGBCox(n_estimators=r, max_depth=d, eta=e, seed=100 + k)))
        jobs.append((f"s1_{view}_xgbaft_r{rounds}_d{depth}", view,
                     lambda k, r=rounds, d=depth, e=eta: XGBAFT(n_estimators=r, max_depth=d, eta=e, seed=200 + k,
                                                                   distribution="normal", scale=1.0)))
    jobs += [
        ("s1_cao_catcox", "cao", lambda k: CatBoostCox(iterations=700, depth=2, seed=300 + k)),
        ("s1_wide_core_catcox", "wide_core", lambda k: CatBoostCox(iterations=700, depth=2, seed=350 + k)),
        ("s1_cao_cataft_1", "cao", lambda k: CatBoostAFT(iterations=600, depth=2, seed=400 + k, scale=0.6)),
        ("s1_wide_core_cataft_1", "wide_core", lambda k: CatBoostAFT(iterations=600, depth=2, seed=450 + k, scale=0.6)),
        ("s1_cao_etmart", "cao", lambda k: ETMart(n_estimators=600, min_samples_leaf=15, max_features=0.3, seed=500 + k)),
        ("s1_wide_core_etmart", "wide_core", lambda k: ETMart(n_estimators=600, min_samples_leaf=15, max_features=0.3, seed=550 + k)),
        ("s1_cao_cureweibull", "cao", lambda k: CureWeibull(tau=730, penalty=0.1)),
    ]
    only = set(sys.argv[1].split(",")) if len(sys.argv) > 1 else None
    for name, view, factory in jobs:
        if only is not None and name not in only:
            continue
        try:
            evaluate_cached(name, factory, F[view], T, E, folds, WT[view], study)
        except Exception as exc:
            print(f"[FAILED] {name}: {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    main()
