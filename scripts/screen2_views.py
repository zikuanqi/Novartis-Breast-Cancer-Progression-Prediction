"""Screen feature views with fast linear and boosted survival models (1x5 CV)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cao_probit_v1 import CoxRidge  # noqa: E402
from evaluate import evaluate_cached  # noqa: E402
from model_zoo import CatBoostAFT, CatBoostCox, EfronPercentileCox, ETMart, XGBAFT, XGBCox  # noqa: E402
from validation import load_split, make_folds  # noqa: E402


def main():
    root = ROOT / "artifacts"
    lists = json.loads((root / "feature_lists.json").read_text())
    wide = pd.read_parquet(root / "features_wide_train.parquet")
    wide_t = pd.read_parquet(root / "features_wide_test.parquet")
    union = pd.read_parquet(root / "features_union_train.parquet")
    union_t = pd.read_parquet(root / "features_union_test.parquet")
    F = {v: wide[lists[v]].reset_index(drop=True) for v in ("wide_core", "wide_nosched", "wide_all")}
    FT = {v: wide_t[lists[v]].reset_index(drop=True) for v in ("wide_core", "wide_nosched", "wide_all")}
    F["union"], FT["union"] = union, union_t
    train, _ = load_split()
    test, _ = load_split(split="test")
    T, E = train.PROGRESSDAY.to_numpy(float), train.PROGRESS.to_numpy(int)
    folds = make_folds(T, E, k=5, repeats=1, seed=2026)
    study = test.STUDYTYPE.to_numpy()
    only = set(sys.argv[1].split(",")) if len(sys.argv) > 1 else None

    for view in ["wide_core", "wide_nosched", "wide_all", "union"]:
        X, XT = F[view], FT[view]
        p = X.shape[1]
        jobs = []
        for l2 in ([0.5, 1.5, 5.0, 15.0] if view != "union" else [1.5, 5.0, 15.0, 40.0]):
            jobs.append((f"s2_{view}_coxridge_l2_{l2:g}", lambda k, l=l2: CoxRidge(l2=l)))
        for pen in ([0.3, 1.0, 3.0] if view != "union" else [1.0, 3.0, 8.0]):
            jobs.append((f"s2_{view}_efron_pen_{pen:g}", lambda k, pp=pen: EfronPercentileCox(penalty=pp)))
        jobs += [
            (f"s2_{view}_xgbcox_d2", lambda k: XGBCox(n_estimators=400, max_depth=2, seed=100 + k)),
            (f"s2_{view}_xgbaft_d2", lambda k: XGBAFT(n_estimators=400, max_depth=2, seed=200 + k)),
            (f"s2_{view}_catcox_d2", lambda k: CatBoostCox(iterations=700, depth=2, seed=300 + k)),
            (f"s2_{view}_cataft_d2", lambda k: CatBoostAFT(iterations=600, depth=2, seed=400 + k, scale=0.6)),
            (f"s2_{view}_etmart", lambda k: ETMart(n_estimators=600, min_samples_leaf=15, max_features=0.3,
                                                    seed=500 + k)),
        ]
        for name, factory in jobs:
            if only is not None and name not in only:
                continue
            try:
                evaluate_cached(name, factory, X, T, E, folds, XT, study)
            except Exception as exc:
                print(f"[FAILED] {name}: {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    main()
