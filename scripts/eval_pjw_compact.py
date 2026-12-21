"""Evaluate the strong compact horizon-classifier members from goodpjw2008's notebook."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("NBC_DATA", str(ROOT / "data" / "raw"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "references" / "goodpjw_extracted"))

import pandas as pd  # noqa: E402

from common import load_split  # noqa: E402
from evaluate import evaluate_cached  # noqa: E402
from k1 import H7, K2, MEAS  # noqa: E402
from pub_models import Bag, Horizons, Imputed  # noqa: E402
from validation import make_folds  # noqa: E402


def main():
    tr, tabs = load_split("train")
    te, tt = load_split("test")
    T, E = tr.PROGRESSDAY.to_numpy(float), tr.PROGRESS.to_numpy(int)
    F = pd.read_parquet(ROOT / "artifacts/features_pjw_train.parquet")
    FT = pd.read_parquet(ROOT / "artifacts/features_pjw_test.parquet")
    study = te.STUDYTYPE.to_numpy()
    folds = make_folds(T, E, k=5, repeats=1, seed=2026)
    clin = [c for c in K2 if c != "p_stageinit_na" and c in F.columns]
    clin_meas = [c for c in clin + MEAS if c in F.columns]
    jobs = {
        "pjw_hz_clin_bag3": Imputed(Bag(lambda s: Horizons(cols=clin, horizons=H7, seed=s), seeds=(0, 1, 2)), clin),
        "pjw_hz_meas_bag3": Imputed(Bag(lambda s: Horizons(cols=clin_meas, horizons=H7, seed=s), seeds=(0, 1, 2)), clin_meas),
        "pjw_hz_clin_seed0": Imputed(Horizons(cols=clin, horizons=H7, seed=0), clin),
    }
    only = set(sys.argv[1].split(",")) if len(sys.argv) > 1 else None
    for name, proto in jobs.items():
        if only is not None and name not in only:
            continue
        try:
            evaluate_cached(name, lambda k, p=proto: p, F, T, E, folds, FT, study)
        except Exception as exc:
            print(f"[FAILED] {name}: {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    main()
