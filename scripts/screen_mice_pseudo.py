"""Screen MICE-Cox and jackknife pseudo-observation ridge models on Cao155."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("NBC_DATA", str(ROOT / "data" / "raw"))
sys.path.insert(0, str(ROOT / "src"))

from evaluate import evaluate_cached  # noqa: E402
from model_zoo import MiceCox, PseudoRidge  # noqa: E402
from validation import load_split, make_folds  # noqa: E402


def main():
    root = ROOT / "artifacts"
    X = pd.read_parquet(root / "features_cao_train.parquet")
    XT = pd.read_parquet(root / "features_cao_test.parquet")
    tr, _ = load_split()
    te, _ = load_split(split="test")
    T, E = tr.PROGRESSDAY.to_numpy(float), tr.PROGRESS.to_numpy(int)
    folds = make_folds(T, E, k=5, repeats=1, seed=2026)
    study = te.STUDYTYPE.to_numpy()
    for name, factory in [
        ("pseudo_mh_a200", lambda k: PseudoRidge(target="mh", alpha=200)),
        ("pseudo_mh_a1000", lambda k: PseudoRidge(target="mh", alpha=1000)),
        ("pseudo_rmst_a1000", lambda k: PseudoRidge(target="rmst", alpha=1000)),
        ("pseudo_km_a1000", lambda k: PseudoRidge(target="km", alpha=1000)),
        ("mice_cox_l2_0.5", lambda k: MiceCox(l2=0.5, max_iter=5)),
    ]:
        try:
            evaluate_cached(name, factory, X, T, E, folds, XT, study)
        except Exception as exc:
            print(f"[FAILED] {name}: {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    main()
