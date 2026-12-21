"""Evaluate the public wide clinical panel ranker on our common folds."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("NBC_DATA", str(ROOT / "data" / "raw"))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

import wide_public as pw  # noqa: E402
from evaluate import evaluate_cached  # noqa: E402
from validation import RAW, load_split, make_folds  # noqa: E402


class WideHead:
    def fit(self, X, T, E):
        self.panel = pw.fit_clinical_rankers(X, T, E)
        return self

    def predict(self, X):
        return pw.score_clinical_panel(X, self.panel)


def main():
    tr, tabs = load_split(RAW, "train")
    te, tt = load_split(RAW, "test")
    F, FT = pw.prepare(tr, tabs, te, tt)
    T, E = tr.PROGRESSDAY.to_numpy(float), tr.PROGRESS.to_numpy(int)
    folds = make_folds(T, E, k=5, repeats=1, seed=2026)
    study = te.STUDYTYPE.to_numpy()
    evaluate_cached("hor_wide_public_s1", lambda k: WideHead(), F, T, E, folds, FT, study)


if __name__ == "__main__":
    main()
