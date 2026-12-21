"""Data loading and validation helpers shared by local experiments."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
TABLES = ["VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"]


def load_split(root: str | Path = RAW, split: str = "train"):
    root = Path(root)
    base = pd.read_csv(root / f"{split}.csv")
    tabs = {t: pd.read_csv(root / split / f"{t}.csv") for t in TABLES}
    return base, tabs


def make_folds(T, E, k: int = 5, repeats: int = 5, seed: int = 2026):
    """Event x follow-up quartile stratified repeated folds.

    Matches the fold recipe used by several public baselines: assign each
    stratum's shuffled indices round-robin to folds, repeating with new seeds.
    Returns (repeat_index, train_indices, validation_indices) tuples.
    """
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


def summary_stats(x: np.ndarray) -> dict[str, float]:
    a = np.asarray(x, float)
    return {"mean": float(np.mean(a)), "std": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
            "min": float(np.min(a)), "max": float(np.max(a))}


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")
