"""Build all local feature caches from the official competition CSV files.

Run this once after downloading/extracting data into data/raw.  The generated
Parquet and JSON files live under artifacts/ (ignored by git) and are consumed
by run_cv3.py, run_cv3b.py, screen2_views.py, etc.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cao_probit_v1 import build_features_v3, select_usable_c3  # noqa: E402
from features_wide import build_wide_features, feature_groups, usable_columns  # noqa: E402
from pjw_features import build_features as build_pjw_features, usable as usable_pjw  # noqa: E402
from pjw_k1 import K2  # noqa: E402
from validation import RAW, load_split  # noqa: E402


def main():
    artifact_dir = ROOT / "artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    train, tabs = load_split(RAW, "train")
    test, ttabs = load_split(RAW, "test")

    # --- Cao COMPACT_V3 (155 biological/clinical stable features) ---
    cao_all = build_features_v3(train, tabs)
    cao_all_t = build_features_v3(test, ttabs).reindex(columns=cao_all.columns)
    cao_cols = select_usable_c3(cao_all, min_nonzero=10)
    cao_all.to_parquet(artifact_dir / "features_cao_all_train.parquet")
    cao_all_t.to_parquet(artifact_dir / "features_cao_all_test.parquet")
    cao_all[cao_cols].to_parquet(artifact_dir / "features_cao_train.parquet")
    cao_all_t[cao_cols].to_parquet(artifact_dir / "features_cao_test.parquet")

    # --- Kaliden-style wide clinical table + named views ---
    wide = build_wide_features(train, tabs)
    wide_t = build_wide_features(test, ttabs).reindex(columns=wide.columns)
    wide_keep = usable_columns(wide)
    G = feature_groups(wide_keep)
    wide.to_parquet(artifact_dir / "features_wide_train.parquet")
    wide_t.to_parquet(artifact_dir / "features_wide_test.parquet")

    # --- goodpjw compact 40/54-column clinical panel ---
    pjw = build_pjw_features(train, tabs).reset_index(drop=True)
    pjw_t = build_pjw_features(test, ttabs).reset_index(drop=True)
    pjw_keep = [c for c in pjw.columns if c in usable_pjw(pjw)]
    pjw = pjw[pjw_keep]
    pjw_t = pjw_t.reindex(columns=pjw_keep)
    pjw.to_parquet(artifact_dir / "features_pjw_train.parquet")
    pjw_t.to_parquet(artifact_dir / "features_pjw_test.parquet")

    # --- feature lists used by screen2_views.py / feature_ablation experiments ---
    feature_lists = {
        "cao": cao_cols,
        "wide_all": wide_keep,
        "wide_nosched": [c for c in wide_keep if c not in G["schedule"]],
        "wide_core": [c for c in wide_keep if c not in G["schedule"] and c not in G["sparse"]],
        "wide_clinical": [c for c in wide_keep if c not in G["schedule"] and c not in G["sparse"]
                          and c.startswith(("p_", "m_", "r_", "s_", "e_", "q_"))],
        "cao_all": list(cao_all.columns),
    }
    feature_lists["union"] = feature_lists["cao"] + ["w_" + c for c in feature_lists["wide_nosched"]]
    (artifact_dir / "feature_lists.json").write_text(json.dumps(feature_lists, indent=2), encoding="utf-8")

    # --- convenience combined tables used in later screens ---
    union = pd.concat(
        [cao_all[cao_cols].reset_index(drop=True),
         wide[feature_lists["wide_nosched"]].add_prefix("w_").reset_index(drop=True)], axis=1)
    union_t = pd.concat(
        [cao_all_t[cao_cols].reset_index(drop=True),
         wide_t[feature_lists["wide_nosched"]].add_prefix("w_").reset_index(drop=True)], axis=1)
    union.to_parquet(artifact_dir / "features_union_train.parquet")
    union_t.to_parquet(artifact_dir / "features_union_test.parquet")

    clin = [c for c in K2 if c != "p_stageinit_na" and c in pjw.columns]
    cao_pjw = pd.concat(
        [cao_all[cao_cols].reset_index(drop=True), pjw[clin].add_prefix("pjw_").reset_index(drop=True)], axis=1)
    cao_pjw_t = pd.concat(
        [cao_all_t[cao_cols].reset_index(drop=True), pjw_t[clin].add_prefix("pjw_").reset_index(drop=True)], axis=1)
    cao_pjw.to_parquet(artifact_dir / "features_cao_pjw_train.parquet")
    cao_pjw_t.to_parquet(artifact_dir / "features_cao_pjw_test.parquet")

    print("Built feature caches in", artifact_dir)
    print("Cao155:", len(cao_cols), "| wide usable:", len(wide_keep), "| PJW usable:", len(pjw_keep),
          "| union:", union.shape, "| Cao+PJW:", cao_pjw.shape, flush=True)


if __name__ == "__main__":
    main()
