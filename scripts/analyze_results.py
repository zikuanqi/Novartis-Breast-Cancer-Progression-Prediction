"""Summarise CV results and validate the chosen rank-blend weights."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaluate import OOF_DIR, load_oof  # noqa: E402
from metrics import harrell_c_index  # noqa: E402
from validation import load_split  # noqa: E402


def main():
    tr, _ = load_split()
    T, E = tr.PROGRESSDAY.to_numpy(float), tr.PROGRESS.to_numpy(int)
    results = json.loads((ROOT / "artifacts" / "experiment_results.json").read_text())
    rows = []
    for name, r in results.items():
        if name.startswith("cv3") and (OOF_DIR / f"{name}.npz").exists():
            rows.append({"name": name, "repeat_mean": r["repeat_mean"], "repeat_sd": r["repeat_sd"],
                         "fold_mean": r["fold_mean"], "fold_sd": r["fold_sd"],
                         "repeat_scores": ";".join(f"{x:.6f}" for x in r["repeat_scores"])})
    df = pd.DataFrame(rows).sort_values("repeat_mean", ascending=False)
    df.to_csv(ROOT / "reports" / "cv3_model_table.csv", index=False)
    print(df.drop(columns="repeat_scores").to_string(index=False))

    weights_path = ROOT / "artifacts" / "final_weights.json"
    if weights_path.exists():
        weights = json.loads(weights_path.read_text())
        if weights and all(isinstance(v, dict) for v in weights.values()):
            # Local CV can only measure the registry half (STUDYTYPE=2).
            weights = weights.get("2", {})
        weights = {k: float(v) for k, v in weights.items() if float(v) > 0}
        cv_names = {k: ("cv3_" + k) if (OOF_DIR / f"cv3_{k}.npz").exists() else k for k in weights}
        arrs = {cv_names[k]: load_oof(cv_names[k])[0].astype(float) for k in weights}
        R = min(a.shape[0] for a in arrs.values())
        ws = np.asarray([weights[k] for k in weights], float)
        ws /= ws.sum()
        repeat_scores = []
        blend_oof = []
        for r in range(R):
            p = sum(w * arrs[cv_names[k]][r] for w, k in zip(ws, weights))
            blend_oof.append(p)
            repeat_scores.append(harrell_c_index(T, E, p))
        # Patient bootstrap using the average-over-repeats OOF score.
        mean_oof = np.mean(blend_oof, axis=0)
        rng = np.random.default_rng(20261220)
        boots = []
        for _ in range(500):
            idx = rng.integers(0, len(T), len(T))
            boots.append(harrell_c_index(T[idx], E[idx], mean_oof[idx]))
        summary = {
            "weights": weights,
            "repeat_scores": [float(x) for x in repeat_scores],
            "repeat_mean": float(np.mean(repeat_scores)),
            "repeat_sd": float(np.std(repeat_scores, ddof=1)),
            "mean_oof_c": float(harrell_c_index(T, E, mean_oof)),
            "bootstrap_95ci_mean_oof": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
            "member_oof_spearman_mean": None,
        }
        (ROOT / "artifacts" / "final_cv_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("\nFINAL BLEND:")
        print(json.dumps(summary, indent=2))
        print("\nMember rank correlations (first repeat):")
        print(pd.DataFrame({k: arrs[cv_names[k]][0] for k in weights}).corr(method="spearman").round(3).to_string())


if __name__ == "__main__":
    main()
