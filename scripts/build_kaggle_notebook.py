"""Build a self-contained offline Kaggle notebook for the final ensemble."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SLUG = "novartis-breastcancer-final"
OWNER = os.environ.get("KAGGLE_OWNER", "zikuanqi")
OUT = ROOT / "kaggle" / SLUG


def _lines(text: str) -> list[str]:
    return text.splitlines(keepends=True)


def _md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(text)}


def _code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": _lines(text)}


def main():
    weights_path = ROOT / "artifacts" / "final_weights.json"
    if not weights_path.exists():
        raise SystemExit(f"missing {weights_path}; choose final weights first")
    raw_weights = json.loads(weights_path.read_text(encoding="utf-8"))
    # Weights can be a flat member dictionary (v1) or per-STUDYTYPE
    # dictionaries (v3, tuned after the diagnostic trial-half probe).
    if all(isinstance(v, dict) for v in raw_weights.values()):
        weights = {str(int(st)): {k: float(v) for k, v in wd.items() if float(v) > 0}
                   for st, wd in raw_weights.items()}
        if not weights or any(not wd for wd in weights.values()):
            raise SystemExit("final per-study weights are empty")
    else:
        weights = {k: float(v) for k, v in raw_weights.items() if float(v) > 0}
        if not weights:
            raise SystemExit("final weights are empty")
    OUT.mkdir(parents=True, exist_ok=True)

    intro = """# Novartis Breast Cancer Progression Prediction — final offline ensemble

**Task** · Rank Day-99 advanced breast-cancer patients by risk of earlier disease progression.
The official score averages Harrell's C-index separately inside clinical-trial (`STUDYTYPE=1`)
and registry (`STUDYTYPE=2`) patients. Only registry patients are labelled in training, so
the trial half is handled by domain-invariant clinical features and per-study rank
normalisation.

**This notebook** is self-contained, CPU-only, deterministic, uses no internet and no
external data beyond the official competition files. Its code was generated from the
project in `D:\\kaggle\\novartis-breastcancer`; see `README.md` and
`reports/EXPERIMENTS.md` for validation details and public-work attribution.

**Method** · A rank blend of several survival/ranking learners:
* pairwise-kernel logistic rankers and a pairwise squared-loss ranker on 155 domain-engineered clinical features;
* ridge Cox, multi-scale CatBoost AFT, and related survival models on the same features;
* IPCW-weighted multi-horizon progression classifiers and compact pairwise rankers on a 40/54-column clinical feature set.

Each member is converted to probit-normal ranks **within each STUDYTPE** before blending,
so neither half can dominate the other. Final predictions are finite ranks in (0, 1].
The trial (`STUDYTYPE=1`) and registry (`STUDYTYPE=2`) halves can use different mixtures;
this notebook uses the configuration in `WEIGHTS` below.
"""
    cells = [_md(intro)]
    module_files = [
        "cao_probit_v1.py",
        "horizon_models.py",
        "pjw_features.py",
        "pjw_k1.py",
        "wide_public.py",
        "model_zoo.py",
        "final_ensemble.py",
    ]
    for filename in module_files:
        text = (ROOT / "src" / filename).read_text(encoding="utf-8")
        cells.append(_code("%%writefile " + filename + "\n" + text))

    run_code = f'''# Final offline inference: fit on the labelled registry training cohort, score the hidden cohort.
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd

WORK = Path.cwd()
if str(WORK) not in sys.path:
    sys.path.insert(0, str(WORK))
from final_ensemble import FinalEnsemble

def find_data_root():
    candidates = [
        Path("/kaggle/input/novartis-breastcancer"),
        Path("/kaggle/input/competitions/novartis-breastcancer"),
        Path("/kaggle/input"),
        Path("data/raw"), Path("data"),
    ]
    for p in candidates:
        if (p / "train.csv").is_file() and (p / "test.csv").is_file():
            return p
    base = Path("/kaggle/input")
    if base.exists():
        for p in base.rglob("train.csv"):
            if (p.parent / "test.csv").is_file() and (p.parent / "train" / "PriorMED.csv").is_file():
                return p.parent
    raise FileNotFoundError("official competition data root was not found")

def read_split(root, split):
    base = pd.read_csv(root / f"{{split}}.csv", dtype={{"USUBJID": str}})
    tables = ["VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"]
    tabs = {{t: pd.read_csv(root / split / f"{{t}}.csv", dtype={{"USUBJID": str}}) for t in tables}}
    return base, tabs

root = find_data_root()
train, tabs = read_split(root, "train")
test, ttabs = read_split(root, "test")
template = pd.read_csv(root / "sample_submission.csv", dtype={{"USUBJID": str}})
assert set(test["USUBJID"]) == set(template["USUBJID"]), "test/template IDs do not match"
print("data root:", root, "| train:", train.shape, "| test:", test.shape,
      "| test studies:", test["STUDYTYPE"].value_counts().to_dict(), flush=True)
T = train["PROGRESSDAY"].to_numpy(dtype=float)
E = train["PROGRESS"].to_numpy(dtype=int)
WEIGHTS = {json.dumps(weights, ensure_ascii=False)}
print("member weights:", WEIGHTS, flush=True)
t0 = time.perf_counter()
model = FinalEnsemble(WEIGHTS, full_fit=True, verbose=True)
model.fit(train, tabs, T, E)
sub = model.make_submission(test, ttabs, template)
assert list(sub.columns) == ["USUBJID", "prediction"]
assert len(sub) == len(template) and sub["USUBJID"].is_unique
assert np.isfinite(sub["prediction"]).all()
out = Path("/kaggle/working/submission.csv") if Path("/kaggle/working").is_dir() else Path("submission.csv")
out.parent.mkdir(parents=True, exist_ok=True)
sub.to_csv(out, index=False, encoding="utf-8")
print("saved", out, "rows", len(sub), "elapsed_sec", round(time.perf_counter() - t0, 1))
print(sub.head().to_string(index=False))
'''
    cells.append(_code(run_code))
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.7"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    nb_path = OUT / "submission.ipynb"
    nb_path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    metadata = {
        "id": f"{OWNER}/{SLUG}",
        # Kaggle derives the public slug from the title, so keep it aligned
        # with the intended id (otherwise the CLI warns and uses the title slug).
        "title": "Novartis Breastcancer Final",
        "code_file": "submission.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "competition_sources": ["novartis-breastcancer"],
        "dataset_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (OUT / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (OUT / "run_submission.py").write_text(run_code, encoding="utf-8")
    print("wrote", nb_path, "bytes", nb_path.stat().st_size, "cells", len(cells))
    print("weights", weights)


if __name__ == "__main__":
    main()
