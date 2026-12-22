# Final offline inference: fit on the labelled registry training cohort, score the hidden cohort.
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
    base = pd.read_csv(root / f"{split}.csv", dtype={"USUBJID": str})
    tables = ["VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"]
    tabs = {t: pd.read_csv(root / split / f"{t}.csv", dtype={"USUBJID": str}) for t in tables}
    return base, tabs

root = find_data_root()
train, tabs = read_split(root, "train")
test, ttabs = read_split(root, "test")
template = pd.read_csv(root / "sample_submission.csv", dtype={"USUBJID": str})
assert set(test["USUBJID"]) == set(template["USUBJID"]), "test/template IDs do not match"
print("data root:", root, "| train:", train.shape, "| test:", test.shape,
      "| test studies:", test["STUDYTYPE"].value_counts().to_dict(), flush=True)
T = train["PROGRESSDAY"].to_numpy(dtype=float)
E = train["PROGRESS"].to_numpy(dtype=int)
WEIGHTS = {"1": {"cao_kernel_poly": 0.13, "cao_kernel_gap": 0.08, "cao_splinepair": 0.05, "cao_pair_enet": 0.04, "cao_coxridge": 0.05, "cao_cataft_ms": 0.15, "kaliden_wide": 0.5}, "2": {"cao_kernel_gap": 0.5, "pjw_hz_clin": 0.35, "pjw_hz_meas": 0.1, "cao_cataft_ms": 0.05}}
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
