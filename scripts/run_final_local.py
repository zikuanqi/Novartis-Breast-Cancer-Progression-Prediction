"""Fit the final ensemble on all local training rows and write a placeholder submission."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from validation import RAW, load_split  # noqa: E402
from final_ensemble import FinalEnsemble  # noqa: E402


def main():
    train, tabs = load_split(RAW, "train")
    test, ttabs = load_split(RAW, "test")
    template = __import__("pandas").read_csv(RAW / "sample_submission.csv")
    T = train["PROGRESSDAY"].to_numpy(float)
    E = train["PROGRESS"].to_numpy(int)
    weights = json.loads((ROOT / "artifacts" / "final_weights.json").read_text())
    print("weights", weights, flush=True)
    t0 = time.perf_counter()
    model = FinalEnsemble(weights, full_fit=True, verbose=True).fit(train, tabs, T, E)
    sub = model.make_submission(test, ttabs, template)
    out = ROOT / "artifacts" / "final_submission_local.csv"
    sub.to_csv(out, index=False)
    print("wrote", out, "rows", len(sub), "elapsed", round(time.perf_counter() - t0, 1), flush=True)
    print(sub.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
