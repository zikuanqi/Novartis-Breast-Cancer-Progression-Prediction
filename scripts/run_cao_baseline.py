"""Run the attributed public probit baseline on local data as a benchmark."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("NBC_DATA", str(ROOT / "data" / "raw"))
os.environ.setdefault("NBC_OUT", str(ROOT / "artifacts" / "baseline_cao"))
os.environ.setdefault("NBC_REPEATS", os.environ.get("NBC_REPEATS", "1"))

import cao_probit_v1  # noqa: E402

if __name__ == "__main__":
    cao_probit_v1.main()
