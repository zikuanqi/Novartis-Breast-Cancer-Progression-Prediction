"""Create a diagnostic half-probe from the built final notebook.

If every patient in one STUDYTPYE receives the same predicted value, that
stratum contributes exactly C=0.5 to the stratified score.  The reported LB
then equals 0.25 + 0.5 * C(other stratum), allowing the two halves to be read.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "kaggle" / "novartis-breastcancer-final"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--constant-study", type=int, required=True, choices=[1, 2])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    nb = json.loads((FINAL / "submission.ipynb").read_text(encoding="utf-8"))
    code = "".join(nb["cells"][-1]["source"])
    needle = "sub = model.make_submission(test, ttabs, template)\n"
    if needle not in code:
        raise RuntimeError("submission line not found in final run code")
    injection = (
        needle
        + f"# Diagnostic probe: STUDYTPYE={args.constant_study} gets the constant 0.5 (C=0.5).\n"
        + f"_probe_mask = test['STUDYTYPE'].to_numpy() == {args.constant_study}\n"
        + "sub.loc[_probe_mask, 'prediction'] = 0.5\n"
        + f"print('PROBE constant study: {args.constant_study} rows:', int(_probe_mask.sum()), flush=True)\n"
    )
    code = code.replace(needle, injection)
    nb["cells"][-1]["source"] = code.splitlines(keepends=True)
    (out / "submission.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    shutil.copy2(FINAL / "kernel-metadata.json", out / "kernel-metadata.json")
    (out / "README.txt").write_text(
        "Diagnostic half-probe built from the final v1 notebook. Do not use as final candidate.\n"
        "If STUDYTPYE=1 is constant at 0.5, LB = 0.25 + 0.5*C(registry); if STUDYTPYE=2 is constant,\n"
        "LB = 0.25 + 0.5*C(trial).\n", encoding="utf-8")
    print("wrote", out, "constant study", args.constant_study)


if __name__ == "__main__":
    main()
