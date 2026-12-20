"""Does a DEBIAS-M control rise only because the corrected matrix mixes 10 fold models? (seed 0)

debiasm_instrument and D correct every held-out fold with a different model, and a study sits in
one fold, so the model that corrected a row tells which fold (which projects) it came from. Here
the instrument control and the study control are read inside each fold, where every row has the
same model, on the raw counts, on D and on DEBIAS-M by instrument. Same rows, same classes
(those with >= 40 samples in the fold), same forest as the controls of T5.

Run from bodysite_xproject/:  python .audit/t5_within_fold_diag.py
"""
import glob
import sys

import numpy as np
import pandas as pd
import yaml

sys.path[:0] = [".", "experiments"]
import instrument_correction_hmc as h  # noqa: E402
from ablation_seeds import seeded  # noqa: E402
from compendium_linear import control  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
X, meta, folds = h.load_design(False)
cfg = seeded(yaml.safe_load(open("config.yaml")), 0)
inst, proj, fold = meta.instrument_family.values, meta.project.values, folds.fold.values
inst_dir = glob.glob("outputs/instrument_correction/folds/*/")
assert len(inst_dir) == 1, inst_dir
arms = {"raw": None, "D": "outputs/debiasm/compendium/folds", "by instrument": inst_dir[0]}

rows = []
for k in range(10):
    te = fold == k
    for name, d in arms.items():
        M = X[te] if d is None else np.load(f"{d}/s0_k{k}.npz", allow_pickle=True)["oof"]
        assert len(M) == te.sum()
        for target, labels in [("instrument", inst[te]), ("study", proj[te])]:
            _, bacc, n_classes = control(M, labels, cfg, "A")
            rows.append({"fold": k, "arm": name, "target": target, "balanced": bacc,
                         "classes": n_classes})
    print(f"fold {k} done", flush=True)
r = pd.DataFrame(rows)
r.to_csv("outputs/instrument_correction/within_fold_controls_s0.csv", index=False)
print(r.pivot_table(index="arm", columns="target", values="balanced").round(3).to_string())
print(r.pivot_table(index="arm", columns="target", values="classes").round(1).to_string())
