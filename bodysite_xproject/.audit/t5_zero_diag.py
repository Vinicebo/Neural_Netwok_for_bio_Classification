import sys, numpy as np, yaml
sys.path[:0] = [".", "experiments"]
import instrument_correction_hmc as h
from ablation_seeds import seeded
from compendium_linear import control
cfg = seeded(yaml.safe_load(open("config.yaml")), 0)
cfg["rf"] = {**cfg["rf"], "n_estimators": 20}
X, meta, folds = h.load_design(True)
inst = meta.instrument_family.values
Z = h.clr(X)
t = h.BatchLocScale(scale=False).fit(X, inst)          # one fit on all samples: no fold mixing
C = t.transform(X, inst)
keep = np.where(X == 0, Z, C)                           # correct only the non-zero counts
for name, F in [("CLR, uncorrected", Z), ("centred, one global fit", C),
                ("centred, zeros left uncorrected", keep)]:
    print(f"{name:34s} instrument control (bal) {control(F, inst, cfg, 'A')[1]:.4f}")
print("share of zero entries", round(float((X == 0).mean()), 3))
