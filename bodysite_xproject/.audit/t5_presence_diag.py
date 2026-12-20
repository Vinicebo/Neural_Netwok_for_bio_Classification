"""How well presence/absence alone gives away the instrument (seed 0, the T5 instrument control).

Run from bodysite_xproject/:  python .audit/t5_presence_diag.py
A correction that leaves the zeros as they are cannot change this matrix.
"""
import sys

import numpy as np
import yaml

sys.path[:0] = [".", "experiments"]
import instrument_correction_hmc as h  # noqa: E402
from ablation_seeds import seeded  # noqa: E402
from compendium_linear import control  # noqa: E402

X, meta, folds = h.load_design(False)
cfg = seeded(yaml.safe_load(open("config.yaml")), 0)
acc, bacc, k = control((X > 0).astype(np.float32), meta.instrument_family.values, cfg, "A")
print(f"presence/absence only: instrument control accuracy {acc:.4f}, balanced {bacc:.4f}, {k} classes")
