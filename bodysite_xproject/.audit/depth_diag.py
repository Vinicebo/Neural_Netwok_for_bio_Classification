"""Diagnostic, seed 0: study control on log1p(counts/depth x 1e4) without PCA (1,466 taxa)."""
import sys, numpy as np, pandas as pd, scipy.sparse as sp, yaml
sys.path[:0] = [".", "experiments"]
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
from compendium_linear import lean_predict, log1p_cp10k
from ablation_seeds import seeded
f = pd.read_csv("outputs/round6/compendium/folds_groupkfold10.csv")
meta = pd.read_csv("outputs/round6/compendium/meta.csv", low_memory=False)
rows = meta.reset_index().merge(f[["sample"]], on="sample")["index"].values
X = log1p_cp10k(sp.load_npz("outputs/round6/compendium/counts.npz")[rows].toarray())
cfg = seeded(yaml.safe_load(open("config.yaml")), 0)
g = f.project.values; big = pd.Series(g).value_counts(); m = np.isin(g, big[big >= 40].index)
Xm, gm = X[m], g[m]; pred = np.empty(m.sum(), dtype=object)
for tr, te in StratifiedKFold(3, shuffle=True, random_state=cfg["random_state"]).split(Xm, gm):
    pred[te] = lean_predict(cfg, "A", Xm[tr], gm[tr], Xm[te])
print("study control, log1p-CP10k without PCA, seed 0:", round(accuracy_score(gm, pred), 4))
