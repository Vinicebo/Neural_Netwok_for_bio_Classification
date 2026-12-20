"""Per-sample predictions of A (raw genus) and D (DEBIAS-M) on the Compendium, for the figures.

debiasm_compendium.py saved D's fold predictions (folds/s<seed>_k<k>.npz) but not A's. This
rebuilds the same scored samples and the same 10 GroupKFold folds, refits A's forest per fold, reads
D's predictions from the fold files, and checks both pooled balanced accuracies against
debiasm_runs.csv (A: lopo_balacc, D: lopo_foldmodel_balacc, to 1e-4).

Writes outputs/debiasm/compendium/predictions_s<seed>.csv.gz: project, region_true, scored (project
has >= min_test_samples), pred_A, pred_D (forest on corrected data), pred_D_head.

Run with the DEBIAS-M environment, from bodysite_xproject/:
    C:/Users/vinic/venvs/debiasm/Scripts/python.exe experiments/debiasm_predictions.py --seed 0
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import yaml
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from validate import _rf  # noqa: E402
from ablation_seeds import seeded  # noqa: E402
from compendium_model import MIN_PROJECTS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cap", type=int, default=200)
    ap.add_argument("--folds", type=int, default=10)
    args = ap.parse_args()
    data, out = Path("outputs/round6/compendium"), Path("outputs/debiasm/compendium")
    config = yaml.safe_load(open(args.config))

    # same scored samples as debiasm_compendium.main
    counts = sp.load_npz(data / "counts.npz")
    meta = pd.read_csv(data / "meta.csv", low_memory=False)
    per_region = meta[meta.region != "unknown"].groupby("region").project.nunique()
    labelled = meta[meta.region.isin(per_region[per_region >= MIN_PROJECTS].index)]
    chosen = (labelled.groupby("project", group_keys=False)
              .apply(lambda d: d.sample(min(len(d), args.cap), random_state=42),
                     include_groups=False).index)
    ev = np.zeros(len(meta), dtype=bool)
    ev[chosen] = True
    meta_ev = meta[ev].reset_index(drop=True)
    X = counts[ev].toarray().astype(np.float32)
    y, groups = meta_ev.region.values, meta_ev.project.values
    batch = pd.factorize(groups)[0].astype(np.float32)
    Xb = np.column_stack([batch, X]).astype(np.float32)   # D's split was made on this matrix

    cfg = seeded(config, args.seed)
    pred_a = np.empty(len(y), dtype=object)
    pred_d = np.empty(len(y), dtype=object)
    pred_h = np.empty(len(y), dtype=object)
    for k, (tr, te) in enumerate(GroupKFold(n_splits=args.folds).split(Xb, y, groups)):
        z = np.load(out / "folds" / f"s{args.seed}_k{k}.npz", allow_pickle=True)
        pred_d[te], pred_h[te] = z["rf"], z["head"]
        pred_a[te] = _rf(cfg).fit(X[tr], y[tr]).predict(X[te])
        print(f"  fold {k + 1}/{args.folds}: A acc={np.mean(pred_a[te] == y[te]):.3f} "
              f"D acc={np.mean(pred_d[te] == y[te]):.3f}", flush=True)

    sizes = pd.Series(groups).value_counts()
    scored = np.isin(groups, sizes[sizes >= config.get("min_test_samples", 25)].index)
    runs = pd.read_csv(out / "debiasm_runs.csv").set_index("condition")
    checks = [("A", pred_a, float(runs.loc[f"A/s{args.seed}", "lopo_balacc"])),
              ("D", pred_d, float(runs.loc[f"D/s{args.seed}", "lopo_foldmodel_balacc"]))]
    for name, pred, ref in checks:
        got = balanced_accuracy_score(y[scored], pred[scored].astype(str))
        ok = abs(got - ref) < 1e-4
        print(f"[pred] {name} s{args.seed}: LOPO {got:.4f} vs saved {ref:.4f} -> "
              f"{'matches' if ok else 'DIFFERS'}")
        if not ok:
            raise SystemExit(f"{name}: predictions do not reproduce debiasm_runs.csv")
    pd.DataFrame({"project": groups, "region_true": y, "scored": scored, "pred_A": pred_a,
                  "pred_D": pred_d, "pred_D_head": pred_h}).to_csv(
        out / f"predictions_s{args.seed}.csv.gz", index=False)


if __name__ == "__main__":
    main()
