"""Compendium: is the round 7 filter's drop in LOPO the filter, or the folds changing?

GroupKFold balances fold sizes, so removing samples can move projects between folds, and A_filter
then runs on a different split from A. Here the folds come from the unfiltered samples and stay
fixed for both arms, seeds 0-4, raw genus.

Writes outputs/round7/compendium/filter_fixed_folds.csv.

Run from bodysite_xproject/:
    python experiments/filter_fixed_folds.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from ablation_seeds import seeded  # noqa: E402
from compendium_model import _rf  # noqa: E402
from paper_methods import load_compendium, outlier_mask  # noqa: E402


def score(Xv, y, groups, folds, keep, cfg):
    """Train and test on the kept samples of the fixed folds; projects of >= min_test_samples."""
    pred = np.empty(len(y), dtype=object)
    for tr, te in folds:
        tr, te = tr[keep[tr]], te[keep[te]]
        pred[te] = _rf(cfg).fit(Xv[tr], y[tr]).predict(Xv[te])
    sizes = pd.Series(groups[keep]).value_counts()
    s = keep & np.isin(groups, sizes[sizes >= cfg.get("min_test_samples", 25)].index)
    return (float(balanced_accuracy_score(y[s], pred[s].astype(str))),
            float(f1_score(y[s], pred[s].astype(str), average="macro")), int(s.sum()))


def main():
    args = argparse.Namespace(smoke=False, cap=200)
    config = yaml.safe_load(open("config.yaml"))
    X, meta, ev, depth, share, cfg = load_compendium(args, config)
    drop = outlier_mask(depth, share, meta.project.values)[ev]
    Xv, y, groups = X.values[ev], meta.region.values[ev], meta.project.values[ev]

    def assign(mask):
        f = pd.Series(index=np.unique(groups[mask]), dtype=int)
        for i, (_, te) in enumerate(GroupKFold(n_splits=10).split(Xv[mask], y[mask], groups[mask])):
            f[np.unique(groups[mask][te])] = i
        return f

    before, after = assign(np.ones(len(y), dtype=bool)), assign(~drop)
    common = before.index.intersection(after.index)
    print(f"[filter] {int((before[common] != after[common]).sum())} of {len(common)} projects change "
          f"fold under the filter", flush=True)

    folds = list(GroupKFold(n_splits=10).split(Xv, y, groups))
    rows = []
    for seed in range(5):
        c = seeded(cfg, seed)
        a, af, an = score(Xv, y, groups, folds, np.ones(len(y), dtype=bool), c)
        b, bf, bn = score(Xv, y, groups, folds, ~drop, c)
        rows.append({"seed": seed, "A_balacc": round(a, 4), "A_filter_balacc": round(b, 4),
                     "diff_balacc": round(b - a, 4), "A_macro_f1": round(af, 4),
                     "A_filter_macro_f1": round(bf, 4), "diff_macro_f1": round(bf - af, 4),
                     "n_A": an, "n_A_filter": bn,
                     "projects_changing_fold": int((before[common] != after[common]).sum()),
                     "projects_common": len(common)})
        print(rows[-1], flush=True)
    d = pd.DataFrame(rows)
    d.to_csv("outputs/round7/compendium/filter_fixed_folds.csv", index=False)
    print(d[["A_balacc", "A_filter_balacc", "diff_balacc", "diff_macro_f1"]].agg(["mean", "std"]).round(4))


if __name__ == "__main__":
    main()
