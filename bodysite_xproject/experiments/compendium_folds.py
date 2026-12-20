"""Freeze the Compendium's 10 project folds in a file, so every script and environment uses them.

Why: sklearn's GroupKFold sorts projects by size with an unstable np.argsort. 118 of the 275
scored projects are capped at exactly 200 samples, so ties are common, and numpy 1.26 (DEBIAS-M
environment) and numpy 2.2 (main environment) break them differently: 166 of 275 projects land
in another fold. That alone moves baseline A's region LOPO from 0.246 (main) to 0.231 (DEBIAS-M
environment), about ten times the seed SD (audit of 12/12/2026).

This script rebuilds the drawn samples exactly as debiasm_compendium.main (regions with >= 5
projects, at most 200 samples per project, seed 42) and writes the GroupKFold(10) partition of
the numpy it runs under. Run it in the DEBIAS-M environment: that is the partition behind the
saved DEBIAS-M results (outputs/debiasm/compendium/), so new arms read from this file pair with
them by seed.

Writes outputs/round6/compendium/folds_groupkfold10.csv: sample (PROJECT_SRR), project, region,
scored (project has >= 25 drawn samples), fold, plus the numpy version in folds_groupkfold10.json.

Run from bodysite_xproject/:
    C:/Users/vinic/venvs/debiasm/Scripts/python.exe experiments/compendium_folds.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from compendium_model import MIN_PROJECTS  # noqa: E402

CAP, N_FOLDS = 200, 10
data = Path("outputs/round6/compendium")


def drawn_samples(meta):
    """The 37,492 samples of debiasm_compendium.main, in its row order."""
    per_region = meta[meta.region != "unknown"].groupby("region").project.nunique()
    labelled = meta[meta.region.isin(per_region[per_region >= MIN_PROJECTS].index)]
    chosen = (labelled.groupby("project", group_keys=False)
              .apply(lambda d: d.sample(min(len(d), CAP), random_state=42),
                     include_groups=False).index)
    ev = np.zeros(len(meta), dtype=bool)
    ev[chosen] = True
    return meta[ev].reset_index(drop=True)


def main():
    meta = pd.read_csv(data / "meta.csv", low_memory=False)
    ev = drawn_samples(meta)
    groups = ev.project.values
    fold = np.empty(len(ev), dtype=int)
    for k, (_, te) in enumerate(GroupKFold(n_splits=N_FOLDS).split(np.zeros(len(ev)), groups=groups)):
        fold[te] = k
    sizes = ev.project.value_counts()
    min_test = yaml.safe_load(open("config.yaml")).get("min_test_samples", 25)
    out = pd.DataFrame({"sample": ev["sample"], "project": groups, "region": ev.region,
                        "scored": ev.project.isin(sizes[sizes >= min_test].index), "fold": fold})
    assert out["sample"].is_unique
    assert out.groupby("project").fold.nunique().max() == 1, "a project is split across folds"
    out.to_csv(data / "folds_groupkfold10.csv", index=False)
    (data / "folds_groupkfold10.json").write_text(json.dumps(
        {"numpy": np.__version__, "sklearn": sklearn.__version__, "n_samples": len(out),
         "n_scored": int(out.scored.sum()), "n_projects": int(out.project.nunique()),
         "fold_sizes": out.fold.value_counts().sort_index().tolist()}, indent=2))
    print(f"[folds] {len(out)} samples, {out.project.nunique()} projects, scored {out.scored.sum()}, "
          f"numpy {np.__version__}; sizes {out.fold.value_counts().sort_index().tolist()}")


if __name__ == "__main__":
    main()
