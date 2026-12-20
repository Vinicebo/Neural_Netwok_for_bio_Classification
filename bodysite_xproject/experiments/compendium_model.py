"""The round 5 model on the Human Microbiome Compendium (round 6).

The Compendium is gut only, so body site cannot be the target. It does have the BioProject of
every sample, so the structure of the PRIME test is kept with world region as the target:

    PRIME round 5                       here
    target: body site                   target: UN SDG world region (>= 5 projects, not unknown)
    LOPO: body site in a new project    leave-projects-out: region in new projects
    study control: predict the project  study control: predict the project (+ country, region)
    M2: decoder sees the project        M2: decoder sees the project

Region and project go together (most projects come from one country), so getting the region
right in a new project mixes biology with regional protocol. Read every number with that.

Conditions, seeds 0-4, all scored on the same samples, so differences are paired by seed:
    A   raw genus counts (random forest, as in PRIME)
    M0  plain autoencoder latent (dl_extended.FlexAE, the round 5 defaults)
    M2  latent of the decoder conditioned on the project one-hot

Pre-training uses every filtered sample and no region labels. It sees the project id of the
samples it will later score (transductive, as in round 5), but the encoder only reads counts.

Two changes from PRIME, forced by the size (326 projects after the filters):
  * 10 folds by project (GroupKFold) instead of one project at a time. No project is in train
    and test together. Scored as validate.lopo: pooled balanced accuracy and macro-F1, only
    over projects with >= min_test_samples scored samples.
  * Scoring uses at most --cap samples per project (fixed draw, seed 42). Pre-training uses all.

Negative control: the region of each project is reassigned to another project at random, then
leave-projects-out. It must fall to about chance; anything above that is leakage. Shuffling
within a project would do nothing, since almost every project has a single region.

Reads outputs/round6/compendium/ (compendium_load.py). Writes there:
    model_runs.csv           one row per (condition, seed)
    model_summary.csv        mean / SD per condition and metric
    model_paired.csv         M2 - A, M2 - M0, M0 - A per metric: mean, SD, seeds better, paired t
    model_per_region.csv     recall per region, condition and seed
    negative_control.csv     shuffled-region control
    design.json              samples, projects, regions, chance levels
    model_checkpoint.jsonl   finished runs; the script resumes from it

Run from bodysite_xproject/:
    python experiments/compendium_model.py --smoke
    python experiments/compendium_model.py
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import scipy.sparse as sp
import torch
import yaml
from scipy.stats import ttest_rel
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from validate import _rf, mixed_cv_baseline, project_control  # noqa: E402
from ablation_seeds import seeded  # noqa: E402
from ablation_unassigned import append_checkpoint, keep_awake, load_checkpoint  # noqa: E402
from dl_extended import DEFAULT, train, transform  # noqa: E402

METRICS = ["lopo_balacc", "lopo_macro_f1", "mixed_baseline", "gap", "study_control_acc",
           "country_control_acc", "region_control_acc", "lopo_country_balacc"]
BETTER = {"lopo_balacc": 1, "lopo_macro_f1": 1, "gap": -1, "study_control_acc": -1}
MIN_PROJECTS = 5     # as min_projects_per_site in config.yaml


def leave_projects_out(X, y, groups, config, n_folds):
    """validate.lopo with GroupKFold folds. Returns the same pooled scores and per-class recall."""
    Xv, y, groups = np.asarray(X), np.asarray(y), np.asarray(groups)
    min_test = config.get("min_test_samples", 25)
    pred = np.empty(len(y), dtype=object)
    for tr, te in GroupKFold(n_splits=n_folds).split(Xv, y, groups):
        pred[te] = _rf(config).fit(Xv[tr], y[tr]).predict(Xv[te])
    sizes = pd.Series(groups).value_counts()
    scored = np.isin(groups, sizes[sizes >= min_test].index)
    labels = sorted(set(y))
    recall = recall_score(y[scored], pred[scored].astype(str), labels=labels, average=None,
                          zero_division=0)
    return {"balacc": float(balanced_accuracy_score(y[scored], pred[scored].astype(str))),
            "macro_f1": float(f1_score(y[scored], pred[scored].astype(str), average="macro")),
            "n_scored": int(scored.sum()), "n_projects": int(sizes[sizes >= min_test].size),
            "recall": dict(zip(labels, map(float, recall)))}


def evaluate(X, meta, config, name, n_folds, min_projects):
    y, groups = meta.region.values, meta.project.values
    t0 = time.time()
    lo = leave_projects_out(X, y, groups, config, n_folds)
    mixed = mixed_cv_baseline(X, y, config)
    study = project_control(X, groups, config)
    country = project_control(X, meta.iso.values, config)
    region = project_control(X, y, config)
    # country in new projects: only countries with enough projects
    per = meta.groupby("iso").project.nunique()
    c = meta.iso.isin(per[per >= min_projects].index).values
    lc = leave_projects_out(X[c], meta.iso.values[c], groups[c], config, n_folds) \
        if pd.Series(meta.iso.values[c]).nunique() >= 2 else {"balacc": float("nan")}
    row = {"condition": name, "n_features": X.shape[1], "n_scored_samples": lo["n_scored"],
           "n_scored_projects": lo["n_projects"],
           "lopo_balacc": round(lo["balacc"], 4), "lopo_macro_f1": round(lo["macro_f1"], 4),
           "mixed_baseline": round(mixed["balanced_accuracy"], 4),
           "gap": round(mixed["balanced_accuracy"] - lo["balacc"], 4),
           "study_control_acc": round(study.get("accuracy", float("nan")), 4),
           "study_chance": round(study.get("chance", float("nan")), 4),
           "country_control_acc": round(country.get("accuracy", float("nan")), 4),
           "region_control_acc": round(region.get("accuracy", float("nan")), 4),
           "lopo_country_balacc": round(lc["balacc"], 4),
           "n_countries_lopo": int(pd.Series(meta.iso.values[c]).nunique()),
           "eval_seconds": round(time.time() - t0, 1)}
    print(f"  [{name}] feats={row['n_features']} LOPO={row['lopo_balacc']:.3f} "
          f"F1={row['lopo_macro_f1']:.3f} mixed={row['mixed_baseline']:.3f} gap={row['gap']:.3f} "
          f"study={row['study_control_acc']:.3f} country={row['country_control_acc']:.3f} "
          f"({row['eval_seconds']:.0f}s)", flush=True)
    return row, lo["recall"]


def shuffled_regions(meta, seed):
    """Give each project the dominant region of another project (same class sizes in projects)."""
    dominant = meta.groupby("project").region.agg(lambda s: s.mode().iloc[0])
    rng = np.random.default_rng(seed)
    moved = pd.Series(rng.permutation(dominant.values), index=dominant.index)
    return meta.project.map(moved).values


def summarise(rows, out):
    runs = pd.DataFrame(rows)
    runs.to_csv(out / "model_runs.csv", index=False)
    runs["base"] = runs.condition.str.split("/").str[0]
    summ = runs.groupby("base")[METRICS].agg(["mean", "std"]).round(4)
    summ.columns = [f"{m}_{s}" for m, s in summ.columns]
    summ.to_csv(out / "model_summary.csv")
    paired = []
    for a, b in [("M2", "A"), ("M2", "M0"), ("M0", "A")]:
        da = runs[runs.base == a].set_index("seed")
        db = runs[runs.base == b].set_index("seed")
        common = da.index.intersection(db.index)
        for m in METRICS:
            if len(common) < 2:
                continue
            d = (da.loc[common, m] - db.loc[common, m]).astype(float)
            sign = BETTER.get(m)
            paired.append({"comparison": f"{a}_minus_{b}", "metric": m, "n_seeds": len(common),
                           "mean": round(d.mean(), 4), "sd": round(d.std(ddof=1), 4),
                           "n_seeds_better": int((np.sign(d) == sign).sum()) if sign else None,
                           "paired_t_p": round(float(ttest_rel(da.loc[common, m],
                                                               db.loc[common, m]).pvalue), 4)})
    pd.DataFrame(paired).to_csv(out / "model_paired.csv", index=False)
    print(summ.T.to_string())
    print(pd.DataFrame(paired).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--data-dir", default="outputs/round6/compendium")
    ap.add_argument("--out-dir", default=None, help="default: --data-dir")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--conditions", nargs="+", default=["M2", "M0", "A"])
    ap.add_argument("--cap", type=int, default=200, help="scored samples per project")
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--smoke", action="store_true", help="30 projects, 1 seed, 3 epochs, 20 trees")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)

    data = Path(args.data_dir)
    out = Path(args.out_dir or (data / "smoke" if args.smoke else data))
    out.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(open(args.config))
    ae = dict(DEFAULT)
    min_projects, folds, seeds = MIN_PROJECTS, args.folds, args.seeds

    counts = sp.load_npz(data / "counts.npz")
    taxa = (data / "taxa.txt").read_text(encoding="utf-8").splitlines()
    meta = pd.read_csv(data / "meta.csv", low_memory=False)
    assert counts.shape == (len(meta), len(taxa))
    if args.smoke:
        rng = np.random.default_rng(0)
        known = meta[meta.region != "unknown"].project.unique()
        keep = meta.project.isin(rng.choice(known, 30, replace=False)).values
        counts, meta = counts[keep], meta[keep].reset_index(drop=True)
        ae["epochs"], min_projects, folds, seeds = 3, 2, 3, seeds[:1]
        config["rf"] = {**config["rf"], "n_estimators": 20}

    # scored samples: known region with enough projects, capped per project (same draw always)
    per_region = meta[meta.region != "unknown"].groupby("region").project.nunique()
    regions = per_region[per_region >= min_projects].index
    labelled = meta[meta.region.isin(regions)]
    chosen = (labelled.groupby("project", group_keys=False)
              .apply(lambda d: d.sample(min(len(d), args.cap), random_state=42),
                     include_groups=False).index)
    ev = np.zeros(len(meta), dtype=bool)
    ev[chosen] = True
    meta_ev = meta[ev].reset_index(drop=True)

    X_all = pd.DataFrame.sparse.from_spmatrix(counts, columns=taxa).sparse.to_dense()
    x_t = torch.from_numpy(transform(X_all, ae["transform"]))
    X_ev = X_all[ev].reset_index(drop=True).astype(np.float32)
    del X_all
    studies = {p: i for i, p in enumerate(sorted(meta.project.unique()))}
    s_t = torch.tensor(meta.project.map(studies).values, dtype=torch.long)
    torch.set_num_threads(psutil.cpu_count(logical=False) or 4)

    design = {"n_pretrain_samples": int(len(meta)), "n_pretrain_projects": len(studies),
              "n_taxa": len(taxa), "n_scored_samples": int(ev.sum()),
              "n_scored_projects": int(meta_ev.project.nunique()), "cap_per_project": args.cap,
              "folds": folds, "n_estimators": config["rf"]["n_estimators"],
              "regions": meta_ev.groupby("region").agg(samples=("srr", "count"),
                                                       projects=("project", "nunique"))
              .to_dict("index"),
              "chance_region_balanced": round(1 / len(regions), 4),
              "n_projects_one_region": int((meta_ev.groupby("project").region.nunique()
                                            == 1).sum()),
              "n_countries": int(meta_ev.iso.nunique())}
    (out / "design.json").write_text(json.dumps(design, indent=2))
    print(json.dumps(design, indent=2))

    ckpt = out / "model_checkpoint.jsonl"
    done = load_checkpoint(ckpt)
    rows, recalls = [], []
    keep_awake(True)
    try:
        latents = {}
        for seed in seeds:
            cfg = seeded(config, seed)
            for cond in args.conditions:
                key = f"{cond}|{seed}"
                if key in done:
                    print(f"[compendium] {key}: from checkpoint")
                    rows.append(done[key]["row"])
                    recalls.append(done[key]["recall"])
                    continue
                print(f"\n[compendium] {key}")
                if cond == "A":
                    Z, secs = X_ev, 0.0
                else:
                    c = {**ae, "variant": cond}
                    log = []
                    model, secs, _ = train(x_t, s_t, len(studies), c, seed, log)
                    Z = pd.DataFrame(model.encode(x_t).numpy()[ev],
                                     columns=[f"z{j}" for j in range(c["latent"])])
                    latents[key] = Z
                row, recall = evaluate(Z, meta_ev, cfg, f"{cond}/s{seed}", folds, min_projects)
                row.update({"seed": seed, "train_seconds": secs})
                recall = {"condition": cond, "seed": seed, **recall}
                append_checkpoint(ckpt, {"key": key, "row": row, "recall": recall})
                rows.append(row)
                recalls.append(recall)
                summarise(rows, out)
                pd.DataFrame(recalls).to_csv(out / "model_per_region.csv", index=False)

        # negative control: A, and M2 if its latent is at hand, one reshuffle per seed 0-1
        neg_path = out / "negative_control.csv"
        if not neg_path.exists():
            neg = []
            for seed in seeds[:2]:
                y = shuffled_regions(meta_ev, seed)
                cfg = seeded(config, seed)
                for cond in ["A", "M2"]:
                    Z = X_ev if cond == "A" else latents.get(f"M2|{seed}")
                    if Z is None:
                        continue
                    lo = leave_projects_out(Z, y, meta_ev.project.values, cfg, folds)
                    neg.append({"condition": cond, "seed": seed, "balacc": round(lo["balacc"], 4),
                                "macro_f1": round(lo["macro_f1"], 4),
                                "chance": design["chance_region_balanced"]})
                    print(f"  [negative] {neg[-1]}", flush=True)
            pd.DataFrame(neg).to_csv(neg_path, index=False)
    finally:
        keep_awake(False)
    summarise(rows, out)
    pd.DataFrame(recalls).to_csv(out / "model_per_region.csv", index=False)


if __name__ == "__main__":
    main()
