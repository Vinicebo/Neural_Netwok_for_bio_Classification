"""Methods from scDifformer (Xiao et al., NAR 2026, gkag706) on each database (round 7).

Conditions, seeds 0-4, each against the same representation without the method:
    A_rank, M0_rank, M2_rank   input in within-sample ranks                 vs A, M0, M2
    A_rankmed                  ranks after dividing by the taxon's median   vs A and A_rank
    M0_mask, M2_mask           15% of detected taxa hidden during training  vs M0, M2
    A_filter                   samples beyond 3 SD of their project's mean depth or unassigned
                               share removed from the evaluation            vs A

Baselines come from the saved runs of rounds 5 and 6 (PRIME, Compendium), so differences are
paired by seed with them. curatedMetagenomicData has none, so A, M0 and M2 run here too.

Evaluation is the one each database already has:
    prime       body site, one project at a time (ablation_unassigned.run_condition)
    compendium  world region, 10 folds by project, at most --cap samples per project
                (compendium_model.evaluate)
    curated     body site, one project at a time; input is relative abundance, not counts

The verdict rule was fixed before running (verdict.csv). A method helps if LOPO rises in >= 4 of
5 seeds with mean > 0.005, or if study control falls in >= 4 of 5 with mean < -0.005 and LOPO
does not fall by more than 0.005.

Negative control: A_rank and M2_mask, seed 0, target reassigned between projects.

Writes outputs/round7/<base>/: runs.csv, summary.csv, paired.csv, verdict.csv,
negative_control.csv, filter_removed.csv, reproduction.csv, checkpoint.jsonl.

Run from bodysite_xproject/:
    python experiments/paper_methods.py --base prime --smoke
    python experiments/paper_methods.py --base prime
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
from sklearn.metrics import balanced_accuracy_score, f1_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from data import load_dataset  # noqa: E402
from validate import audit_design, lopo  # noqa: E402
from ablation_seeds import seeded  # noqa: E402
from ablation_unassigned import (append_checkpoint, keep_awake, load_checkpoint,  # noqa: E402
                                 run_condition, unassigned_columns)
from compendium_load import no_phylum_mask  # noqa: E402
from compendium_model import MIN_PROJECTS, evaluate, leave_projects_out, shuffled_regions  # noqa: E402
from dl_extended import DEFAULT, train, transform  # noqa: E402
from exclude_low_quality import rank_config  # noqa: E402

BASE_METRICS = ["lopo_balacc", "lopo_macro_f1", "mixed_baseline", "gap", "study_control_acc"]
BETTER = {"lopo_balacc": 1, "lopo_macro_f1": 1, "gap": -1, "study_control_acc": -1}
MASK = 0.15

# representation, input, mask, filter
CONDITIONS = {"A": ("A", "raw", 0, False), "M0": ("M0", "log1p_cp10k", 0, False),
              "M2": ("M2", "log1p_cp10k", 0, False),
              "A_rank": ("A", "rank", 0, False), "M0_rank": ("M0", "rank", 0, False),
              "M2_rank": ("M2", "rank", 0, False),
              "A_rankmed": ("A", "rank_median", 0, False),
              "M0_mask": ("M0", "log1p_cp10k", MASK, False),
              "M2_mask": ("M2", "log1p_cp10k", MASK, False),
              "A_filter": ("A", "raw", 0, True)}
METHODS = ["A_rank", "A_rankmed", "M0_rank", "M2_rank", "M0_mask", "M2_mask", "A_filter"]
PAIRS = [("A_rank", "A"), ("M0_rank", "M0"), ("M2_rank", "M2"), ("A_rankmed", "A"),
         ("A_rankmed", "A_rank"), ("M0_mask", "M0"), ("M2_mask", "M2"), ("A_filter", "A")]

# latent sizes (03/11 meeting: repeat the round 5 PRIME length trend on the Compendium); M0 and M2
# at latent 32 are the baselines. Run with --conditions M0_z8 ... --subdir latent --no-negative
LATENT = {}
for _rep in ("M0", "M2"):
    for _z in (8, 16, 64):
        CONDITIONS[f"{_rep}_z{_z}"] = (_rep, "log1p_cp10k", 0, False)
        LATENT[f"{_rep}_z{_z}"] = _z
        PAIRS.append((f"{_rep}_z{_z}", _rep))


def outliers(values, projects, n_sd=3):
    """True where a value is beyond n_sd of its project's mean. An undefined or zero SD keeps
    the whole project."""
    v = pd.Series(np.asarray(values, dtype=float))
    g = v.groupby(np.asarray(projects))
    z = (v - g.transform("mean")).abs() / g.transform("std").replace(0, np.nan)
    return (z > n_sd).fillna(False).values


def outlier_mask(depth, share, projects):
    """Depth and unassigned share (None where a base has no comparable share)."""
    out = outliers(depth, projects)
    return out | outliers(share, projects) if share is not None else out


def load_prime(args, config):
    cfg = rank_config(config, "genus")
    X, meta = load_dataset(cfg)
    if args.smoke:
        rng = np.random.default_rng(0)
        _, sites = audit_design(meta, 2)
        small = meta.project.value_counts().loc[lambda c: c <= 1000].index
        keep = [p for s in sites for p in rng.permutation(
            meta[(meta.site_std == s) & meta.project.isin(small)].project.unique())[:4]]
        m = meta.project.isin(keep).values
        X, meta = X[m].reset_index(drop=True), meta[m].reset_index(drop=True)
    _, eligible = audit_design(meta, 2 if args.smoke else cfg["min_projects_per_site"])
    depth = X.sum(axis=1).values
    un = X[unassigned_columns(X.columns)].sum(axis=1).values / depth
    return X, meta, meta.site_std.isin(eligible).values, depth, un, cfg


def load_curated(args, config):
    data = Path("outputs/round7/curated")
    X = pd.DataFrame(sp.load_npz(data / "profiles.npz").toarray(),
                     columns=(data / "taxa.txt").read_text(encoding="utf-8").splitlines())
    meta = pd.read_csv(data / "meta.csv", low_memory=False)
    if args.smoke:
        rng = np.random.default_rng(0)
        _, sites = audit_design(meta, 2)
        small = meta.project.value_counts().loc[lambda c: c <= 1000].index
        keep = [p for s in sites for p in rng.permutation(
            meta[(meta.site_std == s) & meta.project.isin(small)].project.unique())[:4]]
        m = meta.project.isin(keep).values
        X, meta = X[m].reset_index(drop=True), meta[m].reset_index(drop=True)
    _, eligible = audit_design(meta, 2 if args.smoke else config["min_projects_per_site"])
    depth = meta.depth.values if "depth" in meta else np.ones(len(meta))
    return X, meta, meta.site_std.isin(eligible).values, depth, None, config


def load_compendium(args, config):
    data = Path("outputs/round6/compendium")
    counts = sp.load_npz(data / "counts.npz")
    taxa = (data / "taxa.txt").read_text(encoding="utf-8").splitlines()
    meta = pd.read_csv(data / "meta.csv", low_memory=False)
    if args.smoke:
        rng = np.random.default_rng(0)
        known = meta[meta.region != "unknown"].project.unique()
        keep = meta.project.isin(rng.choice(known, 30, replace=False)).values
        counts, meta = counts[keep], meta[keep].reset_index(drop=True)
    # the same draw as compendium_model.main
    per_region = meta[meta.region != "unknown"].groupby("region").project.nunique()
    regions = per_region[per_region >= (2 if args.smoke else MIN_PROJECTS)].index
    chosen = (meta[meta.region.isin(regions)].groupby("project", group_keys=False)
              .apply(lambda d: d.sample(min(len(d), args.cap), random_state=42),
                     include_groups=False).index)
    ev = np.zeros(len(meta), dtype=bool)
    ev[chosen] = True
    X = pd.DataFrame.sparse.from_spmatrix(counts, columns=taxa).sparse.to_dense().astype(np.float32)
    depth = meta.depth.values
    share = np.asarray(counts[:, no_phylum_mask(taxa)].sum(axis=1)).ravel() / depth
    return X, meta, ev, depth, share, config


def scorer(base, smoke, folds):
    """Returns evaluate(Z, meta, cfg, name) -> metrics dict, and the target column."""
    if base == "compendium":
        min_projects, n = (2, 3) if smoke else (MIN_PROJECTS, folds)
        return (lambda Z, m, c, name: evaluate(Z, m, c, name, n, min_projects)[0]), "region"
    return (lambda Z, m, c, name: run_condition(Z, m, c, name, [], "none")[0]), "site_std"


def saved_baselines(base):
    if base == "prime":
        a = pd.read_csv("outputs_seeds_round5/ablation_seeds.csv")
        a = a[(a["rank"] == "genus") & (a.condition == "A")].assign(cond="A")
        d = pd.read_csv("outputs_dl/round5/dl_runs.csv")
        d = d[d.config.isin(["M0_z32_ep30", "M2_z32_ep30"])]
        d = d.assign(cond=d.config.str[:2])
        return pd.concat([a, d], ignore_index=True)
    if base == "compendium":
        d = pd.read_csv("outputs/round6/compendium/model_runs.csv")
        d = d.assign(cond=d.condition.str.split("/").str[0])
        # M0 and M2 of round 6 did not reproduce (seed 0: LOPO +0.008, +0.010), so they are paired
        # with the rerun on this code; A reproduced exactly
        rerun = Path("outputs/round7/compendium/reproduce/runs.csv")
        if rerun.exists():
            d = pd.concat([d[d.cond == "A"], pd.read_csv(rerun)], ignore_index=True)
        return d
    return pd.DataFrame(columns=["cond", "seed"])


def summarise(rows, base, out):
    runs = pd.DataFrame(rows)
    runs.to_csv(out / "runs.csv", index=False)
    saved = saved_baselines(base)
    metrics = BASE_METRICS + (["country_control_acc", "region_control_acc", "lopo_country_balacc"]
                              if base == "compendium" else [])
    both = pd.concat([saved[["cond", "seed"] + [m for m in metrics if m in saved]],
                      runs[~runs.cond.isin(saved.cond.unique())]], ignore_index=True)
    summ = both.groupby("cond")[metrics].agg(["mean", "std", "count"]).round(4)
    summ.columns = [f"{m}_{s}" for m, s in summ.columns]
    summ.to_csv(out / "summary.csv")

    # did the saved baselines reproduce?
    rep = runs[runs.cond.isin(saved.cond.unique())].merge(saved, on=["cond", "seed"],
                                                          suffixes=("_now", "_saved"))
    if len(rep):
        for m in ["lopo_balacc", "study_control_acc"]:
            rep[f"{m}_diff"] = (rep[f"{m}_now"] - rep[f"{m}_saved"]).round(4)
        rep[["cond", "seed", "lopo_balacc_now", "lopo_balacc_saved", "lopo_balacc_diff",
             "study_control_acc_now", "study_control_acc_saved",
             "study_control_acc_diff"]].to_csv(out / "reproduction.csv", index=False)

    paired, verdicts = [], []
    for a, b in PAIRS:
        da, db = both[both.cond == a].set_index("seed"), both[both.cond == b].set_index("seed")
        common = sorted(set(da.index) & set(db.index))
        if len(common) < 2:
            continue
        res = {}
        for m in metrics:
            d = (da.loc[common, m] - db.loc[common, m]).astype(float)
            sign = BETTER.get(m)
            res[m] = {"mean": d.mean(), "better": int((np.sign(d) == sign).sum()) if sign else None}
            paired.append({"comparison": f"{a}_minus_{b}", "metric": m, "n_seeds": len(common),
                           "mean": round(d.mean(), 4), "sd": round(d.std(ddof=1), 4),
                           "n_seeds_better": res[m]["better"],
                           "paired_t_p": round(float(ttest_rel(da.loc[common, m].astype(float),
                                                               db.loc[common, m].astype(float)).pvalue), 4)})
        lo, st = res["lopo_balacc"], res["study_control_acc"]
        need = len(common) - 1
        if lo["better"] >= need and lo["mean"] > 0.005:
            verdict = "helps: LOPO"
        elif st["better"] >= need and st["mean"] < -0.005 and lo["mean"] >= -0.005:
            verdict = "helps: study control"
        elif len(common) - lo["better"] >= need and lo["mean"] < -0.005:
            verdict = "worse: LOPO"
        else:
            verdict = "no clear effect"
        verdicts.append({"comparison": f"{a}_minus_{b}", "n_seeds": len(common),
                         "lopo_mean": round(lo["mean"], 4), "lopo_seeds_better": lo["better"],
                         "study_mean": round(st["mean"], 4), "study_seeds_better": st["better"],
                         "verdict": verdict})
    pd.DataFrame(paired).to_csv(out / "paired.csv", index=False)
    pd.DataFrame(verdicts).to_csv(out / "verdict.csv", index=False)
    if verdicts:
        print(pd.DataFrame(verdicts).to_string(index=False), flush=True)


def negative_lopo(Z, meta, target, cfg, base, folds, seed):
    y = shuffled_regions(meta.rename(columns={target: "region"}), seed)
    if base == "compendium":
        lo = leave_projects_out(Z, y, meta.project.values, cfg, folds)
        return lo["balacc"], lo["macro_f1"]
    lo = lopo(Z, y, meta.project.values, cfg)
    return lo["pooled_balanced_accuracy"], lo["pooled_macro_f1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, choices=["prime", "compendium", "curated"])
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--conditions", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--cap", type=int, default=200)
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--no-negative", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="few projects, 1 seed, 3 epochs, 20 trees")
    ap.add_argument("--subdir", default=None, help="write under this folder, for a partial rerun")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)

    out = Path("outputs/round7") / args.base
    out = out / "smoke" if args.smoke else out
    out = out / args.subdir if args.subdir else out
    # summarise() rewrites out/runs.csv, and saved_baselines() reads the Compendium M0/M2 baseline
    # from compendium/reproduce/runs.csv: a run there would overwrite the baseline, then compare
    # itself with itself (audit 12/12/2026).
    if out.resolve() == Path("outputs/round7/compendium/reproduce").resolve():
        sys.exit("[r7] refusing --subdir reproduce on the Compendium: it holds the saved M0/M2 "
                 "baseline. Use another --subdir, e.g. reproduce_check.")
    out.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(open(args.config))
    if config.get("max_unassigned_fraction") is not None:
        raise SystemExit("round 7 runs on the pipeline default (max_unassigned_fraction: null)")
    ae = dict(DEFAULT)
    seeds = args.seeds
    if args.smoke:
        ae["epochs"], seeds = 3, seeds[:1]
        config["rf"] = {**config["rf"], "n_estimators": 20}
    conditions = args.conditions or ((["A", "M0", "M2"] if args.base == "curated" else []) + METHODS)
    folds = 3 if args.smoke else args.folds

    loader = {"prime": load_prime, "compendium": load_compendium, "curated": load_curated}[args.base]
    X, meta, ev, depth, share, cfg = loader(args, config)
    score, target = scorer(args.base, args.smoke, folds)
    studies = {p: i for i, p in enumerate(sorted(meta.project.unique()))}
    s_t = torch.tensor(meta.project.map(studies).values, dtype=torch.long)
    torch.set_num_threads(psutil.cpu_count(logical=False) or 4)
    meta_ev = meta[ev].reset_index(drop=True)
    print(f"[r7] {args.base}: pre-training {len(X)} samples x {X.shape[1]} taxa, {len(studies)} "
          f"projects; scoring {int(ev.sum())} samples, {meta_ev.project.nunique()} projects",
          flush=True)

    drop = outlier_mask(depth, share, meta.project.values)
    removed = meta[ev & drop].groupby("project").size().rename("removed").to_frame()
    removed["scored"] = meta[ev].groupby("project").size()
    removed.reset_index().sort_values("removed", ascending=False).to_csv(out / "filter_removed.csv",
                                                                         index=False)
    print(f"[r7] filter removes {int((ev & drop).sum())} of {int(ev.sum())} scored samples, in "
          f"{len(removed)} projects", flush=True)

    inputs = {}

    def model_input(kind):
        if kind not in inputs:
            t0 = time.time()
            inputs[kind] = transform(X, kind)
            print(f"[r7] input {kind}: {time.time() - t0:.0f}s", flush=True)
        return inputs[kind]

    def representation(name, seed):
        """Scored features and the seconds spent training."""
        rep, kind, mask, _ = CONDITIONS[name]
        if rep == "A":
            v = X.values[ev] if kind == "raw" else model_input(kind)[ev]
            return pd.DataFrame(v, columns=X.columns).astype(np.float32), 0.0
        c = {**ae, "variant": rep, "transform": kind, "mask": mask,
             "latent": LATENT.get(name, ae["latent"])}
        x_t = torch.from_numpy(model_input(kind))
        model, secs, _ = train(x_t, s_t, len(studies), c, seed, [], verbose=False)
        return pd.DataFrame(model.encode(x_t).numpy()[ev],
                            columns=[f"z{j}" for j in range(c["latent"])]), secs

    ckpt = out / "checkpoint.jsonl"
    done = load_checkpoint(ckpt)
    rows = []
    keep_awake(True)
    try:
        for seed in seeds:
            c_seed = seeded(cfg, seed)
            for name in conditions:
                key = f"{name}|{seed}"
                if key in done:
                    print(f"[r7] {key}: from checkpoint")
                    rows.append(done[key]["row"])
                    continue
                print(f"\n[r7] {key}", flush=True)
                t0 = time.time()
                Z, secs = representation(name, seed)
                m_ev = meta_ev
                if CONDITIONS[name][3]:
                    k = ~drop[ev]
                    Z, m_ev = Z[k].reset_index(drop=True), meta_ev[k].reset_index(drop=True)
                row = score(Z, m_ev, c_seed, f"{name}/s{seed}")
                row.update({"cond": name, "seed": seed, "n_scored": len(m_ev),
                            "train_seconds": secs, "total_seconds": round(time.time() - t0, 1)})
                row = {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}
                append_checkpoint(ckpt, {"key": key, "row": row})
                rows.append(row)
                summarise(rows, args.base, out)

        neg_path = out / "negative_control.csv"
        if not args.no_negative and not neg_path.exists():
            neg = []
            for name in ["A_rank", "M2_mask"]:
                Z, _ = representation(name, 0)
                ba, f1 = negative_lopo(Z, meta_ev, target, seeded(cfg, 0), args.base, folds, 0)
                neg.append({"condition": name, "seed": 0, "balacc": round(ba, 4),
                            "macro_f1": round(f1, 4),
                            "chance": round(1 / meta_ev[target].nunique(), 4)})
                print(f"  [negative] {neg[-1]}", flush=True)
            pd.DataFrame(neg).to_csv(neg_path, index=False)
    finally:
        keep_awake(False)
    summarise(rows, args.base, out)
    (out / "design.json").write_text(json.dumps({
        "base": args.base, "n_pretrain": len(X), "n_taxa": X.shape[1], "n_scored": int(ev.sum()),
        "n_scored_projects": int(meta_ev.project.nunique()), "seeds": seeds,
        "n_filter_removed": int((ev & drop).sum()), "mask": MASK}, indent=2))


if __name__ == "__main__":
    main()
