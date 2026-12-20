"""Per-class metrics on the Compendium and curatedMetagenomicData (03/11 action item; phase 0 did PRIME).

Reruns A (raw input + forest), M0 and M2 (autoencoder latent 32 + forest) with the round 7 setup
and keeps every prediction, so precision, recall and F1 per class, micro/macro F1 and intervals over
studies come from the saved files. Only the held-out evaluation is run (no mixed baseline or study
control: those are already in the round 6/7 files and do not depend on per-class metrics).

    compendium   target world region; 10 GroupKFold folds by project, at most 200 samples per
                 project (compendium_model.leave_projects_out); scored projects >= 25 samples
    curated      target body site; leave one project out (eval_tools.lopo_predictions, the same
                 loop as validate.lopo); input relative abundance

Fixed before running:
  * Reproduction: balanced accuracy and macro-F1 from the predictions must match the saved runs
    (A within 0.0005, M0/M2 within 0.005, per seed). Compendium: A from
    outputs/round6/compendium/model_runs.csv, M0/M2 from outputs/round7/compendium/reproduce/runs.csv;
    curated: outputs/round7/curated/runs.csv. A mismatch is reported before anything else.
  * A per-class difference between two models counts only if, paired by seed, the mean recall (or
    precision) difference is above 0.05 in absolute value with the same sign in 5 of 5 seeds.
    Anything else is reported as within noise.
  * Question carried over from PRIME: do M0/M2 shift errors between classes (some up, some down)
    rather than reduce them?
  * Latent 8 follow-up (Compendium; conditions M0_z8, M2_z8; reproduction against
    outputs/round7/compendium/latent/runs.csv, within 0.005): latent 8 "reduces errors" in a class
    if recall rises by > 0.05 in 5 of 5 seeds without precision falling by > 0.05 in 5 of 5, against
    the same model at latent 32 and against A.

Writes outputs/per_class/<base>/: predictions/<cond>_s<seed>.csv, checkpoint.jsonl, runs.csv
(one row per condition and seed, with per-class columns), reproduction.csv, summary.csv,
per_class.csv, paired_class.csv, paired.csv (bootstrap over studies), confusion_<cond>.csv.

Run from bodysite_xproject/:
    python experiments/per_class_metrics.py --base compendium --smoke
    python experiments/per_class_metrics.py --base compendium --config config_lowmem.yaml
    python experiments/per_class_metrics.py --base curated --config config_lowmem.yaml
    python experiments/per_class_metrics.py --base curated --summarise-only
    python experiments/per_class_metrics.py --base compendium --config config_lowmem.yaml         --conditions M0_z8 M2_z8
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch
import yaml
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from validate import _rf  # noqa: E402
from ablation_seeds import seeded  # noqa: E402
from ablation_unassigned import append_checkpoint, keep_awake, load_checkpoint  # noqa: E402
from dl_extended import DEFAULT, train, transform  # noqa: E402
from eval_tools import lopo_predictions, metrics, paired  # noqa: E402
from paper_methods import load_compendium, load_curated  # noqa: E402

CONDS = ["A", "M0", "M2"]
# latent 8 follow-up (Compendium): M0/M2 with latent 8, paired against A and against latent 32
LATENT = {"M0_z8": 8, "M2_z8": 8}
ALL = CONDS + list(LATENT)
PAIRS = [("M0", "A"), ("M2", "A"), ("M2", "M0"),
         ("M0_z8", "A"), ("M2_z8", "A"), ("M0_z8", "M0"), ("M2_z8", "M2"), ("M2_z8", "M0_z8")]
TARGET = {"compendium": "region", "curated": "site_std"}
MIN_DIFF = 0.05


def group_kfold_predictions(Z, meta, config, n_folds):
    """compendium_model.leave_projects_out, keeping the predictions of scored projects."""
    Xv, y, groups = np.asarray(Z), meta.region.values, meta.project.values
    pred = np.empty(len(y), dtype=object)
    for tr, te in GroupKFold(n_splits=n_folds).split(Xv, y, groups):
        pred[te] = _rf(config).fit(Xv[tr], y[tr]).predict(Xv[te])
    sizes = pd.Series(groups).value_counts()
    scored = np.isin(groups, sizes[sizes >= config.get("min_test_samples", 25)].index)
    return pd.DataFrame({"sample_id": meta.sample_id.values[scored], "project": groups[scored],
                         "site_true": y[scored], "site_pred": pred[scored].astype(str)})


def saved_runs(base):
    if base == "compendium":
        a = pd.read_csv("outputs/round6/compendium/model_runs.csv")
        a = a.assign(cond=a.condition.str.split("/").str[0])
        a = a[a.cond == "A"]
        r = pd.read_csv("outputs/round7/compendium/reproduce/runs.csv")
        z = pd.read_csv("outputs/round7/compendium/latent/runs.csv")
        z = z[z.cond.isin(list(LATENT))]
        return pd.concat([a, r, z], ignore_index=True)[["cond", "seed", "lopo_balacc",
                                                        "lopo_macro_f1"]]
    r = pd.read_csv("outputs/round7/curated/runs.csv")
    return r[r.cond.isin(CONDS)][["cond", "seed", "lopo_balacc", "lopo_macro_f1"]]


def pred_path(out, cond, seed):
    return out / "predictions" / f"{cond}_s{seed}.csv"


def summarise(out, base, seeds):
    done = load_checkpoint(out / "checkpoint.jsonl")
    runs = pd.DataFrame([v["row"] for v in done.values()]).sort_values(["cond", "seed"])
    runs = runs.drop(columns=[c for c in runs if c == "balacc4"])
    runs.to_csv(out / "runs.csv", index=False)

    saved = saved_runs(base)
    rep = runs[["cond", "seed", "balacc6", "macro_f1"]].merge(saved, on=["cond", "seed"], how="left")
    rep["balacc_diff"] = (rep.balacc6 - rep.lopo_balacc).round(4)
    rep["macro_f1_diff"] = (rep.macro_f1 - rep.lopo_macro_f1).round(4)
    tol = np.where(rep.cond == "A", 0.0005, 0.005)
    rep["reproduces"] = (rep.balacc_diff.abs() <= tol) & (rep.macro_f1_diff.abs() <= tol)
    rep.to_csv(out / "reproduction.csv", index=False)

    num = [c for c in runs if c not in ("cond", "seed", "n_scored", "n_projects", "seconds")]
    summ = runs.groupby("cond")[num].agg(["mean", "std"]).round(4)
    summ.columns = [f"{m}_{s}" for m, s in summ.columns]
    summ.insert(0, "n_seeds", runs.groupby("cond").size())
    summ.to_csv(out / "summary.csv")

    classes = sorted(c[len("recall_"):] for c in runs if c.startswith("recall_"))
    preds = {c: [pd.read_csv(pred_path(out, c, s)) for s in seeds if pred_path(out, c, s).exists()]
             for c in ALL}
    pc = []
    for cond in ALL:
        r = runs[runs.cond == cond]
        if r.empty:
            continue
        support = preds[cond][0].site_true.value_counts()
        n_studies = preds[cond][0].groupby("site_true").project.nunique()
        for k in classes:
            pc.append({"cond": cond, "class": k, "n_samples": int(support.get(k, 0)),
                       "n_studies": int(n_studies.get(k, 0)),
                       **{f"{m}_mean": round(r[f"{m}_{k}"].mean(), 4)
                          for m in ("precision", "recall", "f1")},
                       "recall_sd": round(r[f"recall_{k}"].std(), 4)})
        # pooled confusion over seeds, rows = true class, normalised per row
        allp = pd.concat(preds[cond])
        cm = pd.crosstab(allp.site_true, allp.site_pred).reindex(index=classes, columns=classes,
                                                                 fill_value=0)
        cm.div(cm.sum(axis=1), axis=0).round(3).to_csv(out / f"confusion_{cond}.csv")
    pd.DataFrame(pc).to_csv(out / "per_class.csv", index=False)

    pcl, pr = [], []
    for a, b in PAIRS:
        ra, rb = runs[runs.cond == a].set_index("seed"), runs[runs.cond == b].set_index("seed")
        common = sorted(set(ra.index) & set(rb.index))
        if not common:
            continue
        for k in classes:
            for m in ("recall", "precision", "f1"):
                d = ra.loc[common, f"{m}_{k}"] - rb.loc[common, f"{m}_{k}"]
                same = max((d > 0).sum(), (d < 0).sum())
                pcl.append({"comparison": f"{a}_minus_{b}", "class": k, "metric": m,
                            "n_seeds": len(common), "mean": round(d.mean(), 4),
                            "n_higher": int((d > 0).sum()),
                            "real": bool(abs(d.mean()) > MIN_DIFF and same == len(common) == 5)})
        p = paired([pd.read_csv(pred_path(out, a, s)) for s in common],
                   [pd.read_csv(pred_path(out, b, s)) for s in common])
        pr.append({"comparison": f"{a}_minus_{b}", "n_seeds": len(common),
                   "n_studies": p["n_studies"], "balacc_diff": p["balacc6"]["diff"],
                   "ci_low": p["balacc6"]["ci_low"], "ci_high": p["balacc6"]["ci_high"],
                   **{f"studies_{k}": v for k, v in p["per_study"].items()}})
    pd.DataFrame(pcl).to_csv(out / "paired_class.csv", index=False)
    pd.DataFrame(pr).to_csv(out / "paired.csv", index=False)
    print(rep.to_string(index=False))
    print(pd.DataFrame(pr).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, choices=["compendium", "curated"])
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--conditions", nargs="+", default=CONDS, choices=ALL)
    ap.add_argument("--cap", type=int, default=200)
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--smoke", action="store_true", help="few projects, 1 seed, 3 epochs, 20 trees")
    ap.add_argument("--summarise-only", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)

    out = Path("outputs/per_class") / args.base
    out = out / "smoke" if args.smoke else out
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    seeds = args.seeds[:1] if args.smoke else args.seeds
    if args.summarise_only:
        summarise(out, args.base, seeds)
        return

    config = yaml.safe_load(open(args.config))
    ae = dict(DEFAULT)
    if args.smoke:
        ae["epochs"] = 3
        config["rf"] = {**config["rf"], "n_estimators": 20}
    folds = 3 if args.smoke else args.folds
    loader = load_compendium if args.base == "compendium" else load_curated
    X, meta, ev, _, _, cfg = loader(args, config)
    if "sample_id" not in meta:
        meta = meta.assign(sample_id=meta["sample"] if "sample" in meta else meta.index.astype(str))
    studies = {p: i for i, p in enumerate(sorted(meta.project.unique()))}
    s_t = torch.tensor(meta.project.map(studies).values, dtype=torch.long)
    torch.set_num_threads(psutil.cpu_count(logical=False) or 4)
    meta_ev = meta[ev].reset_index(drop=True)
    print(f"[pc] {args.base}: pre-training {len(X)} samples x {X.shape[1]} taxa; scoring "
          f"{int(ev.sum())} samples, {meta_ev.project.nunique()} projects, "
          f"{meta_ev[TARGET[args.base]].nunique()} classes", flush=True)

    x_t = None
    ckpt = out / "checkpoint.jsonl"
    done = load_checkpoint(ckpt)
    keep_awake(True)
    try:
        for seed in seeds:
            c_seed = seeded(cfg, seed)
            for cond in args.conditions:
                key = f"{cond}|{seed}"
                if key in done:
                    continue
                t0 = time.time()
                if cond == "A":
                    Z = pd.DataFrame(X.values[ev], columns=X.columns).astype(np.float32)
                else:
                    if x_t is None:
                        x_t = torch.from_numpy(transform(X, "log1p_cp10k"))
                    c = {**ae, "variant": cond.split("_")[0], "transform": "log1p_cp10k",
                         "mask": 0, "latent": LATENT.get(cond, ae["latent"])}
                    model, _, _ = train(x_t, s_t, len(studies), c, seed, [], verbose=False)
                    Z = pd.DataFrame(model.encode(x_t).numpy()[ev],
                                     columns=[f"z{j}" for j in range(c["latent"])])
                if args.base == "compendium":
                    pred = group_kfold_predictions(Z, meta_ev, c_seed, folds)
                else:
                    pred = lopo_predictions(Z, meta_ev, c_seed)[1]
                pred.to_csv(pred_path(out, cond, seed), index=False)
                row = {"cond": cond, "seed": seed, **metrics(pred),
                       "seconds": round(time.time() - t0, 1)}
                row = {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}
                append_checkpoint(ckpt, {"key": key, "row": row})
                print(f"[pc] {key}: balacc {row['balacc6']:.4f} macro-F1 {row['macro_f1']:.4f} "
                      f"({row['seconds']:.0f}s)", flush=True)
                del Z
    finally:
        keep_awake(False)
    (out / "design.json").write_text(json.dumps({
        "base": args.base, "n_pretrain": len(X), "n_taxa": X.shape[1], "n_scored": int(ev.sum()),
        "n_scored_projects": int(meta_ev.project.nunique()), "seeds": seeds,
        "conditions": args.conditions, "config": args.config}, indent=2))
    summarise(out, args.base, seeds)


if __name__ == "__main__":
    main()
