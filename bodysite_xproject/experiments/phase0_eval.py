"""Phase 0 of audit_and_methods.md: predictions, study-level uncertainty, and the screening proxy.

PRIME, genus, pipeline default. Two jobs, run in one pass so each autoencoder trains once per seed:

1. LOPO with per-sample predictions for A (raw genus), M0 and M2, seeds 0-4. Gives the metrics Gail
   asked for (precision, recall, micro/macro F1), the 4-class balanced accuracy, bootstrap intervals
   over held-out studies and paired comparisons. Each LOPO number must equal the saved one
   (outputs_seeds_round5/ablation_seeds.csv, outputs_dl/round5/dl_runs.csv) to 0.0001.

2. The screening proxy (eval_tools.proxy_predictions: 10 fixed folds by study) on 13 conditions whose
   LOPO is already saved, seeds 0-2: A, B, A_rank, A_rankmed, A_filter, M0, M2, M0_rank, M2_rank,
   M0_mask, M2_mask, M2 latent 16, M2 latent 64.

Acceptance rule for the proxy, fixed before running (proxy_validation.json). Means over seeds 0-2:
    (a) Pearson r between proxy and LOPO balanced accuracy over the 13 conditions >= 0.8, and
    (b) for every pair whose LOPO mean difference is beyond 0.005 in size, the proxy difference has
        the same sign, with at most one exception.
If it fails, phase 1 is screened with LOPO itself.

Writes outputs/phase0/: predictions/<cond>_<eval>_s<seed>.csv.gz, checkpoint.jsonl, runs.csv,
metrics_by_class.csv, bootstrap.csv, paired.csv, reproduction.csv, proxy_validation.csv,
proxy_validation.json, run.log.

Run from bodysite_xproject/:
    python experiments/phase0_eval.py --smoke
    python experiments/phase0_eval.py
    python experiments/phase0_eval.py --summarise-only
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from validate import lopo  # noqa: E402
from ablation_seeds import seeded  # noqa: E402
from ablation_unassigned import (append_checkpoint, keep_awake, load_checkpoint,  # noqa: E402
                                 unassigned_columns)
from dl_extended import DEFAULT, train, transform  # noqa: E402
from eval_tools import (bootstrap, lopo_predictions, metrics, paired, proxy_folds,  # noqa: E402
                        proxy_predictions)
from paper_methods import MASK, load_prime, outlier_mask  # noqa: E402

# name: representation, input, mask, evaluation filter, latent, drop unassigned columns
CONDITIONS = {
    "A": ("A", "raw", 0, False, None, False),
    "B": ("A", "raw", 0, False, None, True),
    "A_rank": ("A", "rank", 0, False, None, False),
    "A_rankmed": ("A", "rank_median", 0, False, None, False),
    "A_filter": ("A", "raw", 0, True, None, False),
    "M0": ("M0", "log1p_cp10k", 0, False, 32, False),
    "M2": ("M2", "log1p_cp10k", 0, False, 32, False),
    "M0_rank": ("M0", "rank", 0, False, 32, False),
    "M2_rank": ("M2", "rank", 0, False, 32, False),
    "M0_mask": ("M0", "log1p_cp10k", MASK, False, 32, False),
    "M2_mask": ("M2", "log1p_cp10k", MASK, False, 32, False),
    "M2_z16": ("M2", "log1p_cp10k", 0, False, 16, False),
    "M2_z64": ("M2", "log1p_cp10k", 0, False, 64, False),
}
LOPO_CONDS = ["A", "M0", "M2"]
PAIRS = [("B", "A"), ("A_rank", "A"), ("A_rankmed", "A"), ("A_rankmed", "A_rank"),
         ("A_filter", "A"), ("M2", "M0"), ("M0_rank", "M0"), ("M2_rank", "M2"),
         ("M0_mask", "M0"), ("M2_mask", "M2"), ("M2_z16", "M2"), ("M2_z64", "M2"),
         ("M0", "A"), ("M2", "A")]
OUT = Path("outputs/phase0")


def saved_lopo():
    """LOPO balanced accuracy already on disk, per condition and seed."""
    a = pd.read_csv("outputs_seeds_round5/ablation_seeds.csv")
    a = a[(a["rank"] == "genus") & a.condition.isin(["A", "B"])]
    rows = [(r.condition, r.seed, r.lopo_balacc) for r in a.itertuples()]
    d = pd.read_csv("outputs_dl/round5/dl_runs.csv")
    names = {"M0_z32_ep30": "M0", "M2_z32_ep30": "M2", "M2_z16_ep30": "M2_z16",
             "M2_z64_ep30": "M2_z64"}
    rows += [(names[r.config], r.seed, r.lopo_balacc) for r in d.itertuples() if r.config in names]
    r7 = pd.read_csv("outputs/round7/prime/runs.csv")
    rows += [(r.cond, r.seed, r.lopo_balacc) for r in r7.itertuples()]
    return pd.DataFrame(rows, columns=["cond", "seed", "lopo_saved"])


def pred_path(cond, ev, seed):
    return OUT / "predictions" / f"{cond}_{ev}_s{seed}.csv.gz"


def summarise(seeds_lopo, seeds_proxy):
    done = load_checkpoint(OUT / "checkpoint.jsonl")
    runs = pd.DataFrame([r["row"] for r in done.values()])
    if runs.empty:
        return
    runs = runs.sort_values(["eval", "cond", "seed"])
    runs.to_csv(OUT / "runs.csv", index=False)
    preds = {k: pd.read_csv(pred_path(*k)) for k in
             runs[["cond", "eval", "seed"]].itertuples(index=False, name=None)
             if pred_path(*k).exists()}

    # per-class metrics, mean and SD over seeds (LOPO)
    lo = runs[runs["eval"] == "lopo"]
    if not lo.empty:
        num = [c for c in lo.columns if c.split("_")[0] in
               ("balacc6", "balacc4", "macro", "micro", "precision", "recall", "f1")]
        s = lo.groupby("cond")[num].agg(["mean", "std"]).round(4)
        s.columns = [f"{m}_{k}" for m, k in s.columns]
        s.insert(0, "n_seeds", lo.groupby("cond").seed.nunique())
        s.to_csv(OUT / "metrics_by_class.csv")

        boots, pairs = [], []
        arms = {c: [preds[(c, "lopo", sd)] for sd in sorted(lo[lo.cond == c].seed)
                    if (c, "lopo", sd) in preds] for c in LOPO_CONDS}
        for c, p in arms.items():
            if p:
                b = bootstrap(p)
                boots.append({"cond": c, "n_seeds": len(p), **{f"{m}_{k}": v for m in b
                                                                 for k, v in b[m].items()}})
        pd.DataFrame(boots).to_csv(OUT / "bootstrap.csv", index=False)
        for a, b in [("M0", "A"), ("M2", "A"), ("M2", "M0")]:
            common = sorted(set(lo[lo.cond == a].seed) & set(lo[lo.cond == b].seed))
            if not common:
                continue
            r = paired([preds[(a, "lopo", sd)] for sd in common],
                       [preds[(b, "lopo", sd)] for sd in common])
            pairs.append({"comparison": f"{a}_minus_{b}", "n_seeds": len(common),
                          "n_studies": r["n_studies"],
                          **{f"{m}_{k}": v for m in ("balacc6", "balacc4") for k, v in r[m].items()},
                          **{f"per_study_{k}": v for k, v in r["per_study"].items()}})
        pd.DataFrame(pairs).to_csv(OUT / "paired.csv", index=False)

        rep = lo[["cond", "seed", "balacc6"]].merge(saved_lopo(), on=["cond", "seed"], how="left")
        rep["difference"] = (rep.balacc6 - rep.lopo_saved).round(4)
        rep["reproduces"] = rep.difference.abs() <= 0.0001
        rep.to_csv(OUT / "reproduction.csv", index=False)

    # proxy against saved LOPO, seeds 0-2
    px = runs[(runs["eval"] == "proxy") & runs.seed.isin(seeds_proxy)]
    if px.empty:
        return
    sv = saved_lopo()
    sv = sv[sv.seed.isin(seeds_proxy)]
    m = px.groupby("cond").agg(proxy=("balacc6", "mean"), n_proxy=("seed", "nunique")).join(
        sv.groupby("cond").agg(lopo=("lopo_saved", "mean"), n_lopo=("seed", "nunique")))
    m = m[(m.n_proxy == len(seeds_proxy)) & (m.n_lopo == len(seeds_proxy))]
    rows = []
    for a, b in PAIRS:
        if a in m.index and b in m.index:
            dl, dp = m.lopo[a] - m.lopo[b], m.proxy[a] - m.proxy[b]
            rows.append({"pair": f"{a}_minus_{b}", "lopo_diff": round(dl, 4),
                         "proxy_diff": round(dp, 4), "counts": abs(dl) > 0.005,
                         "same_sign": bool(np.sign(dl) == np.sign(dp))})
    pr = pd.DataFrame(rows)
    out = m.round(4).reset_index()
    out.to_csv(OUT / "proxy_validation.csv", index=False)
    pr.to_csv(OUT / "proxy_validation_pairs.csv", index=False)
    complete = len(m) == len(CONDITIONS)
    r = float(np.corrcoef(m.proxy, m.lopo)[0, 1]) if len(m) > 2 else float("nan")
    big = pr[pr.counts] if not pr.empty else pr
    wrong = int((~big.same_sign).sum()) if not big.empty else 0
    verdict = {"conditions_compared": int(len(m)), "complete": complete,
               "seeds": seeds_proxy, "pearson_r": round(r, 4), "rule_a_r_ge_0.8": r >= 0.8,
               "pairs_beyond_0.005": int(len(big)), "sign_disagreements": wrong,
               "rule_b_at_most_one": wrong <= 1,
               "accepted": bool(complete and r >= 0.8 and wrong <= 1)}
    (OUT / "proxy_validation.json").write_text(json.dumps(verdict, indent=2))
    print(out.to_string(index=False))
    print(pr.to_string(index=False))
    print(json.dumps(verdict, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--seeds-lopo", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--seeds-proxy", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--smoke", action="store_true", help="few projects, 3 epochs, 20 trees, seed 0")
    ap.add_argument("--summarise-only", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    global OUT
    if args.smoke:
        OUT = OUT / "smoke"
        args.seeds_lopo, args.seeds_proxy = [0], [0]
    (OUT / "predictions").mkdir(parents=True, exist_ok=True)
    if args.summarise_only:
        summarise(args.seeds_lopo, args.seeds_proxy)
        return

    config = yaml.safe_load(open(args.config))
    if config.get("max_unassigned_fraction") is not None:
        raise SystemExit("phase 0 runs on the pipeline default (max_unassigned_fraction: null)")
    ae = dict(DEFAULT)
    if args.smoke:
        ae["epochs"] = 3
        config["rf"] = {**config["rf"], "n_estimators": 20}
    X, meta, ev, depth, share, cfg = load_prime(argparse.Namespace(smoke=args.smoke), config)
    meta_ev = meta[ev].reset_index(drop=True)
    fold = proxy_folds(meta_ev, cfg)
    drop = outlier_mask(depth, share, meta.project.values)[ev]
    un_cols = set(unassigned_columns(X.columns))
    studies = {p: i for i, p in enumerate(sorted(meta.project.unique()))}
    s_t = torch.tensor(meta.project.map(studies).values, dtype=torch.long)
    torch.set_num_threads(psutil.cpu_count(logical=False) or 4)
    pd.Series(fold, name="fold").rename_axis("project").to_csv(OUT / "proxy_folds.csv")
    print(f"[p0] scoring {len(meta_ev)} samples, {meta_ev.project.nunique()} projects; proxy "
          f"folds hold {pd.Series(fold).value_counts().sort_index().tolist()} projects", flush=True)

    if args.smoke:
        # the helper must reproduce validate.lopo exactly
        Z = pd.DataFrame(X.values[ev], columns=X.columns)
        ref = lopo(Z, meta_ev.site_std.values, meta_ev.project.values, seeded(cfg, 0))
        mine, _ = lopo_predictions(Z, meta_ev, seeded(cfg, 0))
        same = all(abs(ref[k] - mine[k]) < 1e-12 for k in
                   ("pooled_balanced_accuracy", "pooled_macro_f1")) and \
            ref["n_held_out_projects"] == mine["n_held_out_projects"]
        print(f"[p0] lopo_predictions reproduces validate.lopo: {same} "
              f"({ref['pooled_balanced_accuracy']:.6f} vs {mine['pooled_balanced_accuracy']:.6f})")
        if not same:
            raise SystemExit("lopo_predictions does not reproduce validate.lopo")

    inputs = {}

    def model_input(kind):
        if kind not in inputs:
            t0 = time.time()
            inputs[kind] = transform(X, kind)
            print(f"[p0] input {kind}: {time.time() - t0:.0f}s", flush=True)
        return inputs[kind]

    def representation(name, seed):
        rep, kind, mask, _, latent, drop_un = CONDITIONS[name]
        if rep == "A":
            cols = [c for c in X.columns if not (drop_un and c in un_cols)]
            if kind == "raw":
                v = X[cols].values[ev]
            else:
                v = model_input(kind)[ev]
            return pd.DataFrame(v, columns=cols).astype(np.float32), 0.0
        c = {**ae, "variant": rep, "transform": kind, "mask": mask, "latent": latent}
        x_t = torch.from_numpy(model_input(kind))
        model, secs, _ = train(x_t, s_t, len(studies), c, seed, [], verbose=False)
        return pd.DataFrame(model.encode(x_t).numpy()[ev],
                            columns=[f"z{j}" for j in range(latent)]), secs

    ckpt = OUT / "checkpoint.jsonl"
    done = load_checkpoint(ckpt)
    seeds = sorted(set(args.seeds_lopo) | set(args.seeds_proxy))
    keep_awake(True)
    try:
        for seed in seeds:
            c_seed = seeded(cfg, seed)
            for name in CONDITIONS:
                evals = (["lopo"] if name in LOPO_CONDS and seed in args.seeds_lopo else []) + \
                        (["proxy"] if seed in args.seeds_proxy else [])
                evals = [e for e in evals if f"{name}|{e}|{seed}" not in done]
                if not evals:
                    continue
                t0 = time.time()
                Z, secs = representation(name, seed)
                m_ev = meta_ev
                if CONDITIONS[name][3]:
                    k = ~drop
                    Z, m_ev = Z[k].reset_index(drop=True), meta_ev[k].reset_index(drop=True)
                for e in evals:
                    t1 = time.time()
                    if e == "lopo":
                        _, pred = lopo_predictions(Z, m_ev, c_seed)
                    else:
                        pred = proxy_predictions(Z, m_ev, c_seed, fold)
                    pred.to_csv(pred_path(name, e, seed), index=False)
                    row = {"cond": name, "eval": e, "seed": seed, "n_features": Z.shape[1],
                           **metrics(pred), "train_seconds": secs,
                           "eval_seconds": round(time.time() - t1, 1)}
                    append_checkpoint(ckpt, {"key": f"{name}|{e}|{seed}", "row": row})
                    print(f"[p0] {name} {e} s{seed}: balacc6 {row['balacc6']:.4f} balacc4 "
                          f"{row['balacc4']:.4f} ({time.time() - t0:.0f}s)", flush=True)
    finally:
        keep_awake(False)
    summarise(args.seeds_lopo, args.seeds_proxy)


if __name__ == "__main__":
    main()
