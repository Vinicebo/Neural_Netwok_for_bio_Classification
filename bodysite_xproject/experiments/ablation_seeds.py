"""Error bars for the ablation: condition A (every feature) vs B (no ';__' columns) over
several random seeds.

The published deltas (LOPO +0.006 for B over A) come from one run with seed 42. Here both
conditions are rerun with seeds 0-4:
  * LOPO: the partition is fixed (one study at a time), so only the random-forest seed varies.
  * mixed 5-fold and study control: the seed sets both the forest and the fold partition
    (validate.py reads config["rf"]["random_state"] and config["random_state"]; both are set).
The same seed is used for A and B, so B - A is a paired difference.

Outputs (<out-dir>, default outputs_seeds/):
  ablation_seeds.csv          one row per (rank, seed, condition), plus B_minus_A rows
  ablation_seeds_summary.csv  mean / sd / min / max per metric, and for B - A also the number
                              of seeds where B is better and a paired t-test (n is small)
The seed-42 run already on disk (outputs_ablation*/) is added as a reference row, outside
the mean.

Run from bodysite_xproject/:
    python experiments/ablation_seeds.py --config config.yaml --rank phylum --seeds 0 1 2 3 4
    python experiments/ablation_seeds.py --config config.yaml --rank genus --seeds 0 1 2
"""
import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import ttest_rel

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from data import load_dataset  # noqa: E402
from validate import audit_design  # noqa: E402
from ablation_unassigned import (append_checkpoint, condition_signature,  # noqa: E402
                                 keep_awake, load_checkpoint, run_condition,
                                 unassigned_columns)
from exclude_low_quality import MIN_ROWS, merge_csv, rank_config  # noqa: E402

METRICS = ["lopo_balacc", "lopo_macro_f1", "mixed_baseline", "gap", "study_control_acc"]
# sign of the wanted change for "B better than A"; the mixed baseline has no wanted direction
# (it is an upper bound that leaks the study), so it gets no count
BETTER = {"lopo_balacc": 1, "lopo_macro_f1": 1, "gap": -1, "study_control_acc": -1}


def seeded(config, seed):
    cfg = copy.deepcopy(config)
    cfg["random_state"] = seed
    cfg["rf"] = {**cfg["rf"], "random_state": seed}
    return cfg


def summarise(per_seed, rank):
    rows = []
    for cond, d in per_seed.groupby("condition"):
        for m in METRICS:
            v = d[m].astype(float)
            r = {"rank": rank, "condition": cond, "metric": m, "n_seeds": len(v),
                 "mean": round(v.mean(), 4), "sd": round(v.std(ddof=1), 4),
                 "min": round(v.min(), 4), "max": round(v.max(), 4)}
            if cond == "B_minus_A":
                a = per_seed[per_seed.condition == "A"].set_index("seed")[m]
                b = per_seed[per_seed.condition == "B"].set_index("seed")[m]
                r["n_seeds_B_better"] = int((np.sign(v) == BETTER[m]).sum()) \
                    if m in BETTER else np.nan
                r["paired_t_p"] = round(float(ttest_rel(b, a.loc[b.index]).pvalue), 4) \
                    if len(v) > 1 else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--rank", default="phylum", choices=["phylum", "order", "genus"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out-dir", default="./outputs_seeds")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)

    base = yaml.safe_load(open(args.config))
    config = rank_config(base, args.rank)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpt_path = out / f"checkpoint_{args.rank}.jsonl"
    done = load_checkpoint(ckpt_path)

    X, meta = load_dataset(config)
    if len(X) < MIN_ROWS.get(args.rank, 0):
        raise SystemExit(f"[seeds] only {len(X)} samples loaded at {args.rank} -- the cache "
                         "file looks truncated; refusing to run")
    _, eligible = audit_design(meta, config["min_projects_per_site"])
    m = meta.site_std.isin(eligible).values
    X, meta = X[m].reset_index(drop=True), meta[m].reset_index(drop=True)
    conditions = {"A": [], "B": unassigned_columns(X.columns)}
    print(f"[seeds] {args.rank}: {len(meta)} samples, {X.shape[1]} features, "
          f"B drops {len(conditions['B'])}; seeds {args.seeds}")

    keep_awake(True)
    rows = []
    try:
        for seed in args.seeds:
            cfg = seeded(config, seed)
            for cond, drop in conditions.items():
                key = f"{args.rank}|{cond}|{seed}"
                sig = condition_signature(drop, "none", X.shape[1])
                rec = done.get(key)
                if rec and rec.get("signature") == sig:
                    print(f"[seeds] {key}: from checkpoint")
                    row = rec["row"]
                else:
                    row, _ = run_condition(X, meta, cfg, f"{cond}/seed{seed}", drop, "none")
                    append_checkpoint(ckpt_path, {"key": key, "signature": sig, "row": row})
                rows.append({"rank": args.rank, "seed": seed, "condition": cond,
                             "n_features": row["n_features"],
                             **{k: row[k] for k in METRICS}})
    finally:
        keep_awake(False)

    per_seed = pd.DataFrame(rows)
    a = per_seed[per_seed.condition == "A"].set_index("seed")
    b = per_seed[per_seed.condition == "B"].set_index("seed")
    diff = (b[METRICS] - a[METRICS]).round(4).reset_index()
    diff.insert(0, "rank", args.rank)
    diff.insert(2, "condition", "B_minus_A")
    diff.insert(3, "n_features", b["n_features"].values - a["n_features"].values)
    per_seed = pd.concat([per_seed, diff], ignore_index=True)
    summary = summarise(per_seed, args.rank)

    # seed-42 reference from the published ablation (not part of the means)
    abl = Path("outputs_ablation") if args.rank == "phylum" else Path(f"outputs_ablation_{args.rank}")
    if (abl / "ablation_summary.csv").exists():
        s = pd.read_csv(abl / "ablation_summary.csv")
        s = s[s.normalization == "none"].set_index("condition")
        ref = []
        for cond, key in [("A", "A_baseline"), ("B", "B_minus_unassigned")]:
            ref.append({"rank": args.rank, "seed": 42, "condition": f"{cond}_reference_seed42",
                        "n_features": int(s.loc[key, "n_features"]),
                        **{k: s.loc[key, k] for k in METRICS}})
        per_seed = pd.concat([per_seed, pd.DataFrame(ref)], ignore_index=True)

    per_seed = merge_csv(out / "ablation_seeds.csv", per_seed, args.rank)
    summary = merge_csv(out / "ablation_seeds_summary.csv", summary, args.rank)

    pd.set_option("display.width", 220)
    print("\n=== per seed ===")
    print(per_seed[per_seed["rank"] == args.rank].to_string(index=False))
    print("\n=== summary (mean +- sd over seeds) ===")
    print(summary[summary["rank"] == args.rank].to_string(index=False))


if __name__ == "__main__":
    main()
