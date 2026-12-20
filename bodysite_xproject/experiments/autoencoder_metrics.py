"""The full metric set (CLAUDE.md, 12/12/2026) for the autoencoders M0 and M2: test T6.

Rounds 5 to 7 saved only balanced accuracy and macro F1, and no predictions. This script retrains
M0 and M2 (latent 32, 30 epochs, the same code and seeds) and scores the latent with the
evaluators of T1 and T2, so the rows pair by seed with A, P0, P1 and, on the Compendium, D:
    prime       body site, leave one project out (prime_complete_metrics.evaluate)
    compendium  world region on the frozen folds (compendium_linear.evaluate). Round 7 scored
                M0/M2 on the main environment's GroupKFold partition, so their LOPO here differs
                from the saved one; mixed and study control do not depend on that partition.

Gate (not in --smoke): the numbers that do not depend on anything new must match the saved ones
within 0.005: PRIME LOPO balanced accuracy, mixed balanced accuracy and study control
(outputs_dl/round5/dl_runs.csv); Compendium mixed balanced accuracy and study control
(outputs/round7/compendium/reproduce/runs.csv).

Criterion, the one of the other arms, fixed before running: an autoencoder helps if, against A,
the study control falls by >= 0.02 on average and is lower in >= 4 of 5 seeds, and LOPO balanced
accuracy falls by <= 0.01 on average.

Outputs (outputs/autoencoder_metrics/<base>/): runs.csv, summary.csv, paired.csv, verdict.csv,
predictions/, latents/<arm>_s<seed>.npy, checkpoint.jsonl.

Run from bodysite_xproject/:
    python experiments/autoencoder_metrics.py --base compendium --smoke
    python experiments/autoencoder_metrics.py --base compendium
    python experiments/autoencoder_metrics.py --base prime
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import psutil
import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from ablation_seeds import seeded  # noqa: E402
from ablation_unassigned import keep_awake  # noqa: E402
from dl_extended import DEFAULT, train, transform  # noqa: E402
from paper_methods import load_compendium, load_prime  # noqa: E402

GATE_TOL = 0.005
METRICS = ["lopo_accuracy", "lopo_balacc", "lopo_f1_weighted", "lopo_macro_f1", "lopo_micro_f1",
           "mixed_accuracy", "mixed_balacc", "mixed_f1_weighted", "mixed_macro_f1",
           "mixed_micro_f1", "study_control_acc", "study_control_balacc"]
# rows of A to pair against: T2 on PRIME, T1 on the Compendium
A_RUNS = {"prime": "outputs/prime_complete_metrics/runs.csv",
          "compendium": "outputs/compendium_linear/runs.csv"}


def saved_rows(base):
    """(arm, seed) -> the saved values the retrained latent must reproduce."""
    if base == "prime":
        d = pd.read_csv("outputs_dl/round5/dl_runs.csv")
        d = d[d.config.isin(["M0_z32_ep30", "M2_z32_ep30"])].assign(arm=lambda x: x.config.str[:2])
        cols = {"lopo_balacc": "lopo_balacc", "mixed_balacc": "mixed_baseline",
                "study_control_acc": "study_control_acc"}
    else:
        d = pd.read_csv("outputs/round7/compendium/reproduce/runs.csv").assign(arm=lambda x: x.cond)
        cols = {"mixed_balacc": "mixed_baseline", "study_control_acc": "study_control_acc"}
    return d.set_index(["arm", "seed"]), cols


def scorer(base, meta, ev, smoke):
    """Returns (number of scored samples, evaluate(Z, arm, seed, cfg) -> (row, predictions))."""
    meta_ev = meta[ev].reset_index(drop=True)
    if base == "prime":
        from prime_complete_metrics import evaluate
        return len(meta_ev), lambda Z, arm, seed, cfg: evaluate(arm, seed, Z, meta_ev, cfg, smoke)
    from compendium_linear import evaluate, load
    if smoke:                       # the smoke's 30 projects are not the frozen draw
        y, groups = meta_ev.region.values, meta_ev.project.values
        fold, scored = pd.factorize(groups)[0] % 3, np.ones(len(y), dtype=bool)
    else:
        folds = load(False)[2]
        assert (folds["sample"].values == meta_ev["sample"].values).all(), "folds: other samples"
        y, groups = folds.region.values, folds.project.values
        fold, scored = folds.fold.values, folds.scored.values

    def run(Z, arm, seed, cfg):
        row, pred = evaluate(Z, y, groups, fold, scored, cfg, "A")
        return row, {"lopo": pd.DataFrame({"sample": meta_ev["sample"], "fold": fold,
                                           "scored": scored, "region": y, "pred": pred})}
    return len(meta_ev), run


def summarise(out, base, smoke):
    runs = pd.read_csv(out / "runs.csv")
    summ = runs.groupby("arm")[METRICS].agg(["mean", "std", "count"]).round(4)
    summ.columns = [f"{m}_{s}" for m, s in summ.columns]
    summ.to_csv(out / "summary.csv")
    print(summ[[c for c in summ.columns if c.endswith("_mean")]].T.to_string())
    if smoke:
        return
    a = pd.read_csv(A_RUNS[base])
    a = a[a.arm == "A"].set_index("seed")
    paired, verdict = [], []
    for arm, g in runs.groupby("arm"):
        g = g.set_index("seed")
        common = g.index.intersection(a.index)
        d = g.loc[common, METRICS] - a.loc[common, METRICS]
        paired += [{"arm": arm, "seed": s, **{f"d_{m}": round(d.loc[s, m], 4) for m in METRICS}}
                   for s in common]
        dc, dl = d.study_control_acc, d.lopo_balacc
        ok1 = dc.mean() <= -0.02 and (dc < 0).sum() >= min(4, len(common))
        ok2 = dl.mean() >= -0.01
        verdict.append({"arm": arm, "n_seeds": len(common), "d_lopo_mean": round(dl.mean(), 4),
                        "d_lopo_sd": round(dl.std(ddof=1), 4), "d_control_mean": round(dc.mean(), 4),
                        "d_control_sd": round(dc.std(ddof=1), 4),
                        "seeds_control_lower": int((dc < 0).sum()), "criterion_1_control": ok1,
                        "criterion_2_lopo": ok2, "helps": bool(ok1 and ok2)})
    pd.DataFrame(paired).to_csv(out / "paired.csv", index=False)
    pd.DataFrame(verdict).to_csv(out / "verdict.csv", index=False)
    print(pd.DataFrame(verdict).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, choices=["prime", "compendium"])
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--arms", nargs="+", default=["M0", "M2"], choices=["M0", "M2"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--smoke", action="store_true",
                    help="few projects, 3 epochs, 20 trees, seed 0, no gate")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True, encoding="utf-8")

    config = yaml.safe_load(open(args.config))
    if config.get("max_unassigned_fraction") is not None:
        raise SystemExit("M0/M2 run on the pipeline default (max_unassigned_fraction: null)")
    ae, seeds = dict(DEFAULT), args.seeds
    if args.smoke:
        ae["epochs"], seeds = 3, seeds[:1]
        config["rf"] = {**config["rf"], "n_estimators": 20}
    out = Path("outputs/autoencoder_metrics") / args.base / ("smoke" if args.smoke else "")
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    (out / "latents").mkdir(exist_ok=True)

    loader = load_prime if args.base == "prime" else load_compendium
    X, meta, ev, _, _, cfg0 = loader(SimpleNamespace(smoke=args.smoke, cap=200), config)
    studies = {p: i for i, p in enumerate(sorted(meta.project.unique()))}
    s_t = torch.tensor(meta.project.map(studies).values, dtype=torch.long)
    x_t = torch.from_numpy(transform(X, "log1p_cp10k"))
    del X
    gc.collect()
    torch.set_num_threads(psutil.cpu_count(logical=False) or 4)
    n_scored, evaluate = scorer(args.base, meta, ev, args.smoke)
    print(f"[ae] {args.base}: pre-training {len(x_t)} samples x {x_t.shape[1]} taxa, "
          f"{len(studies)} projects; scoring {n_scored} samples")

    ref, cols = saved_rows(args.base)
    ckpt = out / "checkpoint.jsonl"
    done = {}
    if ckpt.exists():
        for line in ckpt.read_text().splitlines():
            r = json.loads(line)
            done[f"{r['arm']}|{r['seed']}"] = r
    keep_awake(True)
    try:
        for seed in seeds:
            cfg = seeded(cfg0, seed)
            for arm in args.arms:
                key = f"{arm}|{seed}"
                if key in done:
                    print(f"[{key}] from checkpoint")
                    continue
                t0 = time.time()
                lat = out / "latents" / f"{arm}_s{seed}.npy"
                if lat.exists() and not args.smoke:     # a run stopped during the evaluation
                    Z = np.load(lat)
                else:
                    model, _, _ = train(x_t, s_t, len(studies), {**ae, "variant": arm}, seed, [],
                                        verbose=False)
                    Z = model.encode(x_t).numpy()[ev]
                    np.save(lat, Z)
                    del model
                    gc.collect()
                secs = round(time.time() - t0, 1)
                row, preds = evaluate(Z, arm, seed, cfg)
                row.update({"arm": arm, "seed": seed, "train_seconds": secs,
                            "seconds": round(time.time() - t0, 1)})
                print(f"[{key}] LOPO bal {row['lopo_balacc']:.4f} acc {row['lopo_accuracy']:.4f} "
                      f"mixed {row['mixed_balacc']:.4f} control {row['study_control_acc']:.4f} "
                      f"({row['seconds']:.0f}s)")
                if not args.smoke:
                    g = ref.loc[(arm, seed)]
                    gaps = {k: round(float(row[k] - g[v]), 4) for k, v in cols.items()}
                    print(f"[gate] {key} minus saved: {gaps}")
                    bad = {k: v for k, v in gaps.items() if abs(v) > GATE_TOL}
                    if bad:
                        sys.exit(f"[gate] {key} differs from the saved run: {bad}")
                for kind, p in preds.items():
                    p.to_csv(out / "predictions" / f"{arm}_{kind}_s{seed}.csv.gz", index=False)
                with open(ckpt, "a") as fh:
                    fh.write(json.dumps(row) + "\n")
                done[key] = row
    finally:
        keep_awake(False)
    pd.DataFrame(done.values()).to_csv(out / "runs.csv", index=False)
    summarise(out, args.base, args.smoke)


if __name__ == "__main__":
    main()
