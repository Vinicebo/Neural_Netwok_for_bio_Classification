"""The full metric set (CLAUDE.md, 12/12/2026) for PRIME's standing arms: raw genus (A), PCA(32).

validate.py writes only balanced accuracy and macro F1 for LOPO, and no mixed predictions. This
script recomputes, per arm and seed, LOPO and mixed accuracy, balanced accuracy, weighted F1,
macro F1 and micro F1, and the study control's accuracy and balanced accuracy. It keeps every
prediction.

Arms, as in experiments/linear_controls.py (genus, 47,382 samples of 96 studies, 92 held out):
    A   raw genus counts.
    P0  PCA(32) of log1p(counts / depth x 10^4), fit once on all 52,826 samples (cached latent
        outputs/linear_controls/latents/P0.npy).
    P1  Pipeline(PCA(32), forest) on the same input, fit on each fold's training samples.

Saved LOPO predictions are reused when present (outputs/phase0/predictions/A_lopo_s*.csv.gz,
outputs/linear_controls/predictions/P*_lopo_s0.csv.gz). Gate: every recomputed number that
validate.py also wrote (LOPO balanced accuracy, mixed balanced accuracy, study control accuracy)
must equal the saved CSV within 0.001 (outputs_seeds_round5/ablation_seeds.csv for A,
outputs/linear_controls/runs.csv for P0/P1), or the run stops. PRIME reproduces exactly.

Outputs (outputs/prime_complete_metrics/): runs.csv, summary.csv (mean, SD, n seeds),
predictions/<arm>_<lopo|mixed|control>_s<seed>.csv.gz, checkpoint.jsonl.

Run from bodysite_xproject/:
    python experiments/prime_complete_metrics.py --smoke
    python experiments/prime_complete_metrics.py --arms A P0 P1 --seeds 0 1 2 3 4
"""
import argparse
import contextlib
import gc
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import eval_tools  # noqa: E402
from ablation_seeds import seeded  # noqa: E402
from ablation_unassigned import keep_awake  # noqa: E402
from compendium_linear import lean_predict, make_model, scores  # noqa: E402
from linear_controls import log1p_cp10k_float32  # noqa: E402
from paper_methods import load_prime  # noqa: E402

GATE_TOL = 0.001
SAVED_LOPO = {"A": Path("outputs/phase0/predictions/A_lopo_s{seed}.csv.gz"),
              "P0": Path("outputs/linear_controls/predictions/P0_lopo_s{seed}.csv.gz"),
              "P1": Path("outputs/linear_controls/predictions/P1_lopo_s{seed}.csv.gz")}


@contextlib.contextmanager
def forest_for(arm):
    """eval_tools.lopo_predictions builds forests with its own _rf; build the arm's model."""
    original = eval_tools._rf
    eval_tools._rf = lambda cfg: make_model(cfg, arm)
    try:
        yield
    finally:
        eval_tools._rf = original


def saved_rows():
    a = pd.read_csv("outputs_seeds_round5/ablation_seeds.csv")
    a = a[(a["rank"] == "genus") & (a.condition == "A")].assign(arm="A")
    p = pd.read_csv("outputs/linear_controls/runs.csv")
    return pd.concat([a, p])[["arm", "seed", "lopo_balacc", "mixed_baseline",
                              "study_control_acc"]].set_index(["arm", "seed"])


def lopo_preds(arm, seed, X, meta, cfg, smoke):
    path = Path(str(SAVED_LOPO.get(arm, "")).format(seed=seed))   # none for M0/M2
    if arm in SAVED_LOPO and path.exists() and not smoke:
        pred = pd.read_csv(path)
        assert (pred.sample_id.isin(meta.sample_id)).all()
        return pred, "saved"
    with forest_for(arm):
        _, pred = eval_tools.lopo_predictions(X, meta, cfg)
    return pred, "computed"


def evaluate(arm, seed, X, meta, cfg, smoke):
    y, groups = meta.site_std.values, meta.project.values
    lopo, source = lopo_preds(arm, seed, X, meta, cfg, smoke)
    row = scores(lopo.site_true.values, lopo.site_pred.values, "lopo")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=cfg["random_state"])
    mixed = cross_val_predict(make_model(cfg, arm), X, y, cv=skf)
    row.update(scores(y, mixed, "mixed"))
    big = pd.Series(groups).value_counts()
    m = np.isin(groups, big[big >= 40].index)
    skf3 = StratifiedKFold(n_splits=3, shuffle=True, random_state=cfg["random_state"])
    ctrl = np.empty(m.sum(), dtype=object)   # same splits as validate.project_control
    Xm, gm = X[m], groups[m]
    for tr, te in skf3.split(Xm, gm):
        ctrl[te] = lean_predict(cfg, arm, Xm[tr], gm[tr], Xm[te])
    row["study_control_acc"] = accuracy_score(groups[m], ctrl)
    row["study_control_balacc"] = balanced_accuracy_score(groups[m], ctrl)
    row = {k: round(float(v), 4) for k, v in row.items()}
    row.update({"lopo_source": source, "n_lopo_samples": int(len(lopo)),
                "n_lopo_projects": int(lopo.project.nunique()),
                "study_control_projects": int((big >= 40).sum())})
    preds = {"lopo": lopo,
             "mixed": pd.DataFrame({"sample_id": meta.sample_id, "project": groups,
                                    "site_true": y, "site_pred": mixed}),
             "control": pd.DataFrame({"sample_id": meta.sample_id.values[m],
                                      "project_true": groups[m], "project_pred": ctrl})}
    return row, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--arms", nargs="+", default=["A", "P0", "P1"], choices=["A", "P0", "P1"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--smoke", action="store_true", help="few projects, 20 trees, seed 0, no gate")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    config = yaml.safe_load(open(args.config))
    seeds = args.seeds[:1] if args.smoke else args.seeds
    if args.smoke:
        config["rf"] = {**config["rf"], "n_estimators": 20}
    out = Path("outputs/prime_complete_metrics") / ("smoke" if args.smoke else "")
    (out / "predictions").mkdir(parents=True, exist_ok=True)

    X, meta, ev, _, _, cfg0 = load_prime(SimpleNamespace(smoke=args.smoke), config)
    x_log = log1p_cp10k_float32(X)
    feats = {"A": X.to_numpy(dtype=np.float32)[ev]}
    del X
    gc.collect()
    if "P0" in args.arms:
        if args.smoke:
            from sklearn.decomposition import PCA
            z = PCA(32, svd_solver="randomized", random_state=0).fit_transform(x_log)
        else:
            z = np.load("outputs/linear_controls/latents/P0.npy")
            assert len(z) == len(ev), "cached P0 latent does not match the samples"
        feats["P0"] = z[ev].astype(np.float32)
    feats["P1"] = x_log[ev] if "P1" in args.arms else None
    del x_log
    gc.collect()
    meta = meta[ev].reset_index(drop=True)
    print(f"[prime] {len(meta)} samples, {meta.project.nunique()} projects; arms {args.arms}; "
          f"seeds {seeds}")

    ref = saved_rows()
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
                row, preds = evaluate(arm, seed, feats[arm], meta, cfg, args.smoke)
                row.update({"arm": arm, "seed": seed, "seconds": round(time.time() - t0, 1)})
                print(f"[{key}] LOPO acc {row['lopo_accuracy']:.4f} bal {row['lopo_balacc']:.4f} "
                      f"F1w {row['lopo_f1_weighted']:.4f} macro {row['lopo_macro_f1']:.4f}; "
                      f"control {row['study_control_acc']:.4f} ({row['seconds']:.0f}s, "
                      f"LOPO {row['lopo_source']})")
                if not args.smoke:
                    g = ref.loc[(arm, seed)]
                    gaps = {"lopo_balacc": row["lopo_balacc"] - g.lopo_balacc,
                            "mixed_balacc": row["mixed_balacc"] - g.mixed_baseline,
                            "study_control_acc": row["study_control_acc"] - g.study_control_acc}
                    bad = {k: round(v, 4) for k, v in gaps.items() if abs(v) > GATE_TOL}
                    if bad:
                        sys.exit(f"[gate] {key} differs from the saved CSV: {bad}")
                for kind, p in preds.items():
                    p.to_csv(out / "predictions" / f"{arm}_{kind}_s{seed}.csv.gz", index=False)
                with open(ckpt, "a") as fh:
                    fh.write(json.dumps(row) + "\n")
                done[key] = row
    finally:
        keep_awake(False)
    runs = pd.DataFrame(done.values())
    runs.to_csv(out / "runs.csv", index=False)
    metrics = [c for c in runs.columns if c.startswith(("lopo_", "mixed_", "study_control_"))
               and runs[c].dtype.kind == "f"]
    summ = runs.groupby("arm")[metrics].agg(["mean", "std", "count"]).round(4)
    summ.columns = [f"{m}_{s}" for m, s in summ.columns]
    summ.to_csv(out / "summary.csv")
    print(summ.T.to_string())


if __name__ == "__main__":
    main()
