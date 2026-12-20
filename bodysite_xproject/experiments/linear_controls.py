"""Linear controls for the autoencoder latent: does M0 or M2 add anything beyond a linear projection?

PRIME, genus. Every arm replaces the 32-dimension autoencoder latent with a linear 32-dimension
representation of the same input (log1p(counts / depth x 10^4)) and scores it with the same random
forest, LOPO, mixed 5-fold and study control (ablation_unassigned.run_condition -> validate.py).

    P0  PCA(32) fit on every sample with counts (52,826, every body site and 'Other'), no labels.
        Transductive, like the autoencoder pre-training: it sees the held-out studies' counts,
        never their body-site labels. Compared with M0.
    P1  PCA(32) fit only on the training samples of each fold (LOPO, mixed and study control),
        as a scikit-learn Pipeline(PCA, forest). Inductive. It fits on the labelled training
        samples only, not on 'Other' or ineligible sites, so it sees fewer samples than P0.
    N0  NMF(32), transductive like P0 (the input is non-negative). Compared with M0.
    P2  (optional, only with --arms ... P2) PCA(32) after subtracting each study's mean from every
        sample, on all samples. The linear analogue of M2: it uses the study id of every sample,
        held-out studies included, like the M2 decoder does.

The transductive latents (P0, N0, P2) do not depend on the seed (PCA and NMF use random_state 0),
so each is fitted once and cached in latents/; a seed changes only the forest and the folds
(ablation_seeds.seeded), as for every other arm in this project.

Criteria, fixed before running (29/11/2026; written to design.json at the start of every run):
  1. M0 beats a linear arm X if mean(M0 - X) LOPO balanced accuracy > +0.005 and M0 is higher in
     every paired seed (5 of 5).
  2. M2 beats a linear arm X if mean(M2 - X) LOPO >= -0.005 AND mean(M2 - X) study control
     <= -0.02 AND the study control is lower in every paired seed (5 of 5).
  3. The transductive fit matters if |mean(P0 - P1) LOPO| >= 0.005.
Baselines come from saved CSVs, paired by seed: M0 and M2 (latent 32, 30 epochs) from
outputs_dl/round5/dl_runs.csv, raw genus A from outputs_seeds_round5/ablation_seeds.csv.

Before the full run (CLAUDE.md: rerun a baseline before pairing with old files), reproduce M0 on
seed 0 with the existing script; it must match dl_runs.csv within 0.005:
    python experiments/paper_methods.py --base prime --conditions M0 --seeds 0 --no-negative --subdir reproduce_m0
(A and M2 on seed 0 already reproduce exactly: outputs/round7/prime/reproduce/reproduction.csv.)

Memory: the input is built in float32 in place (about 1 GB for 52,826 x 4,593), not through
dl_extended.transform, which makes float64 copies; the values differ from it only at float32
precision. The script refuses to start with less than --min-free-gb of available RAM, or while a
DEBIAS-M job is running, unless --force is given.

Outputs (outputs/linear_controls/, or outputs/linear_controls/smoke/):
    design.json          arms, criteria, data sizes
    runs.csv             one row per (arm, seed): the run_condition metrics plus fit details
    paired.csv           per-seed differences for each comparison
    paired_summary.csv   mean / sd / seeds better / paired t per comparison and metric
    verdict.csv          the three criteria applied
    latents/*.npy        cached transductive latents
    checkpoint.jsonl     resume file

Run from bodysite_xproject/:
    python experiments/linear_controls.py --smoke
    python experiments/linear_controls.py --arms P0 --seeds 0 1 2 3 4
    python experiments/linear_controls.py --arms P0 P1 N0 --seeds 0 1 2 3 4
    python experiments/linear_controls.py --summarise-only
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
import psutil
import yaml
from scipy.stats import ttest_rel
from sklearn.decomposition import NMF, PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import validate  # noqa: E402
from ablation_seeds import seeded  # noqa: E402
from ablation_unassigned import (append_checkpoint, keep_awake, load_checkpoint,  # noqa: E402
                                 run_condition)
from dl_extended import METRICS, baselines  # noqa: E402
from exclude_low_quality import MIN_ROWS  # noqa: E402
from paper_methods import load_prime  # noqa: E402

LATENT = 32
ARMS = ["P0", "P1", "N0", "P2"]
DEFAULT_ARMS = ["P0", "P1", "N0"]
TRANSDUCTIVE = ["P0", "N0", "P2"]          # fitted once on all samples; P2 last (in place)
DL_RUNS = Path("outputs_dl/round5/dl_runs.csv")
SEEDS_DIR = Path("outputs_seeds_round5")
BASE_CONFIGS = {"M0": "M0_z32_ep30", "M2": "M2_z32_ep30"}
LOPO_MARGIN, CONTROL_DROP = 0.005, 0.02
BETTER = {"lopo_balacc": 1, "lopo_macro_f1": 1, "gap": -1, "study_control_acc": -1}
# (a, b): differences a - b, paired by seed
COMPARISONS = [("M0", "P0"), ("M0", "P1"), ("M0", "N0"), ("M2", "P0"), ("M2", "P1"),
               ("M2", "N0"), ("M2", "P2"), ("P0", "P1"), ("P0", "A")]


# ----------------------------------------------------------------------------- input
def log1p_cp10k_float32(X):
    """log1p(counts / depth x 10^4) built in float32, in place."""
    x = X.to_numpy(dtype=np.float32, copy=True)
    depth = x.sum(axis=1, dtype=np.float64, keepdims=True).astype(np.float32)
    x /= depth
    x *= 1e4
    np.log1p(x, out=x)
    return x


def fit_transductive(arm, x_all, projects, smoke):
    """Latent of every sample. P2 centres x_all IN PLACE, so it must be the last one fitted."""
    t0 = time.time()
    info = {}
    if arm == "P0":
        m = PCA(LATENT, svd_solver="randomized", random_state=0)
        z = m.fit_transform(x_all)
        info["explained_variance"] = round(float(m.explained_variance_ratio_.sum()), 4)
    elif arm == "N0":
        m = NMF(LATENT, init="nndsvda", max_iter=50 if smoke else 400, random_state=0)
        z = m.fit_transform(x_all)
        info.update({"nmf_iterations": int(m.n_iter_),
                     "nmf_reconstruction_err": round(float(m.reconstruction_err_), 2)})
    elif arm == "P2":
        for p in np.unique(projects):
            rows = projects == p
            x_all[rows] -= x_all[rows].mean(axis=0)
        m = PCA(LATENT, svd_solver="randomized", random_state=0)
        z = m.fit_transform(x_all)
        info["explained_variance"] = round(float(m.explained_variance_ratio_.sum()), 4)
    else:
        raise ValueError(arm)
    info["fit_seconds"] = round(time.time() - t0, 1)
    return z.astype(np.float32), info


@contextlib.contextmanager
def forest_with_pca():
    """validate.py builds every forest through validate._rf, looked up at call time. Inside this
    block it builds Pipeline(PCA(32), forest) instead, so LOPO, the mixed 5-fold and the study
    control fit the PCA on each fold's training samples only (arm P1)."""
    original = validate._rf
    validate._rf = lambda cfg: make_pipeline(
        PCA(LATENT, svd_solver="randomized", random_state=0), RandomForestClassifier(**cfg["rf"]))
    try:
        yield
    finally:
        validate._rf = original


# ----------------------------------------------------------------------------- guards
def ram_guard(min_free_gb, force):
    free = psutil.virtual_memory().available / 1e9
    running = [p.info["pid"] for p in psutil.process_iter(["pid", "cmdline"])
               if any("debiasm" in str(a).lower() for a in (p.info["cmdline"] or []))]
    print(f"[linear] available RAM {free:.1f} GB; DEBIAS-M processes: {running or 'none'}")
    if force:
        return
    if running:
        raise SystemExit("[linear] a DEBIAS-M job is still running; wait for it, or pass --force")
    if free < min_free_gb:
        raise SystemExit(f"[linear] only {free:.1f} GB available (< {min_free_gb}); close programs "
                         "or pass --force")


# ----------------------------------------------------------------------------- summaries
def saved_baselines():
    """M0, M2 and raw genus A by seed, from the saved CSVs."""
    out = {}
    if DL_RUNS.exists():
        d = pd.read_csv(DL_RUNS)
        for name, config in BASE_CONFIGS.items():
            out[name] = d[d.config == config].set_index("seed")[METRICS]
    b = baselines(SEEDS_DIR)
    if b is not None:
        out["A"] = b.loc["A"]
    return out


def summarise(out):
    runs = pd.read_csv(out / "runs.csv")
    table = saved_baselines()
    for arm, d in runs.groupby("arm"):
        table[arm] = d.set_index("seed")[METRICS]

    per_seed, stats = [], []
    for a, b in COMPARISONS:
        if a not in table or b not in table:
            continue
        common = sorted(set(table[a].index) & set(table[b].index))
        if not common:
            continue
        dif = table[a].loc[common] - table[b].loc[common]
        name = f"{a}_minus_{b}"
        for sd in common:
            per_seed.append({"comparison": name, "seed": sd, **dif.loc[sd].round(4).to_dict()})
        for m in METRICS:
            stats.append({
                "comparison": name, "metric": m, "n_seeds": len(common),
                "mean": round(dif[m].mean(), 4),
                "sd": round(dif[m].std(ddof=1), 4) if len(common) > 1 else np.nan,
                "min": round(dif[m].min(), 4), "max": round(dif[m].max(), 4),
                "n_seeds_a_better": (int((np.sign(dif[m]) == BETTER[m]).sum())
                                     if m in BETTER else np.nan),
                "paired_t_p": (round(float(ttest_rel(table[a].loc[common, m],
                                                     table[b].loc[common, m]).pvalue), 4)
                               if len(common) > 1 else np.nan)})
    pd.DataFrame(per_seed).to_csv(out / "paired.csv", index=False)
    stats = pd.DataFrame(stats)
    stats.to_csv(out / "paired_summary.csv", index=False)

    verdicts = []
    by ={(r.comparison, r.metric): r for r in stats.itertuples()}

    def diffs(name, metric):
        return [r[metric] for r in per_seed if r["comparison"] == name]

    for x in ["P0", "P1", "N0", "P2"]:
        name = f"M0_minus_{x}"
        if (name, "lopo_balacc") in by:
            lo = diffs(name, "lopo_balacc")
            ok = len(lo) == 5 and np.mean(lo) > LOPO_MARGIN and all(v > 0 for v in lo)
            verdicts.append({"criterion": f"1. M0 beats {x}", "n_seeds": len(lo),
                             "mean_lopo": round(np.mean(lo), 4), "mean_control": np.nan,
                             "result": ("incomplete" if len(lo) < 5 else
                                        "M0 beats it" if ok else "not shown")})
        name = f"M2_minus_{x}"
        if (name, "lopo_balacc") in by:
            lo, sc = diffs(name, "lopo_balacc"), diffs(name, "study_control_acc")
            ok = (len(lo) == 5 and np.mean(lo) >= -LOPO_MARGIN and np.mean(sc) <= -CONTROL_DROP
                  and all(v < 0 for v in sc))
            verdicts.append({"criterion": f"2. M2 beats {x}", "n_seeds": len(lo),
                             "mean_lopo": round(np.mean(lo), 4),
                             "mean_control": round(np.mean(sc), 4),
                             "result": ("incomplete" if len(lo) < 5 else
                                        "M2 beats it" if ok else "not shown")})
    if ("P0_minus_P1", "lopo_balacc") in by:
        lo = diffs("P0_minus_P1", "lopo_balacc")
        verdicts.append({"criterion": "3. transductive PCA fit matters", "n_seeds": len(lo),
                         "mean_lopo": round(np.mean(lo), 4), "mean_control": np.nan,
                         "result": ("incomplete" if len(lo) < 5 else
                                    "matters" if abs(np.mean(lo)) >= LOPO_MARGIN
                                    else "does not matter")})
    verdicts = pd.DataFrame(verdicts)
    verdicts.to_csv(out / "verdict.csv", index=False)

    pd.set_option("display.width", 250)
    print("\n=== mean per arm ===")
    print(runs.groupby("arm")[METRICS].agg(["mean", "std", "count"]).round(4).to_string())
    print("\n=== paired by seed ===")
    print(stats[stats.metric.isin(["lopo_balacc", "study_control_acc"])].to_string(index=False))
    print("\n=== verdict ===")
    print(verdicts.to_string(index=False))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=DEFAULT_ARMS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--smoke", action="store_true",
                    help="few projects (paper_methods.load_prime), seed 0, 20 trees, NMF 50 iterations")
    ap.add_argument("--summarise-only", action="store_true")
    ap.add_argument("--min-free-gb", type=float, default=5.0)
    ap.add_argument("--force", action="store_true", help="skip the RAM and DEBIAS-M guard")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)

    out = Path("outputs/linear_controls") / ("smoke" if args.smoke else "")
    out.mkdir(parents=True, exist_ok=True)
    if args.summarise_only:
        summarise(out)
        return

    ram_guard(args.min_free_gb, args.force)
    config = yaml.safe_load(open(args.config))
    if config.get("max_unassigned_fraction") is not None:
        raise SystemExit("linear controls run on the pipeline default (max_unassigned_fraction: null)")
    seeds = args.seeds[:1] if args.smoke else args.seeds
    if args.smoke:
        config["rf"] = {**config["rf"], "n_estimators": 20}

    X, meta, ev, _, _, cfg = load_prime(SimpleNamespace(smoke=args.smoke), config)
    if not args.smoke and len(X) < MIN_ROWS["genus"]:
        raise SystemExit(f"[linear] only {len(X)} genus samples -- cache looks truncated")
    n_all, n_taxa = X.shape
    x_all = log1p_cp10k_float32(X)
    del X
    gc.collect()
    projects = meta.project.values
    meta_ev = meta[ev].reset_index(drop=True)
    print(f"[linear] {n_all} samples x {n_taxa} genera; scoring {int(ev.sum())} samples, "
          f"{meta_ev.project.nunique()} projects; arms {args.arms}; seeds {seeds}")

    design = {"arms": args.arms, "seeds": seeds, "latent": LATENT, "n_fit_samples": int(n_all),
              "n_scored_samples": int(ev.sum()), "n_taxa": int(n_taxa), "smoke": args.smoke,
              "input": "log1p(counts / depth x 1e4), float32",
              "criteria": {"1": "M0 beats X: mean(M0-X) LOPO > +0.005 and 5/5 seeds higher",
                           "2": "M2 beats X: mean(M2-X) LOPO >= -0.005, mean study control "
                                "<= -0.02, 5/5 seeds lower study control",
                           "3": "transductive fit matters: |mean(P0-P1) LOPO| >= 0.005"},
              "baselines": {"M0/M2": str(DL_RUNS), "A": str(SEEDS_DIR / "ablation_seeds.csv")}}
    (out / "design.json").write_text(json.dumps(design, indent=2), encoding="utf-8")

    # transductive latents: fitted once, cached; P2 last because it centres x_all in place
    lat_dir = out / "latents"
    lat_dir.mkdir(exist_ok=True)
    x_lab = x_all[ev] if "P1" in args.arms else None
    latents, fit_info = {}, {}
    for arm in [a for a in TRANSDUCTIVE if a in args.arms]:
        path, info_path = lat_dir / f"{arm}.npy", lat_dir / f"{arm}.json"
        if path.exists() and info_path.exists():
            z = np.load(path)
            if len(z) == n_all:
                latents[arm] = z[ev]
                fit_info[arm] = json.loads(info_path.read_text())
                print(f"[linear] {arm}: latent from cache")
                continue
        print(f"[linear] fitting {arm} on {n_all} samples ...")
        z, info = fit_transductive(arm, x_all, projects, args.smoke)
        np.save(path, z)
        info_path.write_text(json.dumps(info))
        latents[arm], fit_info[arm] = z[ev], info
        print(f"[linear] {arm}: {info}")
    del x_all
    gc.collect()

    ckpt = out / "checkpoint.jsonl"
    done = load_checkpoint(ckpt)
    rows = pd.read_csv(out / "runs.csv").to_dict("records") if (out / "runs.csv").exists() else []
    have = {r["key"] for r in rows}
    cols = [f"z{j}" for j in range(LATENT)]
    keep_awake(True)
    try:
        for seed in seeds:
            for arm in args.arms:
                key = f"{arm}|seed={seed}|n={int(ev.sum())}|smoke={args.smoke}"
                if key in have:
                    continue
                if key in done:
                    print(f"[linear] {arm} seed {seed}: from checkpoint")
                    rows.append(done[key]["row"])
                else:
                    print(f"\n[linear] {arm} seed {seed}")
                    t0 = time.time()
                    if arm == "P1":
                        with forest_with_pca():
                            row, _ = run_condition(pd.DataFrame(x_lab), meta_ev,
                                                   seeded(cfg, seed), f"P1/s{seed}", [], "none")
                    else:
                        row, _ = run_condition(pd.DataFrame(latents[arm], columns=cols), meta_ev,
                                               seeded(cfg, seed), f"{arm}/s{seed}", [], "none")
                    row.update({"key": key, "arm": arm, "seed": seed, **fit_info.get(arm, {}),
                                "total_seconds": round(time.time() - t0, 1),
                                "peak_rss_gb": round(psutil.Process().memory_info().rss / 1e9, 2)})
                    append_checkpoint(ckpt, {"key": key, "row": row})
                    rows.append(row)
                have.add(key)
                pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)
    finally:
        keep_awake(False)
    if not args.smoke:
        summarise(out)


if __name__ == "__main__":
    main()
