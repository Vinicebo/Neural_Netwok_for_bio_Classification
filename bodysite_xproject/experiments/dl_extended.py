"""Extended tests of the study-conditioned decoder (round 5, Task 5).

Round 4 (dl_denoise_prototype.py) ran each autoencoder once, with seed 42. M2 (decoder
conditioned on the study one-hot, scVI-style) lowered the study control from 0.896 to 0.845
while LOPO went from 0.623 to 0.622. The question now: is that drop larger than the
seed-to-seed noise, and does LOPO hold?

Grid (24 runs):
    M2  latent 32, 30 epochs                          seeds 0-4
    M0  latent 32, 30 epochs (plain AE, control)      seeds 0-4
    M2  latent 16 and 64                              seeds 0-2
    M2  60 and 100 epochs                             seeds 0-2
    M1  study adversary, lambda 0.03, linear warm-up over the first 10 epochs     seed 0
    M1  the same adversary, but it also receives the body site and has to guess the study
        GIVEN the site (site-conditional)                                         seed 0

A seed sets torch (initialisation, batch order) AND the evaluation: the random forest seed
and the fold partition of the mixed 5-fold and the study control (ablation_seeds.seeded).
Raw genus (A) and ablation B at genus are run with the same seeds by ablation_seeds.py
(outputs_seeds_round5/), so M2 - M0, M2 - A and M2 - B are paired by seed.

Pre-training: every genus sample with counts (52,826, every body site and 'Other', pipeline
default without the unassigned filter), input log1p(counts / depth x 10^4), no body-site
labels -- except the site-conditional adversary, which uses the body site of EVERY sample,
including those of the studies LOPO later holds out. That run is therefore NOT an honest LOPO
and is reported apart. For all runs pre-training is transductive: it sees the counts and the
study id (never the body-site label) of the held-out studies.

Evaluation: random forest on the latent, with the same LOPO / mixed / study control as every
other experiment (ablation_unassigned.run_condition -> validate.py).

Outputs (outputs_dl/round5/):
    dl_runs.csv          one row per (configuration, seed)
    dl_summary.csv       mean / sd / n per configuration and metric
    dl_paired.csv        per-seed differences M2 - M0, M2 - A, M2 - B
    dl_paired_summary.csv  mean / sd of those differences, seeds where M2 is better, paired t
    dl_training_log.csv  loss per epoch
    dl_checkpoint.jsonl  resume file (key = every hyperparameter + seed)

Run from bodysite_xproject/:
    python experiments/dl_extended.py --config config.yaml
    python experiments/dl_extended.py --config config.yaml --summarise-only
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
from scipy.stats import rankdata, ttest_rel
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from data import load_dataset  # noqa: E402
from validate import audit_design  # noqa: E402
from ablation_unassigned import (append_checkpoint, keep_awake, load_checkpoint,  # noqa: E402
                                 run_condition)
from ablation_seeds import seeded  # noqa: E402
from dl_denoise_prototype import GradReverse  # noqa: E402
from exclude_low_quality import MIN_ROWS, rank_config  # noqa: E402

METRICS = ["lopo_balacc", "lopo_macro_f1", "mixed_baseline", "gap", "study_control_acc"]
DEFAULT = {"variant": "M2", "latent": 32, "h1": 512, "h2": 128, "dropout": 0.1, "lr": 1e-3,
           "epochs": 30, "batch": 512, "adv": 0.0, "warmup": 0, "site_cond": False,
           "transform": "log1p_cp10k"}


def config_name(c):
    parts = [c["variant"], f"z{c['latent']}", f"ep{c['epochs']}"]
    if c["adv"] > 0:
        parts.append(f"lam{c['adv']:g}" + (f"_warm{c['warmup']}" if c["warmup"] else ""))
    if c["site_cond"]:
        parts.append("site_conditional")
    return "_".join(parts)


def grid():
    runs = []
    for v in ["M2", "M0"]:
        runs += [({**DEFAULT, "variant": v}, s) for s in range(5)]
    for z in [16, 64]:
        runs += [({**DEFAULT, "latent": z}, s) for s in range(3)]
    for ep in [60, 100]:
        runs += [({**DEFAULT, "epochs": ep}, s) for s in range(3)]
    m1 = {**DEFAULT, "variant": "M1", "adv": 0.03, "warmup": 10}
    runs += [(m1, 0), ({**m1, "site_cond": True}, 0)]
    return runs


def run_key(c, seed):
    return "|".join(f"{k}={c[k]}" for k in sorted(c)) + f"|seed={seed}"


# ------------------------------------------------------------------------- model
class FlexAE(nn.Module):
    """The round-4 autoencoder with its sizes as parameters. With the defaults (512 / 128 /
    32, dropout 0.1 in the encoder) it builds the same layers in the same order."""

    def __init__(self, n_in, n_studies, latent=32, h1=512, h2=128, dropout=0.1, cond=False,
                 adv=False, n_sites=0):
        super().__init__()
        self.cond, self.n_studies, self.n_sites = cond, n_studies, n_sites
        self.enc = nn.Sequential(nn.Linear(n_in, h1), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(h1, h2), nn.ReLU(), nn.Linear(h2, latent))
        self.dec = nn.Sequential(nn.Linear(latent + (n_studies if cond else 0), h2), nn.ReLU(),
                                 nn.Linear(h2, h1), nn.ReLU(), nn.Linear(h1, n_in))
        self.disc = nn.Sequential(nn.Linear(latent + n_sites, 128), nn.ReLU(),
                                  nn.Linear(128, n_studies)) if adv else None

    def forward(self, x, s, lam=0.0, site=None):
        z = self.enc(x)
        d = torch.cat([z, nn.functional.one_hot(s, self.n_studies).float()], 1) if self.cond else z
        logits = None
        if self.disc is not None:
            zr = GradReverse.apply(z, lam)
            if self.n_sites:
                zr = torch.cat([zr, nn.functional.one_hot(site, self.n_sites).float()], 1)
            logits = self.disc(zr)
        return z, self.dec(d), logits

    @torch.no_grad()
    def encode(self, x, chunk=4096):
        self.eval()
        return torch.cat([self.enc(x[i:i + chunk]) for i in range(0, len(x), chunk)])


def rank_rows(v):
    """Rank of the detected taxa within each row, scaled to (0, 1]; zero stays zero, ties share
    their average rank (round 7; rank value encoding of scDifformer / Geneformer)."""
    out = np.zeros(v.shape, dtype=np.float32)
    for i, row in enumerate(v):
        nz = row > 0
        if nz.any():
            out[i, nz] = rankdata(row[nz]) / nz.sum()
    return out


def transform(X, kind):
    """Model input from raw counts."""
    rel = X.div(X.sum(axis=1), axis=0).values
    if kind == "relative":
        return rel.astype(np.float32)
    if kind == "rank":
        return rank_rows(rel)
    if kind == "rank_median":
        # divide by each taxon's nonzero median over all samples (no labels), then rank
        med = np.array([np.median(c[c > 0]) if (c > 0).any() else 1.0 for c in rel.T])
        return rank_rows(rel / med)
    x = np.log1p(rel * 1e4).astype(np.float32)
    if kind == "log1p_cp10k":
        return x
    if kind == "log1p_cp10k_standardised":
        mu, sd = x.mean(axis=0), x.std(axis=0)
        return ((x - mu) / np.where(sd > 0, sd, 1)).astype(np.float32)
    raise ValueError(kind)


def train(x, s, n_studies, c, seed, log, site=None, n_sites=0, verbose=True):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = FlexAE(x.shape[1], n_studies, c["latent"], c["h1"], c["h2"], c["dropout"],
                   cond=c["variant"] == "M2", adv=c["adv"] > 0,
                   n_sites=n_sites if c["site_cond"] else 0)
    opt = torch.optim.Adam(model.parameters(), lr=c["lr"])
    n = x.shape[0]
    proc = psutil.Process()
    peak = proc.memory_info().rss
    t0 = time.time()
    for ep in range(c["epochs"]):
        model.train()
        lam = c["adv"] * (min(1.0, (ep + 1) / c["warmup"]) if c["warmup"] else 1.0)
        perm = torch.randperm(n)
        tot_rec = tot_adv = 0.0
        for i in range(0, n, c["batch"]):
            idx = perm[i:i + c["batch"]]
            xb, sb = x[idx], s[idx]
            # round 7: hide a share of the detected taxa at the input; the target stays complete
            xi = xb * (torch.rand_like(xb) >= c["mask"]) if c.get("mask", 0) > 0 else xb
            _, rec, logits = model(xi, sb, lam, site[idx] if site is not None else None)
            loss_rec = nn.functional.mse_loss(rec, xb)
            loss = loss_rec
            if logits is not None:
                loss_adv = nn.functional.cross_entropy(logits, sb)
                loss = loss + loss_adv          # gradient reversal flips it for the encoder
                tot_adv += loss_adv.item() * len(idx)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_rec += loss_rec.item() * len(idx)
        peak = max(peak, proc.memory_info().rss)
        log.append({"epoch": ep + 1, "lambda": lam, "recon_mse": tot_rec / n,
                    "adversary_ce": tot_adv / n if c["adv"] > 0 else np.nan,
                    "seconds": round(time.time() - t0, 1)})
        if verbose and ((ep + 1) % 5 == 0 or ep == 0):
            print(f"    epoch {ep + 1:3d}  recon {tot_rec / n:.4f}"
                  + (f"  lambda {lam:.3f}  adversary CE {tot_adv / n:.3f}" if c["adv"] else "")
                  + f"  ({time.time() - t0:.0f}s)")
    model.eval()
    return model, round(time.time() - t0, 1), peak


# ------------------------------------------------------------------------- summaries
def baselines(seeds_dir):
    p = Path(seeds_dir) / "ablation_seeds.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p)
    d = d[(d["rank"] == "genus") & d.condition.isin(["A", "B"])]
    return d.set_index(["condition", "seed"])[METRICS]


def summarise(out, seeds_dir):
    runs = pd.read_csv(out / "dl_runs.csv")
    summ = runs.groupby("config")[METRICS].agg(["mean", "std", "count"]).round(4)
    summ.columns = [f"{m}_{s}" for m, s in summ.columns]
    base = baselines(seeds_dir)
    if base is not None:
        for cond, label in [("A", "raw_genus_A"), ("B", "ablation_B_genus")]:
            b = base.loc[cond]
            summ.loc[label] = {f"{m}_{s}": (round(getattr(b[m], s)(), 4) if s != "count"
                                            else int(b[m].count()))
                               for m in METRICS for s in ["mean", "std", "count"]}
    summ.to_csv(out / "dl_summary.csv")

    m2 = runs[runs.config == config_name(DEFAULT)].set_index("seed")[METRICS]
    pairs = {"M2_minus_M0": runs[runs.config == config_name({**DEFAULT, "variant": "M0"})]
             .set_index("seed")[METRICS]}
    if base is not None:
        pairs["M2_minus_A"] = base.loc["A"]
        pairs["M2_minus_B"] = base.loc["B"]
    better = {"lopo_balacc": 1, "lopo_macro_f1": 1, "gap": -1, "study_control_acc": -1}
    per_seed, stats = [], []
    for name, other in pairs.items():
        common = sorted(set(m2.index) & set(other.index))
        dif = m2.loc[common] - other.loc[common]
        for sd in common:
            per_seed.append({"comparison": name, "seed": sd, **dif.loc[sd].round(4).to_dict()})
        for m in METRICS:
            stats.append({"comparison": name, "metric": m, "n_seeds": len(common),
                          "mean": round(dif[m].mean(), 4), "sd": round(dif[m].std(ddof=1), 4),
                          "min": round(dif[m].min(), 4), "max": round(dif[m].max(), 4),
                          "n_seeds_M2_better": (int((np.sign(dif[m]) == better[m]).sum())
                                                if m in better else np.nan),
                          "paired_t_p": (round(float(ttest_rel(m2.loc[common, m],
                                                               other.loc[common, m]).pvalue), 4)
                                         if len(common) > 1 else np.nan)})
    pd.DataFrame(per_seed).to_csv(out / "dl_paired.csv", index=False)
    stats = pd.DataFrame(stats)
    stats.to_csv(out / "dl_paired_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print("\n=== mean / sd per configuration ===")
    print(summ.to_string())
    print("\n=== paired by seed (M2 latent 32, 30 epochs) ===")
    print(stats.to_string(index=False))


# ------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out-dir", default="./outputs_dl/round5")
    ap.add_argument("--seeds-dir", default="./outputs_seeds_round5",
                    help="ablation_seeds.py output with genus A and B for the same seeds")
    ap.add_argument("--summarise-only", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="run only the first N grid runs")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.summarise_only:
        summarise(out, args.seeds_dir)
        return

    base = yaml.safe_load(open(args.config))
    if base.get("max_unassigned_fraction") is not None:
        raise SystemExit("Task 5 runs on the pipeline default (max_unassigned_fraction: null)")
    config = rank_config(base, "genus")
    torch.set_num_threads(psutil.cpu_count(logical=False) or 4)
    ckpt_path = out / "dl_checkpoint.jsonl"
    done = load_checkpoint(ckpt_path)

    X, meta = load_dataset(config)
    if len(X) < MIN_ROWS["genus"]:
        raise SystemExit(f"[dl5] only {len(X)} genus samples -- cache looks truncated")
    _, eligible = audit_design(meta, config["min_projects_per_site"])
    lab = meta.site_std.isin(eligible).values
    studies = {p: i for i, p in enumerate(sorted(meta.project.unique()))}
    sites = {s: i for i, s in enumerate(sorted(meta.site_std.unique()))}
    x_t = torch.from_numpy(transform(X, DEFAULT["transform"]))
    del X
    s_t = torch.tensor(meta.project.map(studies).values, dtype=torch.long)
    site_t = torch.tensor(meta.site_std.map(sites).values, dtype=torch.long)
    meta_lab = meta[lab].reset_index(drop=True)
    print(f"[dl5] pre-training on {len(x_t)} samples x {x_t.shape[1]} genera, {len(studies)} "
          f"studies, {len(sites)} site labels; evaluating on {int(lab.sum())} labelled samples")

    runs = grid()[:args.limit]
    rows = pd.read_csv(out / "dl_runs.csv").to_dict("records") \
        if (out / "dl_runs.csv").exists() else []
    have = {r["key"] for r in rows}
    log_path = out / "dl_training_log.csv"
    keep_awake(True)
    try:
        for i, (c, seed) in enumerate(runs, start=1):
            key, name = run_key(c, seed), config_name(c)
            if key in have:
                continue
            if key in done:
                print(f"[dl5] {i}/{len(runs)} {name} seed {seed}: from checkpoint")
                rows.append(done[key]["row"])
            else:
                print(f"\n[dl5] {i}/{len(runs)} training {name} seed {seed}")
                log = []
                model, secs, peak = train(x_t, s_t, len(studies), c, seed, log, site=site_t,
                                          n_sites=len(sites))
                Z = pd.DataFrame(model.encode(x_t).numpy()[lab],
                                 columns=[f"z{j}" for j in range(c["latent"])])
                t0 = time.time()
                row, _ = run_condition(Z, meta_lab, seeded(config, seed), f"{name}/s{seed}", [],
                                       "none")
                row.update({"key": key, "config": name, "seed": seed, **c,
                            "honest_lopo": not c["site_cond"], "train_seconds": secs,
                            "eval_seconds": round(time.time() - t0, 1),
                            "peak_rss_gb": round(peak / 1e9, 2),
                            "n_params": int(sum(p.numel() for p in model.parameters())),
                            "final_recon_mse": round(log[-1]["recon_mse"], 5),
                            "final_adversary_ce": (round(log[-1]["adversary_ce"], 4)
                                                   if c["adv"] else None)})
                append_checkpoint(ckpt_path, {"key": key, "row": row})
                rows.append(row)
                logs = pd.DataFrame([{"config": name, "seed": seed, **r} for r in log])
                logs.to_csv(log_path, mode="a", header=not log_path.exists(), index=False)
            have.add(key)
            pd.DataFrame(rows).to_csv(out / "dl_runs.csv", index=False)
    finally:
        keep_awake(False)
    summarise(out, args.seeds_dir)


if __name__ == "__main__":
    main()
