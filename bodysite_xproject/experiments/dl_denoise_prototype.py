"""Deep-learning denoising: feasibility on our data (round 4, Task 5; a first version).

The question from the meeting: can a method that LEARNS the study noise and removes it --
in the line of scDifformer or an autoencoder -- work on PRIME? This script delivers an
assessment, not a final model:

1. Data inventory (outputs_dl/data_inventory.csv): per rank, how many samples have usable
   counts (including body sites we do not model and 'Other', which can serve as unlabelled
   pre-training data), how many are labelled for the body-site task, depth, sparsity and
   non-zero taxa per sample.

2. A small CPU prototype at genus (PyTorch), pre-trained on every sample with counts,
   WITHOUT body-site labels:
     M0  plain autoencoder                                  (control)
     M1  autoencoder + study adversary, gradient reversal   (DANN-style), lambda 0.3 and 1
     M2  decoder conditioned on the study one-hot           (scVI-style batch covariate)
   The encoder only ever sees counts, so it applies to a study it has never seen.

3. Evaluation of each 32-d latent with the SAME validation as everything else
   (ablation_unassigned.run_condition -> validate.lopo / mixed_cv_baseline /
   project_control), compared with raw genus and with ablation condition B.

Pre-registered criterion (outputs_dl/README_dl.md, written before running): the latent is
worth pursuing only if it lowers the study control below 0.896 AND keeps LOPO >= 0.623.

Caveats that belong with every number:
  * pre-training is transductive: it sees the counts -- and, for M1/M2, the study id -- of
    the studies LOPO later holds out (never their body-site labels). A strict version would
    retrain the encoder inside every LOPO fold (92x the cost).
  * removing study information also removes body-site information wherever the two are
    confounded: 65 of the 96 modelled studies sample a single body site.

Run from bodysite_xproject/:
    python experiments/dl_denoise_prototype.py --config config.yaml --inventory-only
    python experiments/dl_denoise_prototype.py --config config.yaml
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
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from data import load_dataset  # noqa: E402
from validate import audit_design  # noqa: E402
from ablation_unassigned import (append_checkpoint, keep_awake, load_checkpoint,  # noqa: E402
                                 run_condition)
from exclude_low_quality import MIN_ROWS, rank_config  # noqa: E402

VARIANTS = {"M0_plain_ae": {"adv": 0.0, "cond": False},
            "M1_adversary_l0.3": {"adv": 0.3, "cond": False},
            "M1_adversary_l1": {"adv": 1.0, "cond": False},
            "M2_study_conditioned_decoder": {"adv": 0.0, "cond": True}}
LATENT = 32


# ------------------------------------------------------------------------- inventory
def inventory(base, out):
    rows = []
    for rank in ["phylum", "order", "genus"]:
        X, meta = load_dataset(rank_config(base, rank))
        _, eligible = audit_design(meta, base["min_projects_per_site"])
        depth = X.sum(axis=1)
        nz = (X > 0).sum(axis=1)
        lab = meta.site_std.isin(eligible)
        rows.append({
            "rank": rank, "n_taxa": X.shape[1], "n_samples_with_counts": len(X),
            "n_studies": int(meta.project.nunique()),
            "n_labelled_eligible": int(lab.sum()),
            "n_other_unmapped_site": int((meta.site_std == "Other").sum()),
            "n_labelled_not_modelled": int((~lab & (meta.site_std != "Other")).sum()),
            "unlabelled_or_not_modelled": int((~lab).sum()),
            "depth_median": float(depth.median()),
            "depth_q25": float(depth.quantile(0.25)), "depth_q75": float(depth.quantile(0.75)),
            "sparsity_pct_zeros": round(100 * float((X.values == 0).mean()), 2),
            "nonzero_taxa_per_sample_median": float(nz.median()),
            "dense_float32_gb": round(X.shape[0] * X.shape[1] * 4 / 1e9, 2)})
        del X
    inv = pd.DataFrame(rows)
    inv.to_csv(out / "data_inventory.csv", index=False)
    print(inv.to_string(index=False))
    return inv


# ------------------------------------------------------------------------- models
class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class AE(nn.Module):
    def __init__(self, n_in, n_studies, cond=False, adv=0.0):
        super().__init__()
        self.cond, self.adv, self.n_studies = cond, adv, n_studies
        self.enc = nn.Sequential(nn.Linear(n_in, 512), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, LATENT))
        d_in = LATENT + (n_studies if cond else 0)
        self.dec = nn.Sequential(nn.Linear(d_in, 128), nn.ReLU(), nn.Linear(128, 512),
                                 nn.ReLU(), nn.Linear(512, n_in))
        self.disc = nn.Sequential(nn.Linear(LATENT, 128), nn.ReLU(),
                                  nn.Linear(128, n_studies)) if adv > 0 else None

    def forward(self, x, s):
        z = self.enc(x)
        d = torch.cat([z, nn.functional.one_hot(s, self.n_studies).float()], 1) if self.cond else z
        logits = self.disc(GradReverse.apply(z, self.adv)) if self.disc is not None else None
        return z, self.dec(d), logits


def train(x, s, n_studies, spec, epochs, batch, seed, log):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = AE(x.shape[1], n_studies, cond=spec["cond"], adv=spec["adv"])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    n = x.shape[0]
    proc = psutil.Process()
    peak = proc.memory_info().rss
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        tot_rec = tot_adv = 0.0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            xb, sb = x[idx], s[idx]
            _, rec, logits = model(xb, sb)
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
        log.append({"epoch": ep + 1, "recon_mse": tot_rec / n,
                    "adversary_ce": tot_adv / n if spec["adv"] > 0 else np.nan,
                    "seconds": round(time.time() - t0, 1)})
        print(f"    epoch {ep + 1:2d}  recon {tot_rec / n:.4f}"
              + (f"  adversary CE {tot_adv / n:.3f}" if spec["adv"] > 0 else "")
              + f"  ({time.time() - t0:.0f}s)")
    model.eval()
    return model, round(time.time() - t0, 1), peak


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out-dir", default="./outputs_dl")
    ap.add_argument("--inventory-only", action="store_true")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=512)
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)

    base = yaml.safe_load(open(args.config))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.inventory_only:
        inventory(base, out)
        return

    config = rank_config(base, "genus")
    seed = config.get("random_state", 42)
    torch.set_num_threads(psutil.cpu_count(logical=False) or 4)
    ckpt_path = out / "dl_checkpoint.jsonl"
    done = load_checkpoint(ckpt_path)

    X, meta = load_dataset(config)
    if len(X) < MIN_ROWS["genus"]:
        raise SystemExit(f"[dl] only {len(X)} genus samples -- cache looks truncated")
    _, eligible = audit_design(meta, config["min_projects_per_site"])
    lab = meta.site_std.isin(eligible).values
    studies = {p: i for i, p in enumerate(sorted(meta.project.unique()))}
    x = np.log1p(X.div(X.sum(axis=1), axis=0).values * 1e4).astype(np.float32)
    x_t = torch.from_numpy(x)
    s_t = torch.tensor(meta.project.map(studies).values, dtype=torch.long)
    meta_lab = meta[lab].reset_index(drop=True)
    print(f"[dl] pre-training on {len(x)} samples x {x.shape[1]} genera, {len(studies)} studies; "
          f"evaluating on {int(lab.sum())} labelled samples")

    keep_awake(True)
    rows, logs = [], []
    try:
        for name in args.variants:
            spec = VARIANTS[name]
            key = f"genus|{name}|{args.epochs}"
            if key in done:
                print(f"[dl] {name}: from checkpoint")
                rows.append(done[key]["row"])
                continue
            print(f"\n[dl] training {name} {spec}")
            log = []
            model, secs, peak = train(x_t, s_t, len(studies), spec, args.epochs, args.batch,
                                      seed, log)
            with torch.no_grad():
                z = torch.cat([model.enc(x_t[i:i + 4096]) for i in range(0, len(x_t), 4096)])
            Z = pd.DataFrame(z.numpy()[lab], columns=[f"z{i}" for i in range(LATENT)])
            row, _ = run_condition(Z, meta_lab, config, name, [], "none")
            row.update({"variant": name, "adversary_lambda": spec["adv"],
                        "study_conditioned_decoder": spec["cond"], "epochs": args.epochs,
                        "train_seconds": secs, "peak_rss_gb": round(peak / 1e9, 2),
                        "n_params": int(sum(p.numel() for p in model.parameters())),
                        "final_recon_mse": round(log[-1]["recon_mse"], 5)})
            append_checkpoint(ckpt_path, {"key": key, "row": row})
            rows.append(row)
            logs += [{"variant": name, **r} for r in log]
            pd.DataFrame(logs).to_csv(out / "dl_training_log.csv", index=False)
    finally:
        keep_awake(False)

    res = pd.DataFrame(rows)
    # references: raw genus (main.py) and ablation condition B at genus
    mj = json.loads(Path("outputs_genus/metrics.json").read_text())
    ref = [{"variant": "reference_raw_genus_4593", "lopo_balacc": round(mj["lopo_honest"]["pooled_balanced_accuracy"], 4),
            "lopo_macro_f1": round(mj["lopo_honest"]["pooled_macro_f1"], 4),
            "mixed_baseline": round(mj["mixed_kfold_baseline"]["balanced_accuracy"], 4),
            "study_control_acc": round(mj["project_fingerprint_control"]["accuracy"], 4)}]
    s = pd.read_csv("outputs_ablation_genus/ablation_summary.csv")
    b = s[(s.condition == "B_minus_unassigned") & (s.normalization == "none")].iloc[0]
    ref.append({"variant": "reference_ablation_B_genus", "lopo_balacc": b.lopo_balacc,
                "lopo_macro_f1": b.lopo_macro_f1, "mixed_baseline": b.mixed_baseline,
                "study_control_acc": b.study_control_acc})
    ref = pd.DataFrame(ref)
    ref["gap"] = (ref.mixed_baseline - ref.lopo_balacc).round(4)
    res = pd.concat([res, ref], ignore_index=True)
    raw = ref.iloc[0]
    res["meets_criterion"] = ((res.study_control_acc < raw.study_control_acc)
                              & (res.lopo_balacc >= raw.lopo_balacc))
    cols = ["variant", "adversary_lambda", "study_conditioned_decoder", "lopo_balacc",
            "lopo_macro_f1", "mixed_baseline", "gap", "study_control_acc", "meets_criterion",
            "train_seconds", "peak_rss_gb", "n_params", "final_recon_mse"]
    res = res[[c for c in cols if c in res.columns]]
    res.to_csv(out / "dl_results.csv", index=False)
    pd.set_option("display.width", 220)
    print("\n=== latent spaces vs raw genus ===")
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
