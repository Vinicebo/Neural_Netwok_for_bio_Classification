"""DEBIAS-M on PRIME (body site), beside raw genus (A) and PCA(32) on the same folds and seeds.

Test T4 of "Code audit and test plan" (README, 12/12/2026). Same method as
debiasm_compendium.py (FastDebiasM, package defaults, transductive similarity term over the
counts and study ids of every sample, never the held-out labels). Batches are the 96 studies.

Folds: the frozen 10-fold partition by study of outputs/phase0/proxy_folds.csv
(eval_tools.proxy_folds, StratifiedGroupKFold, seed 0), the proxy that the README's
"k-fold against leave-one-out" check found within 0.005 of LOPO for A. One leave-one-study-out
DEBIAS-M fit per study (92) would cost about ten times more. Scored samples: projects with >= 25
samples, as LOPO. The American Gut Project is in fold 9 with 10 other studies.

Arms (genus, 47,382 samples, 4,593 taxa; forest from config.yaml, seeded by seed):
    A   raw counts.
    P0  PCA(32) of log1p(counts / depth x 10^4), fit on all 52,826 PRIME samples
        (outputs/linear_controls/latents/P0.npy).
    P1  Pipeline(PCA(32), forest) on that input, fit inside each fold.
    D   DEBIAS-M fit per fold; the forest on the corrected training rows predicts the corrected
        test rows ("kfold_*", the criterion metric); DEBIAS-M's own head is "head_*". The
        out-of-fold corrected matrix feeds the mixed 5-fold and the study control.

Criterion, fixed before running (the rule of 28/11): D helps if, against A, the study control
falls by >= 0.02 on average and is lower in >= 4 of 5 seeds, and k-fold balanced accuracy falls
by <= 0.01 on average. Expectation written beforehand (28/11): the similarity term erases body
site, so LOPO falls.

Memory (16 GB machine): the logistic init reads a sparse matrix (lbfgs on dense float64 would
take 1.6 GB), the corrected matrix is built in chunks, and the 87-class study-control forest is
grown 20 trees at a time (compendium_linear.lean_predict, identical predictions).

Outputs (outputs/debiasm/prime/, smoke/ with --smoke): runs.csv, summary.csv, paired.csv,
verdict.csv, design.json, checkpoint.jsonl, predictions/, folds/s<seed>_k<k>.npz (with the
sample ids of the fold, so a resume can check its rows).

The DEBIAS-M environment has no `requests`, which the PRIME loader imports, so the main
environment first exports the genus table (--export-input: input/counts.npz, input/meta.csv).
That also keeps the input identical to the one A and PCA read elsewhere.

Run from bodysite_xproject/:
    python experiments/debiasm_prime.py --export-input [--smoke]
    C:/Users/vinic/venvs/debiasm/Scripts/python.exe experiments/debiasm_prime.py --smoke
    C:/Users/vinic/venvs/debiasm/Scripts/python.exe experiments/debiasm_prime.py --seeds 0 1 2 3 4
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
import scipy.sparse as sp
import torch
import torch.nn.functional as F
import yaml
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from ablation_seeds import seeded  # noqa: E402
from ablation_unassigned import keep_awake  # noqa: E402
from compendium_linear import evaluate, make_model, scores  # noqa: E402
from exclude_low_quality import rank_config  # noqa: E402
from linear_controls import log1p_cp10k_float32  # noqa: E402

ARMS = ["A", "P0", "P1"]


def fit_debiasm(Xb_tr, y_tr, Xb_te, n_classes, seed, min_epochs=25, max_epochs=200,
                strength=1e4, lr=0.005):
    """debiasm_compendium.fit_debiasm with less memory: sparse logistic init, no extra copies.
    Xb_*: first column = batch index (0..B-1 over all samples), rest = counts."""
    assert len(np.unique(y_tr)) == n_classes, "a training fold lacks a class: the init would mis-map"
    # DEBIAS-M environment only (pytorch_lightning); --export-input runs in the main one
    from debiasm_compendium import EarlyStopping, FastDebiasM, SklearnDataModule, pl
    pl.seed_everything(seed, workers=False)
    n_batches = len(np.unique(np.concatenate([Xb_tr[:, 0], Xb_te[:, 0]])))
    pairs = n_batches * (n_batches - 1) / 2
    sim = strength / (pairs * (Xb_tr.shape[1] - 1))
    rel = sp.csr_matrix(Xb_tr[:, 1:])
    rel = sp.diags(1.0 / np.asarray(rel.sum(1)).ravel()) @ rel
    base = LogisticRegression(max_iter=2500).fit(rel, y_tr)
    del rel
    model = FastDebiasM(X=torch.from_numpy(np.vstack((Xb_tr, Xb_te))), batch_sim_strength=sim,
                       input_dim=Xb_tr.shape[1] - 1, num_classes=n_classes,
                       batch_size=Xb_tr.shape[0], learning_rate=lr, l2_strength=0, w_l2=0)
    model.linear.weight.data = torch.tensor(base.coef_).float()
    dm = SklearnDataModule(Xb_tr, np.asarray(y_tr, dtype=np.int64), val_split=0.1, test_split=0)
    trainer = pl.Trainer(logger=False, enable_checkpointing=False, enable_model_summary=False,
                         enable_progress_bar=False, check_val_every_n_epoch=2,
                         callbacks=[EarlyStopping(monitor="val_loss", mode="min", patience=2)],
                         min_epochs=min_epochs, max_epochs=max_epochs, accelerator="cpu")
    trainer.fit(model, train_dataloaders=dm.train_dataloader(), val_dataloaders=dm.val_dataloader())
    return model, int(trainer.current_epoch)


def correct(model, Xb, chunk=4096):
    """normalize(2**w[batch] * x, L1) for every row, as debiasm_compendium.correct, in chunks."""
    out = np.empty((len(Xb), Xb.shape[1] - 1), dtype=np.float32)
    with torch.no_grad():
        w = torch.pow(2, model.batch_weights)
        for i in range(0, len(Xb), chunk):
            x = torch.from_numpy(Xb[i:i + chunk])
            out[i:i + chunk] = F.normalize(w[x[:, 0].long()] * x[:, 1:], p=1).numpy()
    return out


def run_d(seed, cfg, Xb, y, groups, fold, scored, sample_id, classes, fold_dir, args):
    y_int = np.searchsorted(classes, y)
    oof = np.zeros((len(y), Xb.shape[1] - 1), dtype=np.float32)
    pred_rf = np.empty(len(y), dtype=object)
    pred_head = np.empty(len(y), dtype=object)
    epochs, secs = [], []
    for k in np.unique(fold):
        te = fold == k
        tr = ~te
        f = fold_dir / f"s{seed}_k{k}.npz"
        if f.exists():
            z = np.load(f, allow_pickle=True)
            assert (z["sample_id"] == sample_id[te]).all(), f"{f} holds other samples"
            oof[te], pred_rf[te], pred_head[te] = z["oof"], z["rf"], z["head"]
            epochs.append(int(z["epochs"]))
            secs.append(float(z["secs"]))
            print(f"  fold {k}: from checkpoint", flush=True)
            continue
        t0 = time.time()
        model, ep = fit_debiasm(Xb[tr], y_int[tr], Xb[te], len(classes), seed,
                                min_epochs=args.min_epochs, max_epochs=args.max_epochs)
        Z = correct(model, Xb)
        oof[te] = Z[te]
        pred_rf[te] = make_model(cfg, "A").fit(Z[tr], y[tr]).predict(Z[te])
        with torch.no_grad():
            head = model.forward(torch.from_numpy(Xb[te])).argmax(1).numpy()
        pred_head[te] = np.asarray(classes, dtype=object)[head]
        del model, Z
        gc.collect()
        epochs.append(ep)
        secs.append(time.time() - t0)
        np.savez(f, sample_id=sample_id[te], oof=oof[te], rf=pred_rf[te], head=pred_head[te],
                 epochs=ep, secs=secs[-1])
        print(f"  fold {k}: epochs={ep} train={tr.sum()} test={te.sum()} "
              f"rf_acc={np.mean(pred_rf[te] == y[te]):.3f} head_acc={np.mean(pred_head[te] == y[te]):.3f} "
              f"({secs[-1]:.0f}s)", flush=True)
    row = scores(y[scored], pred_rf[scored], "kfold")
    row.update(scores(y[scored], pred_head[scored], "head"))
    # mixed 5-fold and study control on the out-of-fold corrected matrix; its "lopo_*" (forest on
    # that matrix, same folds) saw test labels through the fold models, so it is dropped
    ev, _ = evaluate(oof, y, groups, fold, scored, cfg, "A")
    row.update({k: v for k, v in ev.items() if not k.startswith("lopo_")})
    row = {k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in row.items()}
    row.update({"train_seconds": round(sum(secs), 1), "epochs_mean": float(np.mean(epochs))})
    preds = pd.DataFrame({"sample_id": sample_id, "fold": fold, "scored": scored, "site_true": y,
                          "pred_rf": pred_rf, "pred_head": pred_head})
    return row, preds


def summarise(out, smoke):
    runs = pd.read_csv(out / "runs.csv")
    a = runs[runs.arm == "A"].set_index("seed")
    paired, verdict = [], []
    for arm in [x for x in runs.arm.unique() if x != "A"]:
        g = runs[runs.arm == arm].set_index("seed")
        common = g.index.intersection(a.index)
        dl = g.loc[common, "kfold_balacc"] - a.loc[common, "kfold_balacc"]
        dc = g.loc[common, "study_control_acc"] - a.loc[common, "study_control_acc"]
        paired += [{"arm": arm, "seed": s, "d_kfold_balacc": round(dl[s], 4),
                    "d_study_control_acc": round(dc[s], 4)} for s in common]
        ok1 = dc.mean() <= -0.02 and (dc < 0).sum() >= min(4, len(common))
        ok2 = dl.mean() >= -0.01
        verdict.append({"arm": arm, "n_seeds": len(common), "d_kfold_mean": round(dl.mean(), 4),
                        "d_kfold_sd": round(dl.std(ddof=1), 4), "d_control_mean": round(dc.mean(), 4),
                        "d_control_sd": round(dc.std(ddof=1), 4),
                        "seeds_control_lower": int((dc < 0).sum()), "criterion_1_control": ok1,
                        "criterion_2_kfold": ok2, "helps": bool(ok1 and ok2)})
    pd.DataFrame(paired).to_csv(out / "paired.csv", index=False)
    pd.DataFrame(verdict).to_csv(out / "verdict.csv", index=False)
    metrics = [c for c in runs.columns if c.startswith(("kfold_", "head_", "mixed_", "study_control_"))
               and runs[c].dtype.kind == "f"]
    summ = runs.groupby("arm")[metrics].agg(["mean", "std", "count"]).round(4)
    summ.columns = [f"{m}_{s}" for m, s in summ.columns]
    summ.to_csv(out / "summary.csv")
    print(pd.DataFrame(verdict).to_string(index=False))


def export_input(config, smoke, inp):
    """Main environment: write PRIME genus counts (all samples) and meta with the scored mask."""
    from paper_methods import load_prime
    X, meta, ev, _, _, _ = load_prime(SimpleNamespace(smoke=smoke), config)
    inp.mkdir(parents=True, exist_ok=True)
    sp.save_npz(inp / "counts.npz", sp.csr_matrix(X.to_numpy(dtype=np.float32)))
    meta.assign(ev=ev)[["sample_id", "project", "site_std", "ev"]].to_csv(inp / "meta.csv", index=False)
    print(f"[export] {X.shape[0]} x {X.shape[1]} -> {inp}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--arms", nargs="+", default=ARMS + ["D"])
    ap.add_argument("--min-epochs", type=int, default=25)
    ap.add_argument("--max-epochs", type=int, default=200)
    ap.add_argument("--export-input", action="store_true", help="main environment only")
    ap.add_argument("--smoke", action="store_true",
                    help="few studies (paper_methods.load_prime), 3 folds, seed 0, 20 trees, 2 epochs")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    config = yaml.safe_load(open(args.config))
    seeds = args.seeds
    if args.smoke:
        config["rf"] = {**config["rf"], "n_estimators": 20}
        seeds, args.min_epochs, args.max_epochs = seeds[:1], 1, 2
    out = Path("outputs/debiasm/prime") / ("smoke" if args.smoke else "")
    for d in ["predictions", "folds"]:
        (out / d).mkdir(parents=True, exist_ok=True)

    if args.export_input:
        export_input(config, args.smoke, out / "input")
        return
    cfg0 = rank_config(config, "genus")
    counts = sp.load_npz(out / "input" / "counts.npz").toarray()
    meta = pd.read_csv(out / "input" / "meta.csv")
    ev = meta.pop("ev").values.astype(bool)
    x_log = log1p_cp10k_float32(pd.DataFrame(counts, copy=False))
    p0 = None
    if "P0" in args.arms:
        p0 = (PCA(32, svd_solver="randomized", random_state=0).fit_transform(x_log) if args.smoke
              else np.load("outputs/linear_controls/latents/P0.npy"))
        assert len(p0) == len(ev)
        p0 = p0[ev].astype(np.float32)
    x_log = x_log[ev] if "P1" in args.arms else None
    counts = counts[ev]
    meta = meta[ev].reset_index(drop=True)
    assert (counts.sum(1) > 0).all(), "DEBIAS-M cannot take a sample without counts"

    if args.smoke:   # the smoke's studies are not all in the frozen design
        fold = pd.factorize(meta.project)[0] % 3
    else:
        pf = pd.read_csv("outputs/phase0/proxy_folds.csv").set_index("project").fold
        assert meta.project.isin(pf.index).all(), "a study is missing from proxy_folds.csv"
        fold = meta.project.map(pf).values.astype(int)
    y, groups, sample_id = meta.site_std.values, meta.project.values, meta.sample_id.values
    sizes = meta.project.value_counts()
    scored = meta.project.isin(sizes[sizes >= cfg0.get("min_test_samples", 25)].index).values
    classes = np.array(sorted(set(y)))
    print(f"[debiasm-prime] {len(meta)} samples, {meta.project.nunique()} studies, "
          f"{len(classes)} sites, {counts.shape[1]} taxa, {len(np.unique(fold))} folds, "
          f"scored {scored.sum()}; numpy {np.__version__}")
    (out / "design.json").write_text(json.dumps(
        {"n_samples": int(len(meta)), "n_studies": int(meta.project.nunique()),
         "n_scored": int(scored.sum()), "sites": classes.tolist(), "n_taxa": int(counts.shape[1]),
         "folds": "outputs/phase0/proxy_folds.csv" if not args.smoke else "smoke: 3 by study",
         "fold_sizes": pd.Series(fold).value_counts().sort_index().tolist(),
         "min_epochs": args.min_epochs, "max_epochs": args.max_epochs,
         "n_estimators": config["rf"]["n_estimators"], "smoke": args.smoke,
         "criterion": "D helps if study control -0.02 on average (>= 4/5 seeds lower) and k-fold "
                      "balanced accuracy -0.01 at most, against A"}, indent=2))

    ckpt = out / "checkpoint.jsonl"
    done = {}
    if ckpt.exists():
        for line in ckpt.read_text().splitlines():
            r = json.loads(line)
            done[f"{r['arm']}|{r['seed']}"] = r
    feats = {"A": counts, "P0": p0, "P1": x_log}

    def record(row, preds, arm, seed, t0):
        row.update({"arm": arm, "seed": seed, "seconds": round(time.time() - t0, 1)})
        preds.to_csv(out / "predictions" / f"{arm}_s{seed}.csv.gz", index=False)
        with open(ckpt, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        done[f"{arm}|{seed}"] = row
        print(f"[{arm}|{seed}] k-fold bal {row.get('kfold_balacc')} acc {row.get('kfold_accuracy')} "
              f"control {row['study_control_acc']} ({row['seconds']:.0f}s)", flush=True)

    keep_awake(True)
    try:
        for arm in [a for a in ARMS if a in args.arms]:     # cheap arms first, then free memory
            for seed in seeds:
                if f"{arm}|{seed}" in done:
                    continue
                t0 = time.time()
                row, pred = evaluate(feats[arm], y, groups, fold, scored, seeded(cfg0, seed), arm)
                row = {k.replace("lopo_", "kfold_"): v for k, v in row.items()}
                record(row, pd.DataFrame({"sample_id": sample_id, "fold": fold, "scored": scored,
                                          "site_true": y, "pred": pred}), arm, seed, t0)
        feats["P0"] = feats["P1"] = x_log = p0 = None
        gc.collect()
        if "D" in args.arms:
            Xb = np.column_stack([pd.factorize(groups)[0].astype(np.float32), counts])
            feats["A"] = counts = None
            gc.collect()
            for seed in seeds:
                if f"D|{seed}" in done:
                    continue
                print(f"\n[D] seed {seed}", flush=True)
                t0 = time.time()
                row, preds = run_d(seed, seeded(cfg0, seed), Xb, y, groups, fold, scored,
                                   sample_id, classes, out / "folds", args)
                record(row, preds, "D", seed, t0)
    finally:
        keep_awake(False)
    pd.DataFrame(done.values()).to_csv(out / "runs.csv", index=False)
    summarise(out, args.smoke)


if __name__ == "__main__":
    main()
