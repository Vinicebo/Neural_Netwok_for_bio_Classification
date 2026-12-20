"""DEBIAS-M (Austin et al., Nat Microbiol 2025) on the Human Microbiome Compendium.

Same design as compendium_model.py: target = UN SDG world region, folds by project, scored
samples capped per project (fixed draw, seed 42), metrics from the same code (validate.py).
Conditions, all on the same samples:
    A    raw genus counts into the random forest (baseline, rerun in THIS environment)
    D    DEBIAS-M: one learned multiplicative factor per (project, taxon), fitted with the region
         labels of the training projects. The corrected relative abundances go to the same forest.

Why a script of its own: the package wrapper DebiasMClassifier calls pl.Trainer with arguments
that Lightning 1.9.5 no longer accepts (checkpoint_callback, weights_summary), so
DEBIASM_multiclass_train_and_pred fails. Here the same model (debiasm.torch_functions.PL_DEBIASM),
the same initialisation (logistic regression on relative abundance) and the same early stopping
are driven with the current Trainer arguments. The package itself is not touched.

Per fold k (GroupKFold by project):
    1. Fit DEBIAS-M on the training projects (labels used). The held-out projects enter the batch
       similarity term without labels (transductive, as in the paper's own use and as the
       autoencoders in round 5).
    2. Correct every scored sample with the fold's weights: normalize(2**w[project] * x, L1).
    3. Random forest on corrected train -> predict corrected test   ("lopo_foldmodel_*").
       DEBIAS-M's own softmax head on the test projects             ("lopo_head_*").
The out-of-fold corrected matrix (each sample corrected by the fold where it was held out) feeds
validate.mixed_cv_baseline and validate.project_control, so the study control is read on features
whose project weights never saw that project's labels. "lopo_balacc" in the D row comes from
compendium_model.evaluate on that matrix; the clean number is lopo_foldmodel_balacc.

Training follows the package: minibatches of 16 (SklearnDataModule's default, which the package
never overrides), Adam lr 0.005, early stopping on a random 10% of the training samples
(patience 2, checked every 2 epochs), at least 25 epochs. The batch-similarity term is computed
by FastDebiasM (same loss, no Python loop; ~7.5x faster on the smoke run, same metrics).

Run with the DEBIAS-M environment, from bodysite_xproject/:
    C:/Users/vinic/venvs/debiasm/Scripts/python.exe experiments/debiasm_compendium.py --smoke
    C:/Users/vinic/venvs/debiasm/Scripts/python.exe experiments/debiasm_compendium.py --seeds 0 1 2 3 4
On 16 GB of RAM the study-control forest (275 classes) on the corrected matrix runs out of memory
in the same process that trained the 10 folds, even after freeing the models. The folds are saved
before that, so rerun the same command: the fresh process reads the folds and evaluates. Per seed:
    python experiments/debiasm_compendium.py --seeds 2 || python experiments/debiasm_compendium.py --seeds 2
and finish with --seeds 0 1 2 3 4 (all from the checkpoint) for the paired summary.

Reads outputs/round6/compendium/ (compendium_load.py). Writes <out-dir> (default
outputs/debiasm/compendium, smoke/ below it): debiasm_runs.csv (one row per condition and seed),
debiasm_paired.csv (D - A by seed), design.json, checkpoint.jsonl and folds/ (one file per
finished fold; the script resumes from both).
"""
import argparse
import gc
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import pytorch_lightning as pl  # noqa: E402
from pytorch_lightning.callbacks.early_stopping import EarlyStopping  # noqa: E402
from debiasm.pl_bolt_sklearn_module import SklearnDataModule  # noqa: E402
from debiasm.torch_functions import PL_DEBIASM  # noqa: E402

from validate import _rf  # noqa: E402
from ablation_seeds import seeded  # noqa: E402
from compendium_model import MIN_PROJECTS, evaluate  # noqa: E402
from ablation_unassigned import append_checkpoint, keep_awake, load_checkpoint  # noqa: E402
from scipy.stats import ttest_rel  # noqa: E402


class FastDebiasM(PL_DEBIASM):
    """PL_DEBIASM with the batch-similarity term computed without a Python loop.

    Same loss as the package: the original builds, per project a, mean(2**w[a] * X[a]) with a
    torch.where over all samples at every step. That equals 2**w[a] * mean(X[a]), and the mean of
    the raw counts never changes, so it is computed once. The sum of pairwise_distance(x1, a)
    over all pairs (which adds eps=1e-6 to the difference before the norm) is rebuilt from the
    Gram matrix in float64: ||d + eps||^2 = |d|^2 + 2 eps sum(d) + D eps^2.
    Checked against the package's own training_step in experiments/debiasm_loss_check.py.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert torch.equal(self.unique_bs, torch.arange(len(self.unique_bs))), \
            "batch ids must be 0..B-1"
        nb = len(self.unique_bs)
        sums = torch.zeros(nb, self.X.shape[1], dtype=torch.float64)
        sums.index_add_(0, self.bs, self.X.double())
        n = torch.bincount(self.bs, minlength=nb).double().unsqueeze(1)
        self.register_buffer("xmean", (sums / n).float())

    def similarity(self):
        x1 = F.normalize(torch.pow(2, self.batch_weights) * self.xmean, p=1).double()
        sq = (x1 * x1).sum(1)
        s = x1.sum(1)
        eps = 1e-6
        d2 = (sq[:, None] + sq[None, :] - 2 * x1 @ x1.T
              + 2 * eps * (s[:, None] - s[None, :]) + x1.shape[1] * eps * eps)
        return torch.sqrt(d2.clamp_min(0)).sum().float()

    def training_step(self, batch, batch_idx):
        x, y = batch
        x = x.view(x.size(0), -1)
        y_hat = self.forward(x)
        loss = self.prediction_loss(y_hat, y, reduction="sum")
        if self.batch_sim_str > 0:
            loss = loss + self.similarity() * self.batch_sim_str
        return {"loss": loss / float(x.size(0))}


def fit_debiasm(Xtr, ytr, Xte, n_classes, seed, strength=1e4, lr=0.005, min_epochs=25,
                max_epochs=200):
    """Xtr, Xte: first column = batch index (0..B-1 over train + test), rest = counts."""
    pl.seed_everything(seed, workers=False)
    n_batches = len(np.unique(np.concatenate([Xtr[:, 0], Xte[:, 0]])))
    # same scaling as debiasm.sklearn_functions.batch_weight_feature_and_nbatchpairs_scaling
    pairs = n_batches * (n_batches - 1) / 2
    sim = strength / (pairs * (Xtr.shape[1] - 1))

    base = LogisticRegression(max_iter=2500)
    base.fit(Xtr[:, 1:] / Xtr[:, 1:].sum(1, keepdims=True), ytr)
    model = FastDebiasM(X=torch.tensor(np.vstack((Xtr, Xte))), batch_sim_strength=sim,
                       input_dim=Xtr.shape[1] - 1, num_classes=n_classes,
                       batch_size=Xtr.shape[0], learning_rate=lr, l2_strength=0, w_l2=0)
    model.linear.weight.data = torch.tensor(base.coef_).float()
    dm = SklearnDataModule(Xtr, np.asarray(ytr, dtype=np.int64), val_split=0.1, test_split=0)
    trainer = pl.Trainer(logger=False, enable_checkpointing=False, enable_model_summary=False,
                         enable_progress_bar=False, check_val_every_n_epoch=2,
                         callbacks=[EarlyStopping(monitor="val_loss", mode="min", patience=2)],
                         min_epochs=min_epochs, max_epochs=max_epochs, accelerator="cpu")
    trainer.fit(model, train_dataloaders=dm.train_dataloader(), val_dataloaders=dm.val_dataloader())
    return model, int(trainer.current_epoch)


def correct(model, X):
    with torch.no_grad():
        x = torch.tensor(X)
        b, x = x[:, 0].long(), x[:, 1:]
        return F.normalize(torch.pow(2, model.batch_weights[b]) * x, p=1).numpy()


def score(y, pred, groups, min_test):
    sizes = pd.Series(groups).value_counts()
    m = np.isin(groups, sizes[sizes >= min_test].index)
    return (float(balanced_accuracy_score(y[m], pred[m].astype(str))),
            float(f1_score(y[m], pred[m].astype(str), average="macro")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--data-dir", default="outputs/round6/compendium")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--cap", type=int, default=200)
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--max-epochs", type=int, default=200)
    ap.add_argument("--smoke", action="store_true", help="30 projects, 1 seed, 3 folds, 20 trees")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)

    data = Path(args.data_dir)
    out = Path(args.out_dir or ("outputs/debiasm/compendium" + ("/smoke" if args.smoke else "")))
    out.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(open(args.config))
    min_projects, folds, seeds = MIN_PROJECTS, args.folds, args.seeds

    counts = sp.load_npz(data / "counts.npz")
    taxa = (data / "taxa.txt").read_text(encoding="utf-8").splitlines()
    meta = pd.read_csv(data / "meta.csv", low_memory=False)
    assert counts.shape == (len(meta), len(taxa))
    if args.smoke:   # same 30 projects as compendium_model.py --smoke
        rng = np.random.default_rng(0)
        known = meta[meta.region != "unknown"].project.unique()
        keep = meta.project.isin(rng.choice(known, 30, replace=False)).values
        counts, meta = counts[keep], meta[keep].reset_index(drop=True)
        min_projects, folds, seeds = 2, 3, seeds[:1]
        config["rf"] = {**config["rf"], "n_estimators": 20}

    per_region = meta[meta.region != "unknown"].groupby("region").project.nunique()
    regions = per_region[per_region >= min_projects].index
    labelled = meta[meta.region.isin(regions)]
    chosen = (labelled.groupby("project", group_keys=False)
              .apply(lambda d: d.sample(min(len(d), args.cap), random_state=42),
                     include_groups=False).index)
    ev = np.zeros(len(meta), dtype=bool)
    ev[chosen] = True
    meta_ev = meta[ev].reset_index(drop=True)
    X_ev = pd.DataFrame(counts[ev].toarray().astype(np.float32), columns=taxa)
    # DEBIAS-M cannot take an all-zero sample (L1 normalisation of the logistic init divides by 0)
    empty = X_ev.values.sum(1) == 0
    assert not empty.any(), f"{empty.sum()} samples without counts"

    y = meta_ev.region.values
    classes = sorted(set(y))
    y_int = np.array([classes.index(v) for v in y])
    groups = meta_ev.project.values
    batch = pd.factorize(groups)[0].astype(np.float32)
    Xb = np.column_stack([batch, X_ev.values]).astype(np.float32)
    min_test = config.get("min_test_samples", 25)
    print(f"[debiasm] {len(meta_ev)} samples, {len(set(groups))} projects, {len(classes)} regions, "
          f"{len(taxa)} taxa, folds={folds}", flush=True)
    (out / "design.json").write_text(json.dumps(
        {"n_samples": int(len(meta_ev)), "n_projects": len(set(groups)), "regions": classes,
         "n_taxa": len(taxa), "folds": folds, "max_epochs": args.max_epochs,
         "n_estimators": config["rf"]["n_estimators"], "smoke": args.smoke}, indent=2))

    ckpt = out / "checkpoint.jsonl"
    done = load_checkpoint(ckpt)
    fold_dir = out / "folds"
    fold_dir.mkdir(exist_ok=True)
    rows = []
    keep_awake(True)
    try:
        for seed in seeds:
            cfg = seeded(config, seed)
            if f"A|{seed}" in done:
                rows.append(done[f"A|{seed}"]["row"])
                print(f"[A] seed {seed}: from checkpoint")
            else:
                print(f"\n[A] seed {seed}", flush=True)
                rowA, _ = evaluate(X_ev, meta_ev, cfg, f"A/s{seed}", folds, min_projects)
                rowA.update({"seed": seed, "train_seconds": 0.0})
                append_checkpoint(ckpt, {"key": f"A|{seed}", "row": rowA})
                rows.append(rowA)
            if f"D|{seed}" in done:
                rows.append(done[f"D|{seed}"]["row"])
                print(f"[D] seed {seed}: from checkpoint")
                continue

            print(f"\n[D] seed {seed}", flush=True)
            oof = np.zeros((len(y), len(taxa)), dtype=np.float32)
            pred_rf = np.empty(len(y), dtype=object)
            pred_head = np.empty(len(y), dtype=object)
            epochs, secs = [], []
            for k, (tr, te) in enumerate(GroupKFold(n_splits=folds).split(Xb, y, groups)):
                f = fold_dir / f"s{seed}_k{k}.npz"
                if f.exists():   # fold finished in an earlier run
                    z = np.load(f, allow_pickle=True)
                    oof[te], pred_rf[te], pred_head[te] = z["oof"], z["rf"], z["head"]
                    epochs.append(int(z["epochs"]))
                    secs.append(float(z["secs"]))
                    print(f"  fold {k + 1}/{folds}: from checkpoint")
                    continue
                t1 = time.time()
                model, ep = fit_debiasm(Xb[tr], y_int[tr], Xb[te], len(classes), seed,
                                        max_epochs=args.max_epochs)
                Z = correct(model, Xb)
                oof[te] = Z[te]
                pred_rf[te] = _rf(cfg).fit(Z[tr], y[tr]).predict(Z[te])
                with torch.no_grad():
                    head = model.forward(torch.tensor(Xb[te])).argmax(1).numpy()
                pred_head[te] = np.array(classes, dtype=object)[head]
                epochs.append(ep)
                secs.append(time.time() - t1)
                np.savez(f, oof=oof[te], rf=pred_rf[te], head=pred_head[te], epochs=ep,
                         secs=secs[-1])
                print(f"  fold {k + 1}/{folds}: epochs={ep} train={len(tr)} test={len(te)} "
                      f"head_acc={np.mean(pred_head[te] == y[te]):.3f} "
                      f"rf_acc={np.mean(pred_rf[te] == y[te]):.3f} ({secs[-1]:.0f}s)",
                      flush=True)
            # the study control forest (275 classes) needs the memory the fold models held
            model = Z = None
            gc.collect()
            rf_b, rf_f = score(y, pred_rf, groups, min_test)
            hd_b, hd_f = score(y, pred_head, groups, min_test)
            rowD, _ = evaluate(pd.DataFrame(oof, columns=taxa), meta_ev, cfg, f"D/s{seed}",
                               folds, min_projects)
            rowD.update({"seed": seed, "train_seconds": round(sum(secs), 1),
                         "lopo_foldmodel_balacc": round(rf_b, 4),
                         "lopo_foldmodel_macro_f1": round(rf_f, 4),
                         "lopo_head_balacc": round(hd_b, 4),
                         "lopo_head_macro_f1": round(hd_f, 4),
                         "epochs_mean": float(np.mean(epochs))})
            append_checkpoint(ckpt, {"key": f"D|{seed}", "row": rowD})
            rows.append(rowD)
            print(f"  [D] lopo_foldmodel={rf_b:.3f} (F1 {rf_f:.3f})  "
                  f"head={hd_b:.3f} (F1 {hd_f:.3f})", flush=True)
            summarise(rows, out)
    finally:
        keep_awake(False)
    summarise(rows, out)


def summarise(rows, out):
    """debiasm_runs.csv, and debiasm_paired.csv: D - A per seed. D's LOPO is the fold-model one
    (lopo_foldmodel_*) set against A's lopo_*; the other metrics are read as named."""
    runs = pd.DataFrame(rows)
    runs.to_csv(out / "debiasm_runs.csv", index=False)
    a = runs[runs.condition.str.startswith("A/")].set_index("seed")
    d = runs[runs.condition.str.startswith("D/")].set_index("seed")
    common = a.index.intersection(d.index)
    pairs = [("lopo_foldmodel_balacc", "lopo_balacc", 1),
             ("lopo_foldmodel_macro_f1", "lopo_macro_f1", 1),
             ("lopo_head_balacc", "lopo_balacc", 1),
             ("lopo_balacc", "lopo_balacc", 1),
             ("study_control_acc", "study_control_acc", -1),
             ("country_control_acc", "country_control_acc", -1),
             ("mixed_baseline", "mixed_baseline", 0), ("gap", "gap", -1)]
    paired = []
    for md, ma, sign in pairs:
        if len(common) == 0:
            break
        diff = (d.loc[common, md] - a.loc[common, ma]).astype(float)
        paired.append({"metric_D": md, "metric_A": ma, "n_seeds": len(common),
                       "A_mean": round(a.loc[common, ma].mean(), 4),
                       "D_mean": round(d.loc[common, md].mean(), 4),
                       "diff_mean": round(diff.mean(), 4),
                       "diff_sd": round(diff.std(ddof=1), 4) if len(common) > 1 else None,
                       "n_seeds_D_better": int((np.sign(diff) == sign).sum()) if sign else None,
                       "paired_t_p": round(float(ttest_rel(d.loc[common, md],
                                                           a.loc[common, ma]).pvalue), 4)
                       if len(common) > 1 else None})
    paired = pd.DataFrame(paired)
    paired.to_csv(out / "debiasm_paired.csv", index=False)
    cols = ["condition", "lopo_balacc", "lopo_foldmodel_balacc", "lopo_head_balacc",
            "mixed_baseline", "gap", "study_control_acc", "country_control_acc", "train_seconds"]
    print("\n" + runs[[c for c in cols if c in runs]].to_string(index=False))
    if len(paired):
        print(paired.to_string(index=False))


if __name__ == "__main__":
    main()
