"""PCA(32) on the Compendium, paired with raw genus (A) and DEBIAS-M (D) on the same folds.

Standing-comparator test of 12/12/2026 (CLAUDE.md "Standing comparators"). Target: world region.
Samples: the 37,492 drawn by debiasm_compendium.py (at most 200 per project, seed 42); LOPO is
scored on the 37,378 in projects with >= 25 drawn samples. Folds: the frozen partition
outputs/round6/compendium/folds_groupkfold10.csv (experiments/compendium_folds.py), which is the
partition of the saved DEBIAS-M runs, so D pairs by seed from outputs/debiasm/compendium/.

Arms (same random forest as everywhere, config.yaml, seeded by ablation_seeds.seeded):
    A   raw genus counts, 1,466 taxa. Rerun here as the gate: its LOPO, mixed and study control
        must equal debiasm_runs.csv A/s<seed> within 0.001, or the run stops.
    P0  PCA(32) of log1p(counts / depth x 10^4), fit once on the 93,612 pre-training samples
        (every filtered stool sample, no labels). Transductive, like M0/M2 and PRIME's P0.
    P1  Pipeline(PCA(32), forest) on the same input, fit inside every fold on its training
        samples only. Inductive.

Criterion, fixed before running (the DEBIAS-M rule of 28/11): an arm helps if, against A,
  1. the study control falls by >= 0.02 on average and is lower in >= 4 of 5 seeds, and
  2. region LOPO balanced accuracy falls by <= 0.01 on average.
The comparison with D is descriptive: D - A and arm - A on both metrics, by seed.

Metrics (CLAUDE.md): LOPO and mixed accuracy, balanced accuracy, weighted F1, macro F1, micro F1;
study control accuracy and balanced accuracy. Per-sample LOPO predictions are saved.

Outputs (outputs/compendium_linear/, smoke/ with --smoke): runs.csv, paired.csv, verdict.csv,
design.json, predictions/<arm>_s<seed>.csv.gz, checkpoint.jsonl (resumes only rows whose design
signature matches).

Run from bodysite_xproject/ (main environment):
    python experiments/compendium_linear.py --smoke
    python experiments/compendium_linear.py --arms A P0 P1 --seeds 0 1 2 3 4
"""
import argparse
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import yaml
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from ablation_seeds import seeded  # noqa: E402
from ablation_unassigned import keep_awake  # noqa: E402
from compendium_folds import drawn_samples  # noqa: E402

DATA = Path("outputs/round6/compendium")
LATENT = 32
GATE_TOL = 0.001
METRICS = ["lopo_accuracy", "lopo_balacc", "lopo_f1_weighted", "lopo_macro_f1", "lopo_micro_f1",
           "mixed_accuracy", "mixed_balacc", "mixed_f1_weighted", "mixed_macro_f1",
           "mixed_micro_f1", "study_control_acc", "study_control_balacc"]


def log1p_cp10k(x):
    x = np.asarray(x, dtype=np.float32).copy()
    x /= x.sum(axis=1, dtype=np.float64, keepdims=True).astype(np.float32)
    x *= 1e4
    np.log1p(x, out=x)
    return x


def make_model(cfg, arm):
    rf = RandomForestClassifier(**cfg["rf"])
    if arm == "P1":
        return make_pipeline(PCA(LATENT, svd_solver="randomized", random_state=0), rf)
    return rf


def lean_predict(cfg, arm, Xtr, ytr, Xte, batch=20):
    """make_model(cfg, arm).fit(Xtr, ytr).predict(Xte), holding `batch` trees at a time.

    The study control has ~260 classes, and its 200-tree forest holds 8.2 GB of trees on the
    Compendium (measured 12/12/2026), more than this machine has free. warm_start grows the same
    trees as one fit: the forest's generator skips one draw per tree already there. Each batch's
    probabilities are summed and its trees replaced by placeholders; the forest's prediction is
    the argmax of the summed probabilities, as RandomForestClassifier.predict.
    """
    if arm == "P1":
        pca = PCA(LATENT, svd_solver="randomized", random_state=0)
        Xtr, Xte = pca.fit_transform(Xtr), pca.transform(Xte)
    n = cfg["rf"]["n_estimators"]
    rf = RandomForestClassifier(**{**cfg["rf"], "n_estimators": min(batch, n), "warm_start": True})
    proba = 0
    while True:
        before = len(getattr(rf, "estimators_", []))
        with warnings.catch_warnings():   # "balanced" + warm_start: same data every batch
            warnings.simplefilter("ignore", UserWarning)
            rf.fit(Xtr, ytr)
        proba = proba + sum(t.predict_proba(Xte) for t in rf.estimators_[before:])
        rf.estimators_[before:] = [None] * (len(rf.estimators_) - before)
        if len(rf.estimators_) >= n:
            break
        rf.set_params(n_estimators=min(len(rf.estimators_) + batch, n))
    return rf.classes_.take(np.argmax(proba, axis=1))


def scores(y, pred, prefix):
    pred = pred.astype(str)
    return {f"{prefix}_accuracy": accuracy_score(y, pred),
            f"{prefix}_balacc": balanced_accuracy_score(y, pred),
            f"{prefix}_f1_weighted": f1_score(y, pred, average="weighted"),
            f"{prefix}_macro_f1": f1_score(y, pred, average="macro"),
            f"{prefix}_micro_f1": f1_score(y, pred, average="micro")}


def control(X, labels, cfg, arm, min_samples=40):
    """validate.project_control with the arm's model, for any label: accuracy, balanced accuracy
    and the number of labels with >= min_samples samples."""
    labels = np.asarray(labels)
    big = pd.Series(labels).value_counts()
    m = np.isin(labels, big[big >= min_samples].index)
    skf3 = StratifiedKFold(n_splits=3, shuffle=True, random_state=cfg["random_state"])
    pred = np.empty(m.sum(), dtype=object)
    Xm, lm = X[m], labels[m]
    for tr, te in skf3.split(Xm, lm):
        pred[te] = lean_predict(cfg, arm, Xm[tr], lm[tr], Xm[te])
    return (float(accuracy_score(labels[m], pred)),
            float(balanced_accuracy_score(labels[m], pred)), int((big >= min_samples).sum()))


def mixed_and_control(X, y, groups, cfg, arm):
    """validate.mixed_cv_baseline and validate.project_control on one feature matrix."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=cfg["random_state"])
    mixed = cross_val_predict(make_model(cfg, arm), X, y, cv=skf)
    row = scores(y, mixed, "mixed")
    (row["study_control_acc"], row["study_control_balacc"],
     row["study_control_projects"]) = control(X, groups, cfg, arm)
    return row


def evaluate(X, y, groups, fold, scored, cfg, arm):
    """LOPO on the frozen folds, then validate.mixed_cv_baseline and validate.project_control
    repeated with the arm's model and with their predictions kept."""
    pred = np.empty(len(y), dtype=object)
    for k in np.unique(fold):
        te = fold == k
        pred[te] = make_model(cfg, arm).fit(X[~te], y[~te]).predict(X[te])
    row = scores(y[scored], pred[scored], "lopo")
    row.update(mixed_and_control(X, y, groups, cfg, arm))
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, pred


def load(smoke):
    counts = sp.load_npz(DATA / "counts.npz")
    meta = pd.read_csv(DATA / "meta.csv", low_memory=False)
    folds = pd.read_csv(DATA / "folds_groupkfold10.csv")
    ev = drawn_samples(meta)
    assert (ev["sample"].values == folds["sample"].values).all(), "folds file does not match the draw"
    rows = meta.reset_index().merge(folds[["sample"]], on="sample")["index"].values
    assert (meta["sample"].values[rows] == folds["sample"].values).all()
    if smoke:   # 3 folds' worth of projects, so every step runs quickly
        keep = folds.fold.isin([0, 1, 2]).values
        folds, rows = folds[keep].reset_index(drop=True), rows[keep]
    return counts, meta, folds, rows


def signature(folds, cfg):
    blob = json.dumps({"samples": int(len(folds)), "folds": folds.fold.tolist()[:50],
                       "fold_sizes": folds.fold.value_counts().sort_index().tolist(),
                       "rf": cfg["rf"], "metrics": METRICS, "latent": LATENT}, sort_keys=True)
    return hashlib.md5(blob.encode()).hexdigest()[:12]


def summarise(out, smoke):
    runs = pd.read_csv(out / "runs.csv")
    ref = pd.read_csv("outputs/debiasm/compendium/debiasm_runs.csv")
    ref["arm"] = ref.condition.str.split("/").str[0]
    d = ref[ref.arm == "D"].set_index("seed")
    a = runs[runs.arm == "A"].set_index("seed")
    rows, verdict = [], []
    for arm in [x for x in runs.arm.unique() if x != "A"] + (["D"] if not smoke else []):
        if arm == "D":
            g = pd.DataFrame({"lopo_balacc": d.lopo_foldmodel_balacc,
                              "study_control_acc": d.study_control_acc})
        else:
            g = runs[runs.arm == arm].set_index("seed")
        common = g.index.intersection(a.index)
        if len(common) == 0:
            continue
        dl = g.loc[common, "lopo_balacc"] - a.loc[common, "lopo_balacc"]
        dc = g.loc[common, "study_control_acc"] - a.loc[common, "study_control_acc"]
        for s in common:
            rows.append({"arm": arm, "seed": s, "d_lopo_balacc": round(dl[s], 4),
                         "d_study_control_acc": round(dc[s], 4)})
        ok1 = dc.mean() <= -0.02 and (dc < 0).sum() >= min(4, len(common))
        ok2 = dl.mean() >= -0.01
        verdict.append({"arm": arm, "n_seeds": len(common),
                        "d_lopo_mean": round(dl.mean(), 4), "d_lopo_sd": round(dl.std(ddof=1), 4),
                        "d_control_mean": round(dc.mean(), 4), "d_control_sd": round(dc.std(ddof=1), 4),
                        "seeds_control_lower": int((dc < 0).sum()),
                        "criterion_1_control": ok1, "criterion_2_lopo": ok2,
                        "helps": bool(ok1 and ok2)})
    pd.DataFrame(rows).to_csv(out / "paired.csv", index=False)
    v = pd.DataFrame(verdict)
    v.to_csv(out / "verdict.csv", index=False)
    summ = runs.groupby("arm")[METRICS].agg(["mean", "std"]).round(4)
    summ.columns = [f"{m}_{s}" for m, s in summ.columns]
    summ.to_csv(out / "summary.csv")
    print(v.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--arms", nargs="+", default=["A", "P0", "P1"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--smoke", action="store_true", help="3 folds of projects, 20 trees, seed 0")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    config = yaml.safe_load(open(args.config))
    seeds = args.seeds
    if args.smoke:
        config["rf"] = {**config["rf"], "n_estimators": 20}
        seeds = seeds[:1]
    out = Path("outputs/compendium_linear") / ("smoke" if args.smoke else "")
    (out / "predictions").mkdir(parents=True, exist_ok=True)

    counts, meta, folds, rows = load(args.smoke)
    y, groups, fold = folds.region.values, folds.project.values, folds.fold.values
    scored = folds.scored.values
    sig = signature(folds, config)
    (out / "design.json").write_text(json.dumps(
        {"n_samples": int(len(folds)), "n_scored": int(scored.sum()),
         "n_projects": int(folds.project.nunique()), "n_pretrain": int(counts.shape[0]),
         "n_taxa": int(counts.shape[1]), "folds_file": str(DATA / "folds_groupkfold10.csv"),
         "signature": sig, "criterion": "helps if study control -0.02 (mean, >=4/5 seeds lower) "
         "and region LOPO balanced accuracy -0.01 at most, against A", "smoke": args.smoke},
        indent=2))

    ckpt = out / "checkpoint.jsonl"
    done = {}
    if ckpt.exists():
        for line in ckpt.read_text().splitlines():
            r = json.loads(line)
            if r.get("signature") == sig:
                done[f"{r['arm']}|{r['seed']}"] = r
    gate = pd.read_csv("outputs/debiasm/compendium/debiasm_runs.csv").set_index("condition")

    x_raw = counts[rows].toarray().astype(np.float32)
    feats = {}
    if "P0" in args.arms:
        t0 = time.time()
        pca = PCA(LATENT, svd_solver="randomized", random_state=0)
        pca.fit(log1p_cp10k(counts.toarray()) if not args.smoke else log1p_cp10k(x_raw))
        feats["P0"] = pca.transform(log1p_cp10k(x_raw)).astype(np.float32)
        print(f"[P0] PCA fit on {counts.shape[0] if not args.smoke else len(rows)} samples, "
              f"explained variance {pca.explained_variance_ratio_.sum():.3f} ({time.time()-t0:.0f}s)")
    if "P1" in args.arms:
        feats["P1"] = log1p_cp10k(x_raw)
    feats["A"] = x_raw

    keep_awake(True)
    try:
        for seed in seeds:
            cfg = seeded(config, seed)
            for arm in args.arms:
                key = f"{arm}|{seed}"
                if key in done:
                    print(f"[{key}] from checkpoint")
                    continue
                t0 = time.time()
                row, pred = evaluate(feats[arm], y, groups, fold, scored, cfg, arm)
                row.update({"arm": arm, "seed": seed, "seconds": round(time.time() - t0, 1),
                            "signature": sig})
                print(f"[{key}] LOPO bal {row['lopo_balacc']:.4f} acc {row['lopo_accuracy']:.4f} "
                      f"control {row['study_control_acc']:.4f} ({row['seconds']:.0f}s)")
                if arm == "A" and not args.smoke:
                    g = gate.loc[f"A/s{seed}"]
                    gaps = {"lopo_balacc": row["lopo_balacc"] - g.lopo_balacc,
                            "mixed_balacc": row["mixed_balacc"] - g.mixed_baseline,
                            "study_control_acc": row["study_control_acc"] - g.study_control_acc}
                    bad = {k: round(v, 4) for k, v in gaps.items() if abs(v) > GATE_TOL}
                    if bad:
                        sys.exit(f"[gate] A seed {seed} differs from debiasm_runs.csv: {bad}")
                    print(f"[gate] A seed {seed} matches debiasm_runs.csv within {GATE_TOL}")
                pd.DataFrame({"sample": folds["sample"], "fold": fold, "scored": scored,
                              "region": y, "pred": pred}).to_csv(
                    out / "predictions" / f"{arm}_s{seed}.csv.gz", index=False)
                with open(ckpt, "a") as fh:
                    fh.write(json.dumps(row) + "\n")
                done[key] = row
    finally:
        keep_awake(False)
    runs = pd.DataFrame([r for r in done.values()])
    runs.to_csv(out / "runs.csv", index=False)
    summarise(out, args.smoke)


if __name__ == "__main__":
    main()
