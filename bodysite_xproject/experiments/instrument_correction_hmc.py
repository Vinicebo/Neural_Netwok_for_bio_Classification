#!/usr/bin/env python3
"""Batch correction by sequencing instrument on the Human Microbiome Compendium (HMC).

Asked by Prof. Rosen on 9 Dec 2026: instead of correcting for project (DEBIAS-M), correct
for the instrument type (MiSeq, HiSeq, NovaSeq, ...), which has far fewer categories.

Two parts:
  1. AUDIT (--audit-only, needs --taxa and --meta): is the `instrument` field complete? Counts per
     category, how many projects and regions fall in each, how many projects mix instruments, and
     how strongly instrument and project are tied to world region (majority-label accuracy and the
     uncertainty coefficient U(R|F) = I(F;R)/H(R), as Prof. Rosen suggested on 8 Dec for
     project x region). If instrument barely predicts region, removing it should cost less
     region signal than removing project did.
  2. EVALUATION (test T5): the same design as the PCA and DEBIAS-M tests, so every method pairs
     with A and D by seed. Samples, genera and folds are the frozen ones of
     outputs/round6/compendium (37,492 drawn samples, 1,466 genera, folds_groupkfold10.csv;
     LOPO scored on the 37,378 samples of the 263 projects). Target world region, forest from
     config.yaml seeded per seed, study control as validate.project_control. Corrections are fit
     on the training folds only (instrument is metadata known at test time; region labels of test
     projects are never used). Mixed 5-fold and the two controls are read on the out-of-fold
     corrected matrix, so for fold-dependent corrections it mixes 10 fits.

Methods (--methods):
  raw                 genus counts (= A; gated against the saved A of debiasm_runs.csv)
  raw_clr             CLR of the counts (the fair baseline for the two CLR corrections)
  pca                 PCA(32) of CLR, fit on each training split, then the forest
  center_instrument   CLR, subtract each instrument's training mean (location only)
  combat_instrument   CLR, per-instrument location/scale adjustment (ComBat without the
                      empirical-Bayes shrinkage and without covariates, so no label leak)
                      Caveat for both, measured 14/12 (.audit/t5_zero_diag.py): 96% of the
                      entries are zeros, and shifting them per instrument writes the instrument
                      into the zeros, so the instrument control rises instead of falling.
  center_nonzero_instrument, combat_nonzero_instrument
                      the same two with statistics from the non-zero counts only, applied to those
                      entries only: a zero keeps its uncorrected CLR value (the idea MMUPHin uses
                      for zeros; this is not MMUPHin). A taxon with < 10 non-zeros of an
                      instrument in training is left uncorrected for it.
  debiasm_instrument  DEBIAS-M with batch = instrument (debiasm_compendium.fit_debiasm)
  debiasm_project     DEBIAS-M with batch = project (= D; reads the saved fold fits of
                      outputs/debiasm/compendium, gated against debiasm_runs.csv; no training)

Metrics: accuracy, balanced accuracy, weighted F1, macro F1, micro F1 (equals accuracy), plus
macro precision (balanced accuracy is the macro recall), each as mean +- sd over seeds; study control (forest that guesses the
project) and instrument control (the same forest and splits guessing the instrument family).

Success criterion, fixed BEFORE running (edit here, not after seeing results): a correction
"works" if, against raw genus,
  * the instrument control (balanced accuracy) drops by >= 0.02, and
  * region balanced accuracy drops by no more than 0.01,
  with the sign holding in at least 4 of the 5 seeds.
  Compare center/combat against raw_clr too: they work in CLR space, so part of any
  difference from raw counts is the CLR itself.

Run from bodysite_xproject/. Every method but debiasm_instrument runs in the main environment;
debiasm_instrument needs the DEBIAS-M one. Both write the same checkpoint, so run one after the
other:
    python experiments/instrument_correction_hmc.py --methods raw,raw_clr,pca,center_instrument,combat_instrument,center_nonzero_instrument,combat_nonzero_instrument,debiasm_project
    C:/Users/vinic/venvs/debiasm/Scripts/python.exe experiments/instrument_correction_hmc.py --methods debiasm_instrument
    python experiments/instrument_correction_hmc.py --smoke
    python experiments/instrument_correction_hmc.py --audit-only --taxa data/compendium/taxonomic_table.csv.gz --meta data/compendium/sample_metadata.tsv

Resume: rows and debiasm_instrument folds are reused from a previous run of the same data, forest,
instrument level and epochs, not of the same code; after a code change use a fresh --out.

Outputs (outputs/instrument_correction/): results_per_seed.csv, summary.csv, table_for_meeting.md,
confusion_seed0_<method>.csv, predictions/, folds/ (debiasm_instrument), checkpoint.jsonl.
"""
import argparse
import gc
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             precision_score, recall_score)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from ablation_seeds import seeded  # noqa: E402
from ablation_unassigned import keep_awake  # noqa: E402
from compendium_linear import (control, load, make_model, mixed_and_control, scores,  # noqa: E402
                               signature)

D_DIR = Path("outputs/debiasm/compendium")
GATE_TOL = 0.001
SUCCESS = {"min_instrument_fp_drop": 0.02, "max_region_bacc_drop": 0.01, "min_seed_share": 0.8}
MISSING_TOKENS = {"", "nan", "none", "na", "n/a", "unspecified", "not applicable",
                  "missing", "unknown", "not collected", "illumina"}


# ----------------------------------------------------------------------------- loading
def find_col(df, candidates, required=True):
    low = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c.lower() in low:
            return low[c.lower()]
    if required:
        sys.exit(f"[load] none of the columns {candidates} found in metadata: {list(df.columns)}")
    return None


def instrument_family(s):
    t = str(s).strip().lower()
    if t in MISSING_TOKENS:
        return "Unspecified"
    # MiniSeq and BGISEQ come before iSeq: both names contain "iseq" (audit 12/12/2026 found
    # the 346 MiniSeq samples filed as iSeq).
    rules = [(r"novaseq", "NovaSeq"), (r"hiseq", "HiSeq"), (r"miseq", "MiSeq"),
             (r"nextseq", "NextSeq"), (r"miniseq", "MiniSeq"), (r"bgiseq|dnbseq|mgiseq", "BGI/MGI"),
             (r"iseq", "iSeq"), (r"genome analyzer|\bgaii", "Genome Analyzer"),
             (r"454|gs flx|gs junior", "454"), (r"ion |ion$|ion torrent|ion s5|ion pgm", "Ion Torrent"),
             (r"pacbio|sequel", "PacBio"),
             (r"minion|gridion|promethion|nanopore", "Nanopore")]
    for pat, fam in rules:
        if re.search(pat, t):
            return fam
    return "Other"


def load_metadata(path, region_col_arg=None):
    meta = pd.read_csv(path, sep="\t", dtype=str, low_memory=False)
    pcol = find_col(meta, ["project", "bioproject"])
    # The genus table's row key is PROJECT_SRR (run accession), not PROJECT_SRS: checked on
    # the local Zenodo copy (record 22035984, v1.1.2), where all 168,464 rows match
    # project_srr and none match project_srs.
    scol = find_col(meta, ["srr", "srs", "sample"])
    icol = find_col(meta, ["instrument", "instrument_model", "platform"])
    rcol = region_col_arg or find_col(meta, ["region", "world_region"])
    meta["key"] = meta[pcol].astype(str) + "_" + meta[scol].astype(str)
    out = pd.DataFrame({
        "key": meta["key"], "project": meta[pcol].astype(str),
        "instrument_raw": meta[icol].fillna("").astype(str).str.strip(),
        "region": meta[rcol].fillna("").astype(str).str.strip(),
    })
    out["instrument_model"] = out["instrument_raw"].where(
        ~out["instrument_raw"].str.lower().isin(MISSING_TOKENS), "Unspecified")
    out["instrument_family"] = out["instrument_raw"].map(instrument_family)
    out = out.drop_duplicates("key").set_index("key")
    print(f"[load] metadata: {len(out):,} samples; columns used: project={pcol}, "
          f"sample={scol}, instrument={icol}, region={rcol}")
    return out


def load_taxa(path, keep_keys, chunksize=5000):
    """Read the Compendium genus table (col 0 = row index, col 1 = PROJECT_SRR, rest = taxa),
    keeping only the requested samples, as float32."""
    keep = set(keep_keys)
    parts, header = [], None
    for chunk in pd.read_csv(path, chunksize=chunksize, low_memory=False):
        if header is None:
            header = list(chunk.columns)
            key_col = header[1]
            taxa_cols = header[2:]
        chunk = chunk[chunk[key_col].astype(str).isin(keep)]
        if len(chunk):
            m = chunk[taxa_cols].astype(np.float32)
            m.index = chunk[key_col].astype(str).values
            parts.append(m)
    X = pd.concat(parts)
    X = X[~X.index.duplicated()]
    X = X.loc[:, X.sum(axis=0) > 0]
    print(f"[load] taxa: {X.shape[0]:,} samples x {X.shape[1]:,} genera kept")
    return X


# ----------------------------------------------------------------------------- audit

def md_table(df, index=True):
    """Markdown table without the optional `tabulate` dependency."""
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in d.iterrows():
        out.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r.values) + " |")
    return "\n".join(out)

def entropy(counts):
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log2(p)).sum())


def mutual_info(a, b):
    ct = pd.crosstab(a, b).values.astype(float)
    n = ct.sum()
    pij = ct / n
    pi = pij.sum(1, keepdims=True)
    pj = pij.sum(0, keepdims=True)
    nz = pij > 0
    return float((pij[nz] * np.log2(pij[nz] / (pi @ pj)[nz])).sum())


def majority_label_scores(factor, region):
    df = pd.DataFrame({"f": factor.values, "r": region.values})
    maj = df.groupby("f")["r"].agg(lambda s: s.value_counts().idxmax())
    pred = df["f"].map(maj)
    return accuracy_score(df["r"], pred), balanced_accuracy_score(df["r"], pred)


def uncertainty_coefficient(factor, region, n_perm=0, seed=0):
    ixy = mutual_info(factor, region)
    hr = entropy(region.value_counts().values.astype(float))
    u = ixy / hr if hr > 0 else float("nan")
    p = None
    if n_perm:
        rng = np.random.default_rng(seed)
        r = region.values.copy()
        ge = 0
        for _ in range(n_perm):
            rng.shuffle(r)
            ge += mutual_info(factor, pd.Series(r)) >= ixy
        p = (ge + 1) / (n_perm + 1)
    return u, ixy, p


def audit(meta, out, n_perm):
    lines = ["# HMC instrument audit", ""]
    n = len(meta)
    miss = (meta.instrument_family == "Unspecified").sum()
    lines += [f"- Samples in the analysed set: {n:,}",
              f"- Projects: {meta.project.nunique():,}",
              f"- Instrument missing or unspecified: {miss:,} ({100*miss/n:.2f}%)",
              f"- Instrument field complete for {100*(n-miss)/n:.2f}% of samples", ""]

    for level in ["instrument_family", "instrument_model"]:
        g = meta.groupby(level)
        tab = pd.DataFrame({"samples": g.size(), "projects": g.project.nunique(),
                            "regions": g.region.nunique()}).sort_values("samples", ascending=False)
        tab["share_samples"] = (tab.samples / n).round(4)
        tab.to_csv(os.path.join(out, f"audit_{level}_counts.csv"))
        lines += [f"## Counts by {level}", "", md_table(tab), ""]

    per_proj = meta.groupby("project").instrument_family.nunique()
    lines += ["## Projects and instruments", "",
              f"- Projects with a single instrument family: {(per_proj == 1).sum():,} of {len(per_proj):,}",
              f"- Projects mixing instrument families: {(per_proj > 1).sum():,}", ""]

    ct = pd.crosstab(meta.instrument_family, meta.region)
    ct.to_csv(os.path.join(out, "audit_instrument_x_region.csv"))
    pd.crosstab(meta.project, meta.region).to_csv(os.path.join(out, "audit_project_x_region.csv"))
    lines += ["## Instrument family x region (samples)", "", md_table(ct), ""]

    rows = []
    for name, f in [("project", meta.project), ("instrument_family", meta.instrument_family),
                    ("instrument_model", meta.instrument_model)]:
        acc, bacc = majority_label_scores(f, meta.region)
        u, ixy, p = uncertainty_coefficient(f, meta.region, n_perm)
        rows.append({"factor": name, "levels": f.nunique(),
                     "majority_region_accuracy": round(acc, 3),
                     "majority_region_balanced_accuracy": round(bacc, 3),
                     "U(region|factor)": round(u, 3), "I_bits": round(ixy, 3),
                     "perm_p": p})
    u_ip, _, _ = uncertainty_coefficient(meta.project, meta.instrument_family)
    conf = pd.DataFrame(rows)
    conf.to_csv(os.path.join(out, "audit_confounding.csv"), index=False)
    lines += ["## How much each factor tells about region", "",
              md_table(conf, index=False), "",
              "U = I(F;R)/H(R): 0 = no information about region, 1 = determines region.",
              f"U(instrument family | project) = {u_ip:.3f} (1 = instrument is fully nested in project).",
              ""]
    with open(os.path.join(out, "audit.md"), "w") as fh:
        fh.write("\n".join(lines))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        share = ct.div(ct.sum(1), axis=0)
        fig, ax = plt.subplots(figsize=(1.2 * share.shape[1] + 3, 0.5 * share.shape[0] + 2))
        im = ax.imshow(share.values, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(share.shape[1]), share.columns, rotation=45, ha="right")
        ax.set_yticks(range(share.shape[0]), [f"{i} (n={ct.loc[i].sum():,})" for i in share.index])
        for i in range(share.shape[0]):
            for j in range(share.shape[1]):
                ax.text(j, i, f"{share.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
        ax.set_title("Region share within each instrument family")
        fig.colorbar(im, ax=ax, fraction=0.03)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "audit_instrument_x_region.png"), dpi=150)
        plt.close(fig)
    except Exception as e:  # plotting is optional
        print(f"[audit] heatmap skipped: {e}")
    print("\n".join(lines))
    return conf


# ----------------------------------------------------------------------------- transforms
def clr(X, pc=0.5):
    L = np.log(X + pc)
    return L - L.mean(axis=1, keepdims=True)


class BatchLocScale:
    """Per-batch location (and optionally scale) adjustment in CLR space, fit on training.
    Unseen batches at test time are left unshifted (counted in self.unseen).

    nonzero=True: the statistics come from the non-zero counts only and only those entries move.
    A zero keeps its uncorrected CLR value, and so does a taxon with fewer than min_n non-zero
    counts in that batch's training samples."""

    def __init__(self, scale, nonzero=False, min_n=10):
        self.scale, self.nonzero, self.min_n, self.unseen = scale, nonzero, min_n, 0

    def _moments(self, Z, nz):
        """Per-taxon mean, sd and which taxa to correct; nz limits them to non-zero counts."""
        if nz is None:
            return Z.mean(0), Z.std(0) + 1e-6, True
        n = nz.sum(0)
        k = np.maximum(n, 1)
        mu = (Z.sum(0, where=nz, dtype=np.float64) / k).astype(np.float32)
        var = ((Z - mu) ** 2).sum(0, where=nz, dtype=np.float64) / k
        return mu, np.sqrt(var).astype(np.float32) + 1e-6, n >= self.min_n

    def fit(self, X, batch):
        Z = clr(X)
        nz = X > 0 if self.nonzero else None
        self.mu, self.sd, _ = self._moments(Z, nz)
        self.stats = {}
        for b in np.unique(batch):
            m = batch == b
            if m.sum() >= self.min_n:
                self.stats[b] = self._moments(Z[m], nz[m] if self.nonzero else None)
        return self

    def transform(self, X, batch):
        Z = clr(X).astype(np.float32)
        for b in np.unique(batch):
            m = batch == b
            if b not in self.stats:
                self.unseen += int(m.sum())
                continue
            mu_b, sd_b, ok = self.stats[b]
            if self.scale:
                C = (Z[m] - mu_b) / sd_b * self.sd + self.mu
            else:
                C = Z[m] - mu_b + self.mu
            Z[m] = np.where((X[m] > 0) & ok, C, Z[m]) if self.nonzero else C
        return Z


LOC_SCALE = {"center_instrument": dict(scale=False),
             "combat_instrument": dict(scale=True),
             "center_nonzero_instrument": dict(scale=False, nonzero=True),
             "combat_nonzero_instrument": dict(scale=True, nonzero=True)}


# ----------------------------------------------------------------------------- evaluation
def load_design(smoke):
    """The frozen samples, genera and folds that A, P0/P1 and D use."""
    counts, meta, folds, rows = load(smoke)
    X = counts[rows].toarray().astype(np.float32)
    raw = meta.instrument.iloc[rows].fillna("").astype(str).str.strip().reset_index(drop=True)
    out = pd.DataFrame({"project": folds.project, "region": folds.region, "instrument_raw": raw,
                        "instrument_model": raw.where(~raw.str.lower().isin(MISSING_TOKENS),
                                                      "Unspecified"),
                        "instrument_family": raw.map(instrument_family)})
    out.index = folds["sample"].values
    return X, out, folds


def debiasm_fold(Xb, y_int, y, tr, te, cfg, seed, args):
    """One fold of DEBIAS-M with batch = instrument, as debiasm_compendium does per project.
    Classes are renumbered to those of the training fold (all 7 in the full run)."""
    import torch
    from debiasm_compendium import correct, fit_debiasm   # needs pytorch_lightning
    present = np.unique(y_int[tr])
    model, epochs = fit_debiasm(Xb[tr], np.searchsorted(present, y_int[tr]), Xb[te], len(present),
                                seed, min_epochs=args.min_epochs, max_epochs=args.max_epochs)
    Z = correct(model, Xb)
    pred = make_model(cfg, "A").fit(Z[tr], y[tr]).predict(Z[te])
    with torch.no_grad():
        head = model.forward(torch.tensor(Xb[te])).argmax(1).numpy()
    return Z[te], pred, present[head], epochs


def run_method(method, X, meta, folds, cfg, seed, args, out):
    y = meta.region.values
    inst = meta[args.instrument_level].values
    fold, scored = folds.fold.values, folds.scored.values
    classes = np.array(sorted(set(y)), dtype=object)
    y_int = np.searchsorted(classes.astype(str), y.astype(str))
    pred = np.empty(len(y), dtype=object)
    head = np.empty(len(y), dtype=object) if method.startswith("debiasm") else None
    arm = "P1" if method == "pca" else "A"      # P1: PCA(32) fit inside every training split
    feats = X if method == "raw" else clr(X) if method in ("raw_clr", "pca") else None
    Xb = None
    if method == "debiasm_instrument":
        Xb = np.column_stack([pd.factorize(inst)[0], X]).astype(np.float32)
    oof, unseen = feats, 0
    for k in np.unique(fold):
        te = fold == k
        tr = ~te
        if method in ("raw", "raw_clr", "pca"):
            pred[te] = make_model(cfg, arm).fit(feats[tr], y[tr]).predict(feats[te])
            continue
        if method in LOC_SCALE:
            t = BatchLocScale(**LOC_SCALE[method]).fit(X[tr], inst[tr])
            Ztr = t.transform(X[tr], inst[tr])
            t.unseen = 0
            Zte = t.transform(X[te], inst[te])
            unseen += t.unseen
            pred[te] = make_model(cfg, "A").fit(Ztr, y[tr]).predict(Zte)
        elif method == "debiasm_instrument":
            f = args.fold_dir / f"s{seed}_k{k}.npz"
            if f.exists():                      # fold finished in an earlier run
                z = np.load(f, allow_pickle=True)
                assert (z["sample_id"] == folds["sample"].values[te]).all(), f"{f}: other samples"
                Zte, pred[te], hd = z["oof"], z["rf"], z["head"]
            else:
                t0 = time.time()
                Zte, pred[te], hd, epochs = debiasm_fold(Xb, y_int, y, tr, te, cfg, seed, args)
                np.savez(f, sample_id=folds["sample"].values[te].astype(str), oof=Zte,
                         rf=pred[te].astype(str), head=hd, epochs=epochs)
                print(f"  fold {k}: epochs={epochs} train={tr.sum()} test={te.sum()} "
                      f"({time.time() - t0:.0f}s)", flush=True)
            head[te] = classes[np.asarray(hd, dtype=int)]
        elif method == "debiasm_project":       # D: the saved fold fits, same frozen folds
            z = np.load(D_DIR / "folds" / f"s{seed}_k{k}.npz", allow_pickle=True)
            assert len(z["rf"]) == te.sum(), "saved D fold does not match this partition"
            Zte, pred[te], head[te] = z["oof"], z["rf"], z["head"]
        else:
            sys.exit(f"unknown method {method}")
        if oof is None:
            oof = np.zeros((len(y), Zte.shape[1]), dtype=np.float32)
        oof[te] = Zte
        gc.collect()
    res = {"method": method, "seed": seed, **scores(y[scored], pred[scored], "lopo")}
    res["lopo_precision_macro"] = precision_score(y[scored], pred[scored].astype(str),
                                                  average="macro", zero_division=0)
    if head is not None:
        res.update(scores(y[scored], head[scored], "head"))
    del Xb
    res.update(mixed_and_control(oof, y, meta.project.values, cfg, arm))
    (res["instrument_fp_acc"], res["instrument_fp_bacc"],
     res["instrument_fp_classes"]) = control(oof, inst, cfg, arm)
    res["test_samples_unseen_instrument"] = unseen
    return res, pred


def gate(res):
    """raw must reproduce the saved A, debiasm_project the saved D: proof the pairing holds."""
    arm = {"raw": "A", "debiasm_project": "D"}.get(res["method"])
    if arm is None:
        return
    g = pd.read_csv(D_DIR / "debiasm_runs.csv").set_index("condition").loc[f"{arm}/s{res['seed']}"]
    lopo = "lopo_balacc" if arm == "A" else "lopo_foldmodel_balacc"
    gaps = {"lopo_balacc": res["lopo_balacc"] - g[lopo],
            "mixed_balacc": res["mixed_balacc"] - g.mixed_baseline,
            "study_control_acc": res["study_control_acc"] - g.study_control_acc}
    bad = {k: round(float(v), 4) for k, v in gaps.items() if abs(v) > GATE_TOL}
    if bad:
        sys.exit(f"[gate] {res['method']} seed {res['seed']} differs from the saved {arm}: {bad}")
    print(f"[gate] {res['method']} seed {res['seed']} matches the saved {arm} within {GATE_TOL}")


def summarise(df, out):
    skip = {"seed", "study_control_projects", "instrument_fp_classes",
            "test_samples_unseen_instrument"}
    metrics = [c for c in df.columns if c not in skip and df[c].dtype.kind == "f"]
    long = df.melt(id_vars=["method", "seed"], value_vars=metrics, var_name="metric")
    long.groupby(["method", "metric"], sort=False)["value"].agg(["mean", "std", "count"]).round(4) \
        .to_csv(out / "summary.csv")

    def cell(g, c):
        if c not in g or g[c].isna().all():
            return "n/a"
        return f"{g[c].mean():.3f} ± {g[c].std(ddof=1):.3f}" if len(g) > 1 else f"{g[c].mean():.3f}"

    def table(cols):
        rows = [{"method": m, "n seeds": len(g), **{name: cell(g, c) for name, c in cols}}
                for m, g in df.groupby("method", sort=False)]
        return md_table(pd.DataFrame(rows), index=False)

    region = [("accuracy", "lopo_accuracy"), ("balanced acc.", "lopo_balacc"),
              ("F1 (weighted)", "lopo_f1_weighted"), ("macro F1", "lopo_macro_f1"),
              ("micro F1", "lopo_micro_f1"), ("macro precision", "lopo_precision_macro")]
    mixed = [("mixed accuracy", "mixed_accuracy"), ("mixed balanced", "mixed_balacc"),
             ("mixed F1 (w)", "mixed_f1_weighted"), ("mixed macro F1", "mixed_macro_f1"),
             ("mixed micro F1", "mixed_micro_f1")]
    controls = [("study control", "study_control_acc"),
                ("study, balanced", "study_control_balacc"),
                ("instrument control", "instrument_fp_acc"),
                ("instrument, balanced", "instrument_fp_bacc")]
    md = ["# HMC: correction by instrument vs raw genus, PCA and DEBIAS-M", "",
          "Mean ± sd over paired seeds. Region metrics are on held-out projects; micro F1 equals "
          "accuracy. debiasm_project is D.", "", "## Region, held-out projects", "", table(region),
          "", "## Mixed 5-fold", "", table(mixed), "", "## Controls (lower is better)", "",
          table(controls), ""]
    for ref, label in [("raw", "A (raw genus)"), ("debiasm_project", "D (DEBIAS-M by project)")]:
        base = df[df.method == ref].set_index("seed")
        rows = []
        for m, g in df.groupby("method", sort=False):
            g = g.set_index("seed")
            common = g.index.intersection(base.index)
            if m == ref or len(common) == 0:
                continue
            r = {"method": m}
            for name, c in [("Δ region balanced", "lopo_balacc"),
                            ("Δ study control", "study_control_acc"),
                            ("Δ instrument, balanced", "instrument_fp_bacc")]:
                d = g.loc[common, c] - base.loc[common, c]
                r[name] = f"{d.mean():+.3f} (lower in {(d < 0).sum()}/{len(common)})"
            if ref == "raw":
                ok = ((-(g.loc[common, "instrument_fp_bacc"] - base.loc[common, "instrument_fp_bacc"])
                       >= SUCCESS["min_instrument_fp_drop"])
                      & (-(g.loc[common, "lopo_balacc"] - base.loc[common, "lopo_balacc"])
                         <= SUCCESS["max_region_bacc_drop"])).sum()
                need = math.ceil(SUCCESS["min_seed_share"] * len(common))
                r["meets criterion"] = f"{'yes' if ok >= need else 'no'} ({ok}/{len(common)} seeds)"
            rows.append(r)
        if rows:
            md += [f"## Paired differences against {label}", "",
                   md_table(pd.DataFrame(rows), index=False), ""]
    md += [f"Criterion fixed in advance, against A: instrument control (balanced) down by >= "
           f"{SUCCESS['min_instrument_fp_drop']} and region balanced accuracy down by <= "
           f"{SUCCESS['max_region_bacc_drop']}, in at least "
           f"{int(SUCCESS['min_seed_share'] * 100)}% of seeds.", ""]
    (out / "table_for_meeting.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


def save_confusion(y, pred, classes, method, out):
    cm = confusion_matrix(y, pred.astype(str), labels=classes)
    share = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    pd.DataFrame(share, index=classes, columns=classes).round(3).to_csv(
        out / f"confusion_seed0_{method}.csv")


def run_audit(args):
    """--audit-only: the instrument field on the raw Compendium files, as before."""
    out = args.out or "out_hmc_instrument"
    os.makedirs(out, exist_ok=True)
    meta = load_metadata(args.meta, args.region_col)
    meta = meta[~meta.region.str.lower().isin(MISSING_TOKENS)]
    drop = [r.strip() for r in args.drop_regions.split(",") if r.strip()]
    if drop:
        meta = meta[~meta.region.isin(drop)]
    if args.samples:
        keys = [l.strip() for l in open(args.samples) if l.strip()]
        meta = meta.loc[meta.index.intersection(keys)]
        print(f"[filter] kept {len(meta):,} of {len(keys):,} listed samples")
    if args.drop_unspecified_instrument:
        meta = meta[meta.instrument_family != "Unspecified"]
    if args.subsample and len(meta) > args.subsample:
        meta = meta.sample(args.subsample, random_state=0)
    X = load_taxa(args.taxa, meta.index)
    meta = meta.loc[meta.index.intersection(X.index)]
    if args.min_reads:
        meta = meta[X.loc[meta.index].sum(1) >= args.min_reads]
    print(f"[data] {len(meta):,} samples, {meta.project.nunique():,} projects, "
          f"{meta.region.nunique()} regions: {meta.region.value_counts().to_dict()}")
    meta.to_csv(os.path.join(out, "analysed_samples.csv"))
    audit(meta, out, args.n_perm)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out", default=None)
    ap.add_argument("--methods", default="raw,raw_clr,pca,center_instrument,combat_instrument,"
                                         "center_nonzero_instrument,combat_nonzero_instrument,"
                                         "debiasm_instrument,debiasm_project")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--instrument-level", default="instrument_family",
                    choices=["instrument_family", "instrument_model"])
    ap.add_argument("--min-epochs", type=int, default=25)
    ap.add_argument("--max-epochs", type=int, default=200)
    ap.add_argument("--smoke", action="store_true",
                    help="3 folds of projects, 20 trees, 1 seed, 2 epochs, no gate")
    audit_args = ap.add_argument_group("audit only")
    audit_args.add_argument("--audit-only", action="store_true")
    audit_args.add_argument("--taxa", help="taxonomic_table.csv.gz (genus table)")
    audit_args.add_argument("--meta", help="sample_metadata.tsv")
    audit_args.add_argument("--samples", help="file with one PROJECT_SRR key per line to keep")
    audit_args.add_argument("--region-col", help="override the region column name")
    audit_args.add_argument("--drop-regions", default="", help="comma-separated region labels")
    audit_args.add_argument("--drop-unspecified-instrument", action="store_true")
    audit_args.add_argument("--min-reads", type=float, default=0)
    audit_args.add_argument("--subsample", type=int, default=None)
    audit_args.add_argument("--n-perm", type=int, default=0)
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True, encoding="utf-8")   # "Δ" fails in cp1252
    if args.audit_only:
        if not (args.taxa and args.meta):
            ap.error("--audit-only needs --taxa and --meta")
        run_audit(args)
        return

    config = yaml.safe_load(open(args.config))
    seeds = args.seeds
    if args.smoke:
        config["rf"] = {**config["rf"], "n_estimators": 20}
        seeds, args.min_epochs, args.max_epochs = seeds[:1], 1, 2
    out = Path(args.out or "outputs/instrument_correction") / ("smoke" if args.smoke else "")
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    X, meta, folds = load_design(args.smoke)
    print(f"[data] {len(meta):,} samples, {meta.project.nunique():,} projects, {X.shape[1]:,} "
          f"genera; instruments {meta[args.instrument_level].value_counts().to_dict()}")

    sig = f"{signature(folds, config)}|{args.instrument_level}|{args.min_epochs}|{args.max_epochs}"
    args.fold_dir = out / "folds" / hashlib.md5(sig.encode()).hexdigest()[:8]  # one per setting
    args.fold_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out / "checkpoint.jsonl"
    done = {}
    if ckpt.exists():
        for line in ckpt.read_text().splitlines():
            r = json.loads(line)
            if r.pop("signature") == sig:
                done[(r["method"], r["seed"])] = r
    classes = np.array(sorted(meta.region.unique()))
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    keep_awake(True)
    try:
        for method in methods:
            for seed in seeds:
                if (method, seed) in done:
                    print(f"[{method} seed {seed}] from checkpoint")
                    continue
                t0 = time.time()
                try:
                    res, pred = run_method(method, X, meta, folds, seeded(config, seed), seed,
                                           args, out)
                except ImportError as e:
                    print(f"[{method}] skipped, run it with the DEBIAS-M environment: {e}")
                    break
                res = {k: (round(float(v), 4) if isinstance(v, float) else v)
                       for k, v in res.items()}
                res["seconds"] = round(time.time() - t0, 1)
                print(f"[{method} seed {seed}] bal_acc={res['lopo_balacc']:.4f} "
                      f"study_control={res['study_control_acc']:.4f} "
                      f"instrument_control={res['instrument_fp_bacc']:.4f} ({res['seconds']:.0f}s)")
                if not args.smoke:
                    gate(res)
                if seed == seeds[0]:
                    save_confusion(meta.region.values, pred, classes, method, out)
                pd.DataFrame({"sample": folds["sample"], "fold": folds.fold, "scored": folds.scored,
                              "region": meta.region.values, "pred": pred}).to_csv(
                    out / "predictions" / f"{method}_s{seed}.csv.gz", index=False)
                with open(ckpt, "a") as fh:
                    fh.write(json.dumps({**res, "signature": sig}) + "\n")
                done[(method, seed)] = res
    finally:
        keep_awake(False)
    if done:
        df = pd.DataFrame(done.values())
        df.to_csv(out / "results_per_seed.csv", index=False)
        summarise(df, out)


if __name__ == "__main__":
    main()
