#!/usr/bin/env python3
"""
Stage 2 -- Teacher confidence test (within-site, honest metric)
==================================================================
Bootstrap self-training baseline -- Prof. Gail Rosen / EESI Lab research.

Recap (per the plan, Stages 1-2):
  1. Train a ONE-CLASS model using ONLY named samples (label=1 = confirmed
     allergy). It learns "what an allergy microbiome looks like".
  2. Measure whether the model's CONFIDENCE separates:
        - named HOLDOUT samples (unseen during training)  -> should score high
        - unnamed samples (label=0, unreliable pool)       -> distribution to compare

HONEST METRIC: separation is measured WITHIN-SITE (only within the same
Body_Site), with a PERMUTATION TEST, to avoid repeating the Round 1 "mirage"
where the across-sites AUROC (0.76 / 0.96) was actually dominated by
Body_Site composition, not allergy signal -- see confidence_by_group() in
evaluate.py, which first surfaced that confound.

Usage:
    # Round 2 (recommended): everything restricted to stool -> AUROC is
    # already within-stool.
    python etapa2_confidence_test.py --data-dir ./data --restrict-site "Stool/feces"

    # Round 1 (to see the across-sites mirage next to the honest number)
    python etapa2_confidence_test.py --data-dir ./data
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

META = ["Sample_ID", "Body_Site", "Phenotype", "Label", "Sample", "label"]
HONEST_SITE = "Stool/feces"  # reference site for the honest metric


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_data(data_dir: str):
    """Load phylum counts + labels, merge, drop empty samples. Returns (meta, X, taxa)."""
    d = Path(data_dir)
    feats = pd.read_csv(d / "allergies_features_phylum_counts.csv")
    labs = pd.read_csv(d / "allergies_labels_counts.csv")

    # the labels file is the source of truth for the label
    feats = feats.merge(labs, left_on="Sample_ID", right_on="Sample", how="inner")
    feats["is_named"] = feats["label"].astype(int)  # 1 = named (allergy), 0 = unnamed

    taxa = [c for c in feats.columns if c not in META + ["is_named"]]
    X = feats[taxa].astype(float)

    keep = X.sum(axis=1) > 0  # drop the ~122 empty samples
    feats = feats[keep].reset_index(drop=True)
    X = X[keep].reset_index(drop=True)

    meta = feats[["Sample_ID", "Body_Site", "is_named"]].copy()
    print(
        f"[load] {len(meta)} samples ({int((~keep).sum())} empty samples dropped) | "
        f"named={int(meta.is_named.sum())} | "
        f"unnamed={int((meta.is_named == 0).sum())}"
    )
    return meta, X, taxa


def normalize_relative(X: pd.DataFrame) -> pd.DataFrame:
    """Relative (compositional) abundance: each row sums to 1."""
    s = X.sum(axis=1).replace(0, np.nan)
    return X.div(s, axis=0).fillna(0.0)


# --------------------------------------------------------------------------- #
# One-class teacher + confidence
# --------------------------------------------------------------------------- #
def train_oneclass(X_named_train: np.ndarray, seed: int) -> IsolationForest:
    clf = IsolationForest(
        n_estimators=300,
        contamination="auto",
        random_state=seed,
        n_jobs=-1,
    )
    clf.fit(X_named_train)
    return clf


def confidence(clf: IsolationForest, X: np.ndarray) -> np.ndarray:
    """score_samples: higher = more 'in-distribution'. AUROC is scale-invariant,
    so we use the raw score directly (unnormalized) for the metric."""
    return clf.score_samples(X)


# --------------------------------------------------------------------------- #
# Honest metric: within-site AUROC + permutation test
# --------------------------------------------------------------------------- #
def auroc_and_permutation(y: np.ndarray, conf: np.ndarray, n_perm: int, seed: int):
    """y: 1=named, 0=unnamed; conf: teacher confidence.
    Returns (auroc, p_value, null_mean)."""
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan"), float("nan")
    obs = roc_auc_score(y, conf)
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for b in range(n_perm):
        null[b] = roc_auc_score(rng.permutation(y), conf)
    # two-tailed p-value around 0.5 (signal could be > or < chance)
    p = (np.sum(np.abs(null - 0.5) >= abs(obs - 0.5)) + 1) / (n_perm + 1)
    return obs, p, float(null.mean())


def effect_size(conf_named: np.ndarray, conf_unnamed: np.ndarray):
    return {
        "median_conf_named": float(np.median(conf_named)),
        "median_conf_unnamed": float(np.median(conf_unnamed)),
        "median_diff": float(np.median(conf_named) - np.median(conf_unnamed)),
    }


# --------------------------------------------------------------------------- #
# Plot
# --------------------------------------------------------------------------- #
def plot(conf_named, conf_unnamed, auroc, out_png, title_suffix=""):
    # normalize only for display 0-1 (does not affect the computed AUROC, which uses the raw score)
    allc = np.concatenate([conf_named, conf_unnamed])
    lo, hi = allc.min(), allc.max()
    n = (conf_named - lo) / (hi - lo + 1e-12)
    u = (conf_unnamed - lo) / (hi - lo + 1e-12)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    bins = np.linspace(0, 1, 31)
    ax1.hist(u, bins=bins, density=True, alpha=0.6, label=f"unnamed (n={len(u)})", color="#E1975C")
    ax1.hist(n, bins=bins, density=True, alpha=0.6, label=f"named holdout (n={len(n)})", color="#5CB39E")
    ax1.set_xlabel("teacher confidence (normalized)")
    ax1.set_ylabel("density")
    ax1.set_title(f"Confidence distribution {title_suffix}\n(honest AUROC = {auroc:.3f})")
    ax1.legend()

    ths = np.linspace(0, 1, 101)
    ax2.plot(ths, [(n >= t).mean() for t in ths], label="named", color="#5CB39E")
    ax2.plot(ths, [(u >= t).mean() for t in ths], label="unnamed", color="#E1975C")
    ax2.set_xlabel("threshold")
    ax2.set_ylabel("fraction >= threshold")
    ax2.set_title("Pass rate by threshold")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    print(f"[plot] saved to {out_png}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument(
        "--restrict-site",
        default=None,
        help='e.g. "Stool/feces". If given, both training and evaluation are restricted to that site.',
    )
    ap.add_argument("--test-fraction", type=float, default=0.25)
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="./outputs_etapa2")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    meta, X, taxa = load_data(args.data_dir)
    Xn = normalize_relative(X)

    # site filter (Round 2)
    if args.restrict_site:
        m = meta["Body_Site"] == args.restrict_site
        meta, Xn = meta[m].reset_index(drop=True), Xn[m.values]
        print(
            f"[filter] restricted to '{args.restrict_site}': {len(meta)} samples | "
            f"named={int(meta.is_named.sum())} | unnamed={int((meta.is_named == 0).sum())}"
        )

    Xn = Xn.values
    named_idx = np.where(meta["is_named"].values == 1)[0]
    unnamed_idx = np.where(meta["is_named"].values == 0)[0]

    # split named into train / holdout (isolated holdout, never seen in training)
    perm = rng.permutation(named_idx)
    n_hold = int(len(perm) * args.test_fraction)
    hold_named_idx, train_named_idx = perm[:n_hold], perm[n_hold:]
    print(f"[split] named train={len(train_named_idx)} | holdout={len(hold_named_idx)}")

    # Stage 1: train one-class using ONLY named training samples
    clf = train_oneclass(Xn[train_named_idx], args.seed)

    # Stage 2: confidence on the named holdout vs. the unnamed pool
    conf_named = confidence(clf, Xn[hold_named_idx])
    conf_unnamed = confidence(clf, Xn[unnamed_idx])

    y = np.r_[np.ones(len(conf_named)), np.zeros(len(conf_unnamed))]
    conf = np.r_[conf_named, conf_unnamed]
    site = np.r_[meta["Body_Site"].values[hold_named_idx], meta["Body_Site"].values[unnamed_idx]]

    results = {"restrict_site": args.restrict_site}

    # --- Primary metric (whatever scope was loaded; within-site if --restrict-site) ---
    a, p, nm = auroc_and_permutation(y, conf, args.n_perm, args.seed)
    scope = f"within '{args.restrict_site}'" if args.restrict_site else "ACROSS-SITES (mirage!)"
    results["primary"] = {"scope": scope, "auroc": a, "p_value": p, "null_mean": nm}
    print(f"\n[PRIMARY METRIC -- {scope}]  AUROC={a:.3f}  p={p:.4f}")

    # --- Honest within-stool metric (always reported, even without --restrict-site) ---
    mask = site == HONEST_SITE
    ah, ph, nmh = auroc_and_permutation(y[mask], conf[mask], args.n_perm, args.seed)
    results["honest_within_stool"] = {
        "auroc": ah,
        "p_value": ph,
        "null_mean": nmh,
        "n_named": int(y[mask].sum()),
        "n_unnamed": int((y[mask] == 0).sum()),
    }
    print(
        f"[HONEST METRIC -- within '{HONEST_SITE}']  AUROC={ah:.3f}  p={ph:.4f}  "
        f"(named={int(y[mask].sum())}, unnamed={int((y[mask] == 0).sum())})"
    )

    # --- Effect size (on confidence), within-stool ---
    es = effect_size(conf[mask & (y == 1)], conf[mask & (y == 0)])
    results["effect_size_within_stool"] = es
    print(
        f"[EFFECT] median conf named={es['median_conf_named']:.4f} | "
        f"unnamed={es['median_conf_unnamed']:.4f} | diff={es['median_diff']:.4f}"
    )

    # automatic verdict
    verdict = _verdict(ah, ph)
    results["verdict"] = verdict
    print(f"\n[VERDICT] {verdict}")

    # --- Batch-effect caveat (permutation rules out chance, not study batch effects) ---
    results["caveat"] = (
        "Permutation rules out chance, NOT batch effects. Within stool, the labels are "
        "confounded with study of origin: the named (allergy) samples are ALL ERR "
        "accessions (~4420), while the unnamed samples are mostly SRR (~2167) plus some "
        "ERR (~217) and DRR (~30), and NO accession group (study) contains both labels "
        "(zero overlap). Because allergy vs. unnamed lines up perfectly with ERR vs. SRR, "
        "part of the AUROC above may reflect the technical fingerprint of the sequencing "
        "study (center, extraction kit, pipeline) rather than a genuine allergy signal. "
        "No BioProject/study column is available to stratify on; an honest test would "
        "require named and unnamed samples from within the same study/cohort."
    )
    print(f"[CAVEAT] {results['caveat']}")

    # --- plot (within-stool, the honest chart) ---
    plot(
        conf[mask & (y == 1)],
        conf[mask & (y == 0)],
        ah,
        out / "etapa2_confidence_within_stool.png",
        title_suffix=f"(within {HONEST_SITE})",
    )

    (out / "etapa2_metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"[save] {out / 'etapa2_metrics.json'}")


def _verdict(auroc, p):
    if np.isnan(auroc):
        return "Indeterminate (too few samples of one group at this site)."
    if p >= 0.05:
        return (
            f"NO significant signal in phylum within stool (AUROC={auroc:.3f}, "
            f"p={p:.3f}). Separation does not beat chance -- a valid result: at the "
            f"phylum level, allergy is not distinguishable from unnamed beyond site."
        )
    if auroc < 0.60:
        return (
            f"VERY WEAK signal (AUROC={auroc:.3f}, p={p:.3f}). Significant, but too "
            f"small to bootstrap safely."
        )
    if auroc < 0.70:
        return (
            f"WEAK-MODERATE signal (AUROC={auroc:.3f}, p={p:.3f}). There is something "
            f"in phylum; assess whether it's worth proceeding to the loop."
        )
    return (
        f"REAL signal in phylum within stool (AUROC={auroc:.3f}, p={p:.3f}). "
        f"May proceed to Experiment B (corrected loop)."
    )


if __name__ == "__main__":
    main()
