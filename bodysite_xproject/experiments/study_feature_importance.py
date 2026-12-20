"""Which phyla give away the STUDY of origin? (feature importance diagnostic)

The study-fingerprint control in validate.project_control scores ~0.73 accuracy
across ~87 studies (chance ~0.011), so the features clearly carry a technical
signature. This script asks *which* taxa carry it, to flag spurious/noisy
features that might be dropped or batch-corrected before training a body-site
or phenotype classifier.

Two importance measures, reported side by side:
  - MDI (Gini) -- free from the fitted RF, but biased toward high-cardinality
    and correlated features, which is exactly what compositional taxon data is.
  - Permutation importance on a held-out split -- slower but far more
    trustworthy here. This is the one we rank by.

For contrast, the same extraction runs on the BODY-SITE classifier. A taxon that
is important for predicting the study but NOT for predicting body site is the
strongest spurious candidate: it carries batch/technical signal, not biology.

Nothing is removed from the pipeline -- this is diagnosis only.

--exclude-low-quality drops the studies listed in <out_dir>/low_quality_studies.csv
(experiments/low_quality_studies.py) before anything is fitted; pair it with --out-dir so the
main outputs are not overwritten.

Run from bodysite_xproject/:
    python experiments/study_feature_importance.py --config config.yaml
    python experiments/study_feature_importance.py --config config.yaml \
        --exclude-low-quality --out-dir ./outputs_lowq
"""
import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import accuracy_score, balanced_accuracy_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import load_dataset  # noqa: E402
from validate import audit_design  # noqa: E402

# Matches validate.project_control's default, so the sampling (and therefore the
# ~0.73 number already reported) stays comparable.
MIN_SAMPLES_PER_STUDY = 40


def taxon_context(X):
    """Prevalence and mean relative abundance per taxon, to separate 'real study
    signal' from 'low-count noise'. X is raw counts."""
    prevalence = (X > 0).mean(axis=0)
    depth = X.sum(axis=1).replace(0, np.nan)
    rel = X.div(depth, axis=0).fillna(0.0)
    return pd.DataFrame({
        "prevalence": prevalence,
        "mean_rel_abundance": rel.mean(axis=0),
        "mean_rel_abundance_when_present": rel.where(X > 0).mean(axis=0).fillna(0.0),
    })


def importance_for(X, y, config, label, n_repeats=5, test_size=0.25, max_perm_holdout=5000):
    """Fit one RF, return (importance_df, fit_report). Permutation importance is
    computed on a holdout the model never saw.

    Two memory notes, learned the hard way on the 87-class study model:
      - permutation_importance runs with n_jobs=1. With n_jobs=-1 joblib forks a
        process per worker and each one pickles the whole forest (200 trees x 87
        classes), which blows up memory. The RF's own n_jobs=-1 still threads the
        predict calls, so this stays reasonably fast.
      - the permutation step is capped at `max_perm_holdout` rows. Every feature x
        repeat is a full predict over the holdout, so an 11k-row holdout means 670
        predicts over 11k rows. Subsampling costs a little precision in the
        importance estimate and saves a lot of wall clock.
    """
    rf_params = dict(config["rf"])
    rf_params.setdefault("random_state", config.get("random_state", 42))

    strat = y if pd.Series(y).value_counts().min() >= 2 else None
    X_tr, X_te, y_tr, y_te = train_test_split(
        X.values, y, test_size=test_size,
        random_state=config.get("random_state", 42), stratify=strat)

    print(f"[{label}] fitting RF on {len(y_tr)} train / {len(y_te)} holdout, "
          f"{X.shape[1]} taxa, {len(np.unique(y))} classes ...")
    clf = RandomForestClassifier(**rf_params).fit(X_tr, y_tr)

    pred = clf.predict(X_te)
    report = {
        "n_classes": int(len(np.unique(y))),
        "n_train": int(len(y_tr)),
        "n_holdout": int(len(y_te)),
        "holdout_accuracy": float(accuracy_score(y_te, pred)),
        "holdout_balanced_accuracy": float(balanced_accuracy_score(y_te, pred)),
        "chance": float(1.0 / len(np.unique(y))),
    }
    print(f"[{label}] holdout accuracy={report['holdout_accuracy']:.3f} "
          f"(balanced={report['holdout_balanced_accuracy']:.3f}, "
          f"chance={report['chance']:.4f})")

    X_perm, y_perm = X_te, y_te
    if len(y_te) > max_perm_holdout:
        strat_te = y_te if pd.Series(y_te).value_counts().min() >= 2 else None
        X_perm, _, y_perm, _ = train_test_split(
            X_te, y_te, train_size=max_perm_holdout,
            random_state=config.get("random_state", 42), stratify=strat_te)
        report["n_permutation_holdout"] = int(len(y_perm))
        print(f"[{label}] subsampling holdout to {len(y_perm)} rows for permutation")

    print(f"[{label}] permutation importance ({n_repeats} repeats, sequential) ...")
    perm = permutation_importance(
        clf, X_perm, y_perm, n_repeats=n_repeats,
        random_state=config.get("random_state", 42), n_jobs=1)

    df = pd.DataFrame({
        "taxon": X.columns,
        "mdi_importance": clf.feature_importances_,
        "permutation_importance_mean": perm.importances_mean,
        "permutation_importance_std": perm.importances_std,
    })
    return df.sort_values("permutation_importance_mean", ascending=False), report


def short_name(taxon, width=46):
    """Trim 'd__Bacteria;p__Firmicutes' -> 'p__Firmicutes' for plotting."""
    name = taxon.split(";")[-1] if ";" in taxon else taxon
    if not name or name == "__":
        name = taxon
    return name if len(name) <= width else name[:width - 1] + "…"


def plot_top(df, out_png, title, n=20):
    top = df.head(n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(range(len(top)), top["permutation_importance_mean"],
            xerr=top["permutation_importance_std"],
            color="#4C78A8", error_kw={"ecolor": "#999", "lw": 1})
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels([short_name(t) for t in top["taxon"]], fontsize=8)
    ax.set_xlabel("permutation importance (drop in accuracy when shuffled)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    print(f"[plot] saved {out_png}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--n-repeats", type=int, default=5)
    ap.add_argument("--max-perm-holdout", type=int, default=5000,
                    help="cap on holdout rows used for permutation importance (speed)")
    ap.add_argument("--exclude-low-quality", action="store_true",
                    help="drop the studies in <out_dir>/low_quality_studies.csv")
    ap.add_argument("--out-dir", default=None, help="default: out_dir from the config")
    args = ap.parse_args()

    config = yaml.safe_load(open(args.config))
    out = Path(args.out_dir or config["out_dir"])
    out.mkdir(parents=True, exist_ok=True)

    X, meta = load_dataset(config)

    # Same eligibility filtering main.py applies before calling project_control,
    # so both analyses run on the identical sample set main.py reports on.
    _, eligible = audit_design(meta, config["min_projects_per_site"])
    mask = meta.site_std.isin(eligible).values
    if args.exclude_low_quality:
        lowq = pd.read_csv(Path(config["out_dir"]) / "low_quality_studies.csv")["project"]
        mask &= ~meta.project.isin(lowq).values
        print(f"[main] excluding {len(lowq)} low-quality studies: {list(lowq)}")
    X, meta = X[mask].reset_index(drop=True), meta[mask].reset_index(drop=True)
    print(f"[main] {len(meta)} samples across {len(eligible)} body sites")

    context = taxon_context(X)

    # ---- 1) STUDY classifier (same sampling as validate.project_control) ----
    counts = meta.project.value_counts()
    big = counts[counts >= MIN_SAMPLES_PER_STUDY].index
    sm = meta.project.isin(big).values
    X_study, y_study = X[sm].reset_index(drop=True), meta.project[sm].values
    print(f"\n[study] {len(y_study)} samples in {len(big)} studies "
          f"(>= {MIN_SAMPLES_PER_STUDY} samples each)")

    study_df, study_report = importance_for(X_study, y_study, config, "study",
                                            n_repeats=args.n_repeats,
                                            max_perm_holdout=args.max_perm_holdout)
    study_df = study_df.merge(context, left_on="taxon", right_index=True, how="left")
    study_df.to_csv(out / "study_feature_importance.csv", index=False)
    print(f"[save] {out / 'study_feature_importance.csv'}")
    plot_top(study_df, out / "study_feature_importance_top20.png",
             f"Top 20 phyla for identifying the STUDY of origin\n"
             f"({study_report['n_classes']} studies, holdout acc "
             f"{study_report['holdout_accuracy']:.2f}, chance {study_report['chance']:.3f})")

    # ---- 2) BODY-SITE classifier, same extraction ----
    print()
    site_df, site_report = importance_for(X, meta.site_std.values, config, "bodysite",
                                          n_repeats=args.n_repeats,
                                          max_perm_holdout=args.max_perm_holdout)
    site_df = site_df.merge(context, left_on="taxon", right_index=True, how="left")
    site_df.to_csv(out / "bodysite_feature_importance.csv", index=False)
    print(f"[save] {out / 'bodysite_feature_importance.csv'}")

    # ---- 3) spurious candidates: high for study, low for body site ----
    eps = 1e-6
    s = study_df[["taxon", "permutation_importance_mean", "mdi_importance",
                  "prevalence", "mean_rel_abundance"]].rename(columns={
        "permutation_importance_mean": "study_perm_imp", "mdi_importance": "study_mdi"})
    b = site_df[["taxon", "permutation_importance_mean", "mdi_importance"]].rename(columns={
        "permutation_importance_mean": "bodysite_perm_imp", "mdi_importance": "bodysite_mdi"})
    comp = s.merge(b, on="taxon")

    # Permutation importance can go slightly negative (noise); clip for the ratio.
    comp["study_perm_clipped"] = comp["study_perm_imp"].clip(lower=0)
    comp["bodysite_perm_clipped"] = comp["bodysite_perm_imp"].clip(lower=0)
    comp["study_rank"] = comp["study_perm_imp"].rank(ascending=False).astype(int)
    comp["bodysite_rank"] = comp["bodysite_perm_imp"].rank(ascending=False).astype(int)
    # Positive rank_gap = far more important for study than for body site.
    comp["rank_gap"] = comp["bodysite_rank"] - comp["study_rank"]
    comp["importance_ratio"] = comp["study_perm_clipped"] / (comp["bodysite_perm_clipped"] + eps)

    comp = comp.sort_values("importance_ratio", ascending=False)
    comp.to_csv(out / "spurious_taxa_candidates.csv", index=False)
    print(f"[save] {out / 'spurious_taxa_candidates.csv'}")

    show = ["taxon", "study_perm_imp", "bodysite_perm_imp", "importance_ratio",
            "study_rank", "bodysite_rank", "prevalence", "mean_rel_abundance"]
    top = comp[comp["study_rank"] <= 40].head(12).copy()
    top["taxon"] = top["taxon"].map(short_name)
    print("\n=== top spurious candidates (study-important, body-site-unimportant) ===")
    print(top[show].to_string(index=False,
                              float_format=lambda v: f"{v:.5f}" if abs(v) < 1 else f"{v:.2f}"))


if __name__ == "__main__":
    main()
