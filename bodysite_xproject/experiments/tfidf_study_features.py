"""TF-IDF as a closed-form version of "which taxa give away the study".

The professor's suggestion. We already found that the study fingerprint runs on
STUDY-EXCLUSIVE DETECTION: a taxon seen in 2 of 96 studies is a near-perfect study
identifier while carrying no biology. TF-IDF states exactly that as a statistic
instead of reading it off a trained model:

    document = study, term = taxon
    TF  = mean relative abundance of the taxon inside the study
    IDF = log(N_studies / n_studies_where_the_taxon_appears)

The interesting part is not where TF-IDF and permutation importance agree -- it is
where they disagree, because that is information the model-based ranking missed
(or invented).

Caveat: IDF is 0 only for a taxon seen in EVERY study. A very abundant taxon that is
missing from just a few studies gets a small but nonzero IDF, and its large TF lifts it
to the top. With all 96 studies, Firmicutes / Bacteroidota / Actinobacteriota are in 92:
the 4 missing are low-quality studies with zero Firmicutes. --exclude-low-quality drops
the studies in <out_dir>/low_quality_studies.csv to show the ranking without them; pair it
with --out-dir (and run study_feature_importance.py with the same flags first).

Ranks are average ranks (tied taxa share the mean position, e.g. 126.5), the same
convention Spearman's rho uses.

Run from bodysite_xproject/:
    python experiments/tfidf_study_features.py --config config.yaml
    python experiments/tfidf_study_features.py --config config.yaml \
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
from scipy.stats import spearmanr  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import load_dataset  # noqa: E402
from validate import audit_design  # noqa: E402


def short_name(taxon, width=34):
    name = taxon.split(";")[-1] if ";" in taxon else taxon
    if not name or name == "__":
        name = taxon
    return name if len(name) <= width else name[: width - 1] + "…"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--exclude-low-quality", action="store_true",
                    help="drop the studies in <out_dir>/low_quality_studies.csv")
    ap.add_argument("--out-dir", default=None, help="default: out_dir from the config")
    args = ap.parse_args()

    config = yaml.safe_load(open(args.config))
    out = Path(args.out_dir or config["out_dir"])
    out.mkdir(parents=True, exist_ok=True)

    X, meta = load_dataset(config)
    _, eligible = audit_design(meta, config["min_projects_per_site"])
    m = meta.site_std.isin(eligible).values
    if args.exclude_low_quality:
        lowq = pd.read_csv(Path(config["out_dir"]) / "low_quality_studies.csv")["project"]
        m &= ~meta.project.isin(lowq).values
        print(f"[tfidf] excluding {len(lowq)} low-quality studies: {list(lowq)}")
    X, meta = X[m].reset_index(drop=True), meta[m].reset_index(drop=True)

    rel = X.div(X.sum(axis=1), axis=0).fillna(0.0)
    rel["__project__"] = meta.project.values
    counts = X.copy()
    counts["__project__"] = meta.project.values

    # TF: mean relative abundance of each taxon within each study
    tf = rel.groupby("__project__").mean()
    # document frequency: in how many studies is the taxon detected at all?
    present_in_study = counts.groupby("__project__").max() > 0
    df_counts = present_in_study.sum(axis=0)
    n_studies = len(tf)

    # IDF. df == n_studies -> idf 0 (present everywhere, carries no study info).
    # df == 0 -> taxon never detected; idf is undefined, so mark it and zero it out.
    never_detected = df_counts == 0
    idf = np.log(n_studies / df_counts.replace(0, np.nan))
    idf = idf.fillna(0.0)

    tfidf = tf.mul(idf, axis=1)  # (study x taxon)

    prevalence = (X > 0).mean(axis=0)
    mean_rel = rel.drop(columns="__project__").mean(axis=0)

    res = pd.DataFrame({
        "taxon": tf.columns,
        "tfidf_mean": tfidf.mean(axis=0).values,
        "tfidf_max": tfidf.max(axis=0).values,
        "n_studies_present": df_counts.reindex(tf.columns).values,
        "idf": idf.reindex(tf.columns).values,
        "prevalence": prevalence.reindex(tf.columns).values,
        "mean_rel_abundance": mean_rel.reindex(tf.columns).values,
        "never_detected": never_detected.reindex(tf.columns).values,
    }).sort_values("tfidf_mean", ascending=False)
    res.to_csv(out / "tfidf_study_features.csv", index=False)
    print(f"[save] {out / 'tfidf_study_features.csv'} "
          f"({n_studies} studies, {len(res)} taxa, "
          f"{int(never_detected.sum())} never detected)")

    print("\n=== TOP 15 by TF-IDF (most study-specific) ===")
    top = res.head(15).copy()
    top["taxon"] = top["taxon"].map(short_name)
    print(top[["taxon", "tfidf_mean", "tfidf_max", "n_studies_present", "idf",
               "prevalence", "mean_rel_abundance"]]
          .to_string(index=False, float_format=lambda v: f"{v:.5f}"))

    # ---- compare with permutation importance ----
    fi_path = out / "study_feature_importance.csv"
    if not fi_path.exists():
        print(f"[warn] {fi_path} missing -- skipping the comparison")
        return
    fi = pd.read_csv(fi_path)[["taxon", "permutation_importance_mean"]].rename(
        columns={"permutation_importance_mean": "study_perm_imp"})
    comp = res.merge(fi, on="taxon", how="inner")

    rho, p = spearmanr(comp["tfidf_mean"], comp["study_perm_imp"])
    print(f"\n=== TF-IDF vs permutation importance ===")
    print(f"Spearman rho={rho:+.3f} (p={p:.2e}, n={len(comp)} taxa)")

    # average ranks, not truncated: 16 taxa tied at 126.5 must not read as 126
    comp["tfidf_rank"] = comp["tfidf_mean"].rank(ascending=False)
    comp["perm_rank"] = comp["study_perm_imp"].rank(ascending=False)
    comp["rank_disagreement"] = comp["perm_rank"] - comp["tfidf_rank"]
    comp.to_csv(out / "tfidf_vs_permutation.csv", index=False)

    show = ["taxon", "tfidf_rank", "perm_rank", "rank_disagreement",
            "n_studies_present", "prevalence", "mean_rel_abundance"]
    d = comp.sort_values("rank_disagreement", ascending=False).head(8).copy()
    d["taxon"] = d["taxon"].map(short_name)
    print("\n--- TF-IDF says important, permutation says not (missed by the model) ---")
    print(d[show].to_string(index=False, float_format=lambda v: f"{v:.5f}"))

    d = comp.sort_values("rank_disagreement").head(8).copy()
    d["taxon"] = d["taxon"].map(short_name)
    print("\n--- permutation says important, TF-IDF says not (needs the model to see) ---")
    print(d[show].to_string(index=False, float_format=lambda v: f"{v:.5f}"))

    # scatter
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.scatter(comp["tfidf_mean"], comp["study_perm_imp"], s=18, alpha=0.6, color="#4C78A8")
    ax.set_xscale("symlog", linthresh=1e-6)
    ax.set_yscale("symlog", linthresh=1e-5)
    ax.set_xlabel("TF-IDF (mean across studies)")
    ax.set_ylabel("permutation importance for STUDY")
    ax.set_title(f"TF-IDF vs permutation importance (Spearman rho={rho:.3f})")
    # annotate the extremes of both axes and the biggest disagreements
    mark = pd.concat([comp.nlargest(6, "tfidf_mean"), comp.nlargest(6, "study_perm_imp"),
                      comp.nlargest(4, "rank_disagreement"),
                      comp.nsmallest(4, "rank_disagreement")]).drop_duplicates("taxon")
    for _, r in mark.iterrows():
        ax.annotate(short_name(r["taxon"], 22), (r["tfidf_mean"], r["study_perm_imp"]),
                    fontsize=7, alpha=0.85,
                    xytext=(4, 3), textcoords="offset points")
    fig.tight_layout()
    fig.savefig(out / "tfidf_vs_permutation.png", dpi=130)
    plt.close(fig)
    print(f"[plot] saved {out / 'tfidf_vs_permutation.png'}")

    # ---- what makes each individual study distinctive ----
    long = tfidf.stack().rename("tfidf").reset_index()
    long.columns = ["project", "taxon", "tfidf"]
    per_study = (long.sort_values("tfidf", ascending=False)
                 .groupby("project").head(5)
                 .sort_values(["project", "tfidf"], ascending=[True, False]))
    per_study.to_csv(out / "tfidf_top_per_study.csv", index=False)
    print(f"[save] {out / 'tfidf_top_per_study.csv'}")


if __name__ == "__main__":
    main()
