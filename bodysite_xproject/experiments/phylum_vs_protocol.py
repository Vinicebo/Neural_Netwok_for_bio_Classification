"""Are Proteobacteria / Firmicutes protocol artifacts? (round 4, Task 3; descriptive only)

From the 22/09 meeting: Proteobacteria is present in all 96 studies and may be an artifact;
Firmicutes tops the study-identification ranking perhaps because it has the widest range
between studies. Two checks, no retraining:

1. Abundance vs protocol, WITHIN a body site. Per (study, body site) mean relative abundance
   of Firmicutes, Proteobacteria, Bacteroidota and Actinobacteriota, tested with
   Kruskal-Wallis against the study's Variable_Region and against its Instrument, separately
   in Gut and in Oral (the two sites with enough studies), so protocol is not confused with
   body site. Only levels with >= MIN_STUDIES_PER_LEVEL studies enter a test; 'Unknown' is
   left out. Benjamini-Hochberg over the tests of each analysis (Bonferroni also reported).
   Main analysis excludes the low-quality studies (outputs/low_quality_studies.csv); a
   sensitivity analysis keeps them.

2. Spread vs importance, over all 134 phyla. For the 87 studies the study classifier uses
   (>= 40 samples): sd, range (max - min) and CV of the per-study mean relative abundance,
   against the study permutation importance in outputs/tfidf_vs_permutation.csv. Spearman,
   plus a partial Spearman that controls for mean abundance (abundant phyla have a wide range
   trivially).

Caveat that belongs with every number here: each study uses one variable region and one
lab, so region and lab are confounded -- an association does not show the region causes it.

Writes:
  outputs/phylum_by_study_protocol.csv       per study: metadata modes + mean of every phylum
  outputs/phylum_vs_protocol.csv             one row per Kruskal-Wallis test
  outputs/phylum_spread_vs_importance.csv    one row per phylum
  outputs/phylum_spread_summary.json         the correlations
  outputs/round3/fig_phylum_vs_region.png

Run from bodysite_xproject/:
    python experiments/phylum_vs_protocol.py --config config.yaml
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402
from scipy.stats import false_discovery_control, kruskal, pearsonr, rankdata, spearmanr  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from data import load_dataset  # noqa: E402
from validate import audit_design  # noqa: E402
from plot_round3_explainers import academic_style  # noqa: E402

FOCUS = {"Firmicutes": "d__Bacteria;p__Firmicutes",
         "Proteobacteria": "d__Bacteria;p__Proteobacteria",
         "Bacteroidota": "d__Bacteria;p__Bacteroidota",
         "Actinobacteriota": "d__Bacteria;p__Actinobacteriota"}
FACTORS = ["Variable_Region", "Instrument"]
SITES = ["Gut", "Oral"]
META_COLS = ["Variable_Region", "Instrument", "Sequencing_Type", "Primer_Cut"]
MIN_SAMPLES_PER_PAIR = 5        # same rule as abundance_by_body_site.py
MIN_STUDIES_PER_LEVEL = 3
MIN_SAMPLES_PER_STUDY = 40      # the study classifier's sampling (study_feature_importance.py)
BLUE = "#0072B2"


def mode(s):
    s = s.dropna()
    return s.mode().iloc[0] if len(s) else "Unknown"


def kw_tests(pairs, label):
    rows = []
    for site in SITES:
        sub = pairs[pairs.site_std == site]
        for factor in FACTORS:
            lv = sub[factor].replace({"": "Unknown"}).fillna("Unknown")
            counts = lv[lv != "Unknown"].value_counts()
            levels = counts[counts >= MIN_STUDIES_PER_LEVEL].index.tolist()
            for name in FOCUS:
                groups = [sub.loc[lv == L, name].values for L in levels]
                row = {"analysis": label, "site": site, "factor": factor, "phylum": name,
                       "levels": "; ".join(f"{L} (n={len(g)}, median {np.median(g):.3f})"
                                           for L, g in zip(levels, groups)),
                       "n_levels": len(levels), "n_studies": int(sum(len(g) for g in groups)),
                       "excluded_levels": "; ".join(f"{k} ({v})" for k, v in
                                                    lv.value_counts().items() if k not in levels)}
                if len(levels) >= 2:
                    h, p = kruskal(*groups)
                    row.update({"H": round(float(h), 3), "p": float(p)})
                else:
                    row.update({"H": np.nan, "p": np.nan})
                rows.append(row)
    df = pd.DataFrame(rows)
    ok = df.p.notna()
    df.loc[ok, "p_bh"] = false_discovery_control(df.loc[ok, "p"].values, method="bh")
    df.loc[ok, "p_bonferroni"] = np.minimum(df.loc[ok, "p"] * ok.sum(), 1.0)
    df["n_tests_in_correction"] = int(ok.sum())
    return df


def partial_spearman(x, y, z):
    """Spearman correlation of x and y after removing the (rank) linear effect of z."""
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    res = lambda a: a - np.polyval(np.polyfit(rz, a, 1), rz)  # noqa: E731
    r, p = pearsonr(res(rx), res(ry))
    return float(r), float(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--fig-dir", default="outputs/round3")
    args = ap.parse_args()
    config = yaml.safe_load(open(args.config))
    out = Path(config["out_dir"])

    X, meta = load_dataset(config)
    _, eligible = audit_design(meta, config["min_projects_per_site"])
    m = meta.site_std.isin(eligible).values
    X, meta = X[m].reset_index(drop=True), meta[m].reset_index(drop=True)
    rel = X.div(X.sum(axis=1), axis=0).fillna(0.0)

    md = pd.read_csv(Path(config["prime"]["cache_dir"]) / "sample_metadata.csv",
                     low_memory=False, usecols=["Run", "Project_name"] + META_COLS)
    md["Sequencing_Type"] = md["Sequencing_Type"].astype(str).str.replace("�", "x")
    meta = meta.merge(md, left_on="sample_id", right_on="Run", how="left")
    lowq = set(pd.read_csv(out / "low_quality_studies.csv")["project"])

    # ---- per study: protocol metadata + mean of every phylum ----
    study_meta = meta.groupby("project").agg(
        project_name=("Project_name", mode), n_samples=("Run", "count"),
        body_sites=("site_std", lambda s: "|".join(sorted(s.unique()))),
        **{c: (c, mode) for c in META_COLS})
    study_meta["low_quality"] = study_meta.index.isin(lowq)
    study_means = rel.groupby(meta.project.values).mean()
    per_study = study_meta.join(study_means)
    per_study.to_csv(out / "phylum_by_study_protocol.csv")
    print(f"[protocol] {len(per_study)} studies -> {out / 'phylum_by_study_protocol.csv'}")

    # ---- 1) Kruskal-Wallis within body site ----
    pairs = rel[list(FOCUS.values())].rename(columns={v: k for k, v in FOCUS.items()})
    pairs[["project", "site_std"]] = meta[["project", "site_std"]]
    pairs = pairs.groupby(["project", "site_std"]).agg(
        n=("Firmicutes", "size"), **{n: (n, "mean") for n in FOCUS}).reset_index()
    pairs = pairs[pairs.n >= MIN_SAMPLES_PER_PAIR].join(study_meta[FACTORS + ["low_quality"]],
                                                        on="project")
    tests = pd.concat([kw_tests(pairs[~pairs.low_quality], "main: low-quality excluded"),
                       kw_tests(pairs, "sensitivity: all studies")], ignore_index=True)
    tests.to_csv(out / "phylum_vs_protocol.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 70)
    print("\n=== Kruskal-Wallis, main analysis (low-quality excluded) ===")
    show = ["site", "factor", "phylum", "n_studies", "levels", "H", "p", "p_bh", "p_bonferroni"]
    print(tests[tests.analysis.str.startswith("main")][show].to_string(
        index=False, float_format=lambda v: f"{v:.4f}"))
    sens = tests[tests.analysis.str.startswith("sens")]
    print("\nsensitivity (all studies): tests with p_bh < 0.05:",
          sens.loc[sens.p_bh < 0.05, ["site", "factor", "phylum", "p", "p_bh"]].to_dict("records"))

    # ---- 2) spread vs study importance, 134 phyla ----
    counts = meta.project.value_counts()
    big = counts[counts >= MIN_SAMPLES_PER_STUDY].index
    sm = study_means.loc[study_means.index.isin(big)]
    spread = pd.DataFrame({"mean_of_study_means": sm.mean(), "sd": sm.std(ddof=1),
                           "range": sm.max() - sm.min(), "max": sm.max(), "min": sm.min()})
    spread["cv"] = (spread["sd"] / spread["mean_of_study_means"]).replace([np.inf, -np.inf], np.nan)
    imp = pd.read_csv(out / "tfidf_vs_permutation.csv").set_index("taxon")[
        ["study_perm_imp", "perm_rank", "n_studies_present"]]
    spread = spread.join(imp, how="inner")
    spread["range_rank"] = spread["range"].rank(ascending=False, method="min").astype(int)
    spread = spread.sort_values("range", ascending=False)
    spread.index.name = "taxon"
    spread.to_csv(out / "phylum_spread_vs_importance.csv")

    def corr(df, label):
        r = {"subset": label, "n_phyla": int(len(df))}
        for col in ["range", "sd", "cv", "mean_of_study_means"]:
            v = df[[col, "study_perm_imp"]].dropna()
            rho, p = spearmanr(v[col], v["study_perm_imp"])
            r[f"spearman_{col}"] = {"rho": round(float(rho), 3), "p": float(p), "n": int(len(v))}
        pr, pp = partial_spearman(df["range"], df["study_perm_imp"], df["mean_of_study_means"])
        r["partial_spearman_range_given_mean"] = {"rho": round(pr, 3), "p": pp}
        return r

    detected = spread[spread["n_studies_present"] > 0]
    positive = spread[spread["study_perm_imp"] > 0]
    fi = spread.loc["d__Bacteria;p__Firmicutes"]
    summary = {
        "n_studies": int(len(sm)), "studies_rule": f">= {MIN_SAMPLES_PER_STUDY} samples",
        "correlations": [corr(spread, "all 134 phyla"),
                         corr(detected, "phyla detected in at least one study"),
                         corr(positive, "phyla with positive study importance")],
        "firmicutes": {"range": round(float(fi["range"]), 4), "range_rank": int(fi["range_rank"]),
                       "perm_rank": int(fi["perm_rank"]), "sd": round(float(fi["sd"]), 4)},
        "top10_by_range": [{"taxon": t.split("p__")[-1], "range": round(float(r["range"]), 3),
                            "perm_rank": int(r["perm_rank"])}
                           for t, r in spread.head(10).iterrows()],
        "caveat": "region and lab are confounded (one region per study); association, not cause",
    }
    (out / "phylum_spread_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== spread vs study importance ===")
    for c in summary["correlations"]:
        print(f"{c['subset']:40s} n={c['n_phyla']:3d}  range rho={c['spearman_range']['rho']:+.2f} "
              f"(p={c['spearman_range']['p']:.1e})  sd rho={c['spearman_sd']['rho']:+.2f}  "
              f"cv rho={c['spearman_cv']['rho']:+.2f}  mean rho="
              f"{c['spearman_mean_of_study_means']['rho']:+.2f}  partial(range|mean) rho="
              f"{c['partial_spearman_range_given_mean']['rho']:+.2f} "
              f"(p={c['partial_spearman_range_given_mean']['p']:.1e})")
    print("Firmicutes:", summary["firmicutes"])
    print("top 10 by range:", [(d["taxon"], d["range"], d["perm_rank"]) for d in summary["top10_by_range"]])

    # ---- figure: per-study abundance by variable region, Gut and Oral ----
    academic_style()
    main_pairs = pairs[~pairs.low_quality]
    main_tests = tests[tests.analysis.str.startswith("main") & (tests.factor == "Variable_Region")]
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.4), sharey=False)
    rng = np.random.default_rng(42)
    for i, site in enumerate(SITES):
        sub = main_pairs[main_pairs.site_std == site]
        lv = sub["Variable_Region"].fillna("Unknown")
        counts = lv[lv != "Unknown"].value_counts()
        levels = counts[counts >= MIN_STUDIES_PER_LEVEL].index.tolist()
        for j, name in enumerate(FOCUS):
            ax = axes[i, j]
            shown = sub.loc[lv.isin(levels), name].values
            for k, L in enumerate(levels):
                y = sub.loc[lv == L, name].values
                ax.scatter(k + rng.uniform(-0.18, 0.18, len(y)), y, s=20, color=BLUE, alpha=0.8,
                           edgecolors="white", linewidths=0.4, zorder=3)
                ax.plot([k - 0.28, k + 0.28], [np.median(y)] * 2, color="black", lw=1.6, zorder=4)
            # headroom so the test annotation never sits on a data point
            lo_, hi_ = shown.min(), shown.max()
            ax.set_ylim(max(0.0, lo_ - 0.05 * (hi_ - lo_)) if lo_ > 0.02 else -0.02 * hi_,
                        hi_ + 0.28 * (hi_ - lo_))
            ax.set_xticks(range(len(levels)))
            ax.set_xticklabels([f"{L}\n(n={int(counts[L])})" for L in levels], fontsize=8.5)
            ax.set_xlim(-0.6, len(levels) - 0.4)
            ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
            ax.grid(axis="x", visible=False)
            t = main_tests[(main_tests.site == site) & (main_tests.phylum == name)].iloc[0]
            ax.text(0.98, 0.97, f"KW p = {t.p:.2g}\nBH q = {t.p_bh:.2g}", transform=ax.transAxes,
                    ha="right", va="top", fontsize=8, color="#444444")
            if i == 0:
                ax.set_title(name)
            if j == 0:
                ax.set_ylabel(f"{site}\nmean relative abundance")
    fig.suptitle("Relative abundance per study, by variable region "
                 "(one dot = one study within one body site)", fontsize=12, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "fig_phylum_vs_region.png", dpi=200)
    plt.close(fig)
    print(f"\n[plot] {fig_dir / 'fig_phylum_vs_region.png'}")


if __name__ == "__main__":
    main()
