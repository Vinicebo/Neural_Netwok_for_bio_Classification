"""Abundance of the professor's three phyla, broken down BY BODY SITE (22/09 meeting).

The earlier figure (fig2_confound_body_sites) plotted one dot per STUDY, averaging all of a
study's samples together. For a study that sampled gut and oral, that average mixes two body
sites, so body site and study were tangled in the same number. Here each dot is one study
WITHIN one body site: the mean relative abundance of the phylum over that study's samples
from that body site only.

  * spread inside one body-site column  = study-to-study variation (study effect)
  * difference between body-site columns = body-site effect
  * colour = whether the study sampled a single body site or several, so the earlier
    single-site hypothesis is still visible, now tested within each body site
  * cross marker = low-quality studies (>40% unassigned reads or zero Firmicutes)

Per the meeting, Bacteroidota (Bacteroidetes) replaces Patescibacteria.

Descriptive only: relative abundance is computed locally; the pipeline is untouched.

Run from bodysite_xproject/:
    python experiments/abundance_by_body_site.py --config config.yaml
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
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402
from scipy.stats import mannwhitneyu, spearmanr  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import load_dataset  # noqa: E402
from validate import audit_design  # noqa: E402

FOCUS = {"Firmicutes": "d__Bacteria;p__Firmicutes",
         "Proteobacteria": "d__Bacteria;p__Proteobacteria",
         "Bacteroidota": "d__Bacteria;p__Bacteroidota"}
UNASSIGNED = ["d__Archaea;__", "d__Bacteria;__", "d__Eukaryota;__", "Unassigned;__"]
SITE_ORDER = ["Gut", "Oral", "Skin", "Urogenital", "Nasal", "LowerAirway"]
MIN_SAMPLES = 5          # a (study, body site) pair needs this many samples to get a dot
MIN_GROUP = 5            # within-site test needs this many studies in each group
UNASSIGNED_CUTOFF = 0.40  # the professor's threshold for a low-quality study

SINGLE, MULTI = "#0072B2", "#D55E00"   # Okabe-Ito blue / vermillion


def eta_squared(y, groups):
    """Share of the variance of y explained by the grouping (one-way ANOVA effect size),
    each observation weighted equally."""
    y, groups = np.asarray(y, dtype=float), np.asarray(groups)
    ss_total = ((y - y.mean()) ** 2).sum()
    ss_between = sum((groups == g).sum() * (y[groups == g].mean() - y.mean()) ** 2
                     for g in np.unique(groups))
    return float(ss_between / ss_total)


def academic_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.6,
        "axes.axisbelow": True, "figure.facecolor": "white", "savefig.facecolor": "white",
        "legend.frameon": True, "legend.edgecolor": "#bbbbbb", "legend.framealpha": 1.0,
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--fig-dir", default="outputs/round3")
    args = ap.parse_args()
    config = yaml.safe_load(open(args.config))
    out = Path(config["out_dir"])
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    X, meta = load_dataset(config)
    _, eligible = audit_design(meta, config["min_projects_per_site"])
    m = meta.site_std.isin(eligible).values
    X, meta = X[m].reset_index(drop=True), meta[m].reset_index(drop=True)
    rel = X.div(X.sum(axis=1), axis=0).fillna(0.0)

    md = pd.read_csv(Path(config["prime"]["cache_dir"]) / "sample_metadata.csv",
                     low_memory=False)[["Run", "Project_name"]]
    meta = meta.merge(md, left_on="sample_id", right_on="Run", how="left")
    meta["unassigned"] = rel[UNASSIGNED].sum(axis=1).values
    for name, col in FOCUS.items():
        meta[name] = rel[col].values

    # study-level attributes: how many body sites, and the quality flags
    per_study = meta.groupby("project").agg(
        project_name=("Project_name", lambda s: s.mode().iloc[0]),
        n_body_sites=("site_std", "nunique"),
        unassigned_mean=("unassigned", "mean"),
        firmicutes_mean=("Firmicutes", "mean"))
    per_study["low_quality"] = ((per_study.unassigned_mean > UNASSIGNED_CUTOFF)
                                | (per_study.firmicutes_mean == 0))

    # one row per (study, body site)
    pairs = meta.groupby(["project", "site_std"]).agg(
        n_samples=("Run", "count"), **{n: (n, "mean") for n in FOCUS})
    pairs = pairs.reset_index().join(per_study, on="project")
    n_pairs_all = len(pairs)
    pairs = pairs[pairs.n_samples >= MIN_SAMPLES].copy()
    pairs["study_type"] = np.where(pairs.n_body_sites == 1, "single-site", "multi-site")
    pairs.to_csv(out / "abundance_by_study_and_site.csv", index=False)
    print(f"[pairs] {len(pairs)} (study, body site) pairs kept of {n_pairs_all} "
          f"(>= {MIN_SAMPLES} samples)")

    # ---- statistics ----
    stats = {"min_samples_per_pair": MIN_SAMPLES, "n_pairs": int(len(pairs)),
             "low_quality_studies": sorted(per_study.index[per_study.low_quality]),
             "by_phylum": {}}
    # (a) the original study-level test, now with Bacteroidota
    study_means = meta.groupby("project")[list(FOCUS)].mean().join(per_study.n_body_sites)
    for name in FOCUS:
        rho, p = spearmanr(study_means.n_body_sites, study_means[name])
        single = study_means.loc[study_means.n_body_sites == 1, name]
        multi = study_means.loc[study_means.n_body_sites >= 2, name]
        stats["by_phylum"][name] = {
            "study_level": {"spearman_rho": float(rho), "spearman_p": float(p),
                            "mean_single": float(single.mean()),
                            "mean_multi": float(multi.mean()),
                            "mannwhitney_p": float(mannwhitneyu(single, multi).pvalue)},
            "within_site": {}}
    # (b) the same comparison WITHIN each body site
    for site in SITE_ORDER:
        sub = pairs[pairs.site_std == site]
        for name in FOCUS:
            s = sub.loc[sub.study_type == "single-site", name]
            mu = sub.loc[sub.study_type == "multi-site", name]
            entry = {"n_studies": int(len(sub)), "n_single": int(len(s)),
                     "n_multi": int(len(mu)), "median": float(sub[name].median()),
                     "min": float(sub[name].min()), "max": float(sub[name].max())}
            if len(s) >= MIN_GROUP and len(mu) >= MIN_GROUP:
                entry["mannwhitney_p"] = float(mannwhitneyu(s, mu).pvalue)
            stats["by_phylum"][name]["within_site"][site] = entry
    # (c) how much of the between-study spread body site explains: eta^2 of body site on the
    # per-(study, site) means, every pair weighted equally, low-quality studies excluded
    good = pairs[~pairs.low_quality]
    stats["eta_squared"] = {
        "definition": "SS_between_sites / SS_total over (study, body site) mean abundances, "
                      "unweighted, low-quality studies excluded",
        "n_pairs": int(len(good)),
        **{name: round(eta_squared(good[name], good.site_std), 4) for name in FOCUS}}
    gut_f = good.loc[good.site_std == "Gut", "Firmicutes"]
    stats["gut_firmicutes_range"] = {"min": round(float(gut_f.min()), 4),
                                     "max": round(float(gut_f.max()), 4),
                                     "n_studies": int(len(gut_f))}
    (out / "abundance_by_body_site_summary.json").write_text(json.dumps(stats, indent=2))

    for name in FOCUS:
        sl = stats["by_phylum"][name]["study_level"]
        print(f"\n{name}: study-level rho={sl['spearman_rho']:+.2f} (p={sl['spearman_p']:.2f}), "
              f"MW p={sl['mannwhitney_p']:.2f}")
        for site, e in stats["by_phylum"][name]["within_site"].items():
            mw = e.get("mannwhitney_p")
            print(f"  {site:12s} n={e['n_studies']:3d} (single {e['n_single']}, multi "
                  f"{e['n_multi']})  median={e['median']:.3f}  range=[{e['min']:.3f}, "
                  f"{e['max']:.3f}]  " + (f"MW p={mw:.2f}" if mw is not None else "MW n/a"))
    eta = stats["eta_squared"]
    gr = stats["gut_firmicutes_range"]
    print(f"\neta^2 of body site ({eta['n_pairs']} pairs, low-quality excluded): "
          + ", ".join(f"{n} {eta[n]:.2f}" for n in FOCUS)
          + f" | Gut Firmicutes {gr['min']:.0%}-{gr['max']:.0%} over {gr['n_studies']} studies")

    # ---- figure ----
    academic_style()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=False)
    rng = np.random.default_rng(42)
    for ax, name in zip(axes, FOCUS):
        for i, site in enumerate(SITE_ORDER):
            sub = pairs[pairs.site_std == site]
            x = i + rng.uniform(-0.22, 0.22, len(sub))
            for stype, color in [("single-site", SINGLE), ("multi-site", MULTI)]:
                mk = (sub.study_type == stype).values
                good, bad = mk & ~sub.low_quality.values, mk & sub.low_quality.values
                ax.scatter(x[good], sub[name].values[good], s=22, color=color, alpha=0.85,
                           edgecolors="white", linewidths=0.4, zorder=3)
                ax.scatter(x[bad], sub[name].values[bad], s=40, color=color, marker="x",
                           linewidths=1.4, zorder=4)
            med = sub[name].median()
            ax.plot([i - 0.3, i + 0.3], [med, med], color="black", lw=1.6, zorder=5)
        ax.set_xticks(range(len(SITE_ORDER)))
        ax.set_xticklabels([f"{s}\n(n={int((pairs.site_std == s).sum())})" for s in SITE_ORDER],
                           fontsize=8.5)
        ax.set_xlim(-0.6, len(SITE_ORDER) - 0.4)
        ax.set_ylim(-0.03, 1.0)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_title(name)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Mean relative abundance\n(one dot = one study within one body site)")
    handles = [Line2D([], [], ls="", marker="o", color=SINGLE, label="single-site study"),
               Line2D([], [], ls="", marker="o", color=MULTI, label="multi-site study"),
               Line2D([], [], ls="", marker="x", color="#444444", markersize=7,
                      label="low-quality study (>40% unassigned or zero Firmicutes)"),
               Line2D([], [], color="black", lw=1.6, label="median across studies")]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Relative abundance per study, by body site", fontsize=12, y=0.99)
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    path = fig_dir / "fig2b_abundance_by_body_site.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"\n[plot] {path}")


if __name__ == "__main__":
    main()
