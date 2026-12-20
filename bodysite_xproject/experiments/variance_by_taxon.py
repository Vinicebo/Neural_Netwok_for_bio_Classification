"""How much of the between-project variation of each taxon is body site (round 5, Task 4c).

The professor asked for the variance, across projects, of each phylum's mean relative
abundance (workbook tab "Variance by project"), and suggested that Actinobacteriota varies a
lot between studies because of body site (skin is rich in Actinobacteria). Variance grows with
abundance, so this also reports the coefficient of variation (SD / mean) and the range.

Two levels:
  * project level: one mean per project (per-sample relative abundance averaged over the
    project's modelled samples) -> variance, SD, mean, CV, range, projects where present.
    These are the numbers in the workbook tab, recomputed here.
  * (project, body site) level: one mean per pair with >= 5 samples, as in
    abundance_by_body_site.py -> eta^2 of body site = SS_between_sites / SS_total over the
    pair means, every pair weighted equally (abundance_by_body_site.eta_squared). This is the
    share of the variation among (project, body site) means that body site explains; the rest
    is project-to-project variation within a body site. It is computed with every study and
    without the low-quality studies (outputs/low_quality_studies.csv).

Taxa: the 134 phyla, and the 50 most abundant named genera (largest mean of the project
means; columns whose genus field is empty, '...;__', are not genera and are left out).
Pipeline default: no unassigned filter, 96 studies.

Writes:
    outputs/variance_by_taxon.csv
    outputs/variance_by_taxon_summary.json
    outputs/round5/fig_variance_by_taxon.png

Run from bodysite_xproject/:
    python experiments/variance_by_taxon.py --config config.yaml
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
from matplotlib.colors import Normalize  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from data import load_dataset  # noqa: E402
from validate import audit_design  # noqa: E402
from abundance_by_body_site import MIN_SAMPLES, SITE_ORDER, academic_style, eta_squared  # noqa: E402
from exclude_low_quality import rank_config  # noqa: E402

N_GENERA = 50
MIN_MEAN_PLOT = 1e-4   # the phylum panel shows phyla above this mean (the rest sit on SD ~ mean)
ETA_MAX = 0.6          # top of the colour scale; the largest eta^2 here is ~0.55
# label positions (data coordinates) chosen so the labels do not overlap
PHYLUM_LABELS = {"Firmicutes": (0.55, 0.095), "Proteobacteria": (0.2, 0.42),
                 "Unassigned (no domain)": (0.018, 0.42), "Bacteroidota": (0.33, 0.042),
                 "Actinobacteriota": (0.035, 0.068), "Fusobacteriota": (0.09, 0.017),
                 "Patescibacteria": (0.035, 0.0024)}
GENUS_LABELS = {"Lysobacter": (0.0075, 0.17), "Mitochondria": (0.017, 0.24),
                "Lactobacillus": (0.029, 0.17), "Staphylococcus": (0.05, 0.24),
                "Bacteroides": (0.075, 0.17), "Streptococcus": (0.15, 0.055)}
NAMED = {"d__Bacteria;p__Firmicutes": "Firmicutes",
         "d__Bacteria;p__Proteobacteria": "Proteobacteria",
         "d__Bacteria;p__Bacteroidota": "Bacteroidota",
         "d__Bacteria;p__Actinobacteriota": "Actinobacteriota",
         "d__Bacteria;p__Patescibacteria": "Patescibacteria"}


def short(taxon):
    if taxon.startswith("Unassigned"):
        return "Unassigned (no domain)"
    parts = [p for p in taxon.split(";") if p != "__"]
    last = parts[-1]
    if len(parts) == 1:
        return f"{last.replace('d__', '')}, no phylum"
    return last.split("__", 1)[1]


def load(config):
    X, meta = load_dataset(config)
    _, eligible = audit_design(meta, config["min_projects_per_site"])
    m = meta.site_std.isin(eligible).values
    X, meta = X[m].reset_index(drop=True), meta[m].reset_index(drop=True)
    rel = X.div(X.sum(axis=1), axis=0).fillna(0.0)
    return rel, meta


def table(rel, meta, taxa, level, lowq):
    proj = rel[taxa].groupby(meta.project.values).mean()          # projects x taxa
    n = meta.groupby(["project", "site_std"]).size()
    pair = rel[taxa].groupby([meta.project.values, meta.site_std.values]).mean()
    pair = pair[(n.reindex(pair.index) >= MIN_SAMPLES).values]
    sites = pair.index.get_level_values(1).values
    good = ~pair.index.get_level_values(0).isin(lowq)
    rows = []
    for t in taxa:
        v = proj[t]
        rows.append({
            "level": level, "taxon": t, "name": short(t),
            "mean_of_project_means": v.mean(), "variance": v.var(ddof=1), "sd": v.std(ddof=1),
            "cv": v.std(ddof=1) / v.mean() if v.mean() > 0 else np.nan,
            "min": v.min(), "max": v.max(), "range": v.max() - v.min(),
            "n_projects_present": int((v > 0).sum()), "n_projects": len(v),
            "n_pairs": len(pair), "n_pairs_no_lowq": int(good.sum()),
            "eta2_body_site": (eta_squared(pair[t], sites)
                               if pair[t].var() > 0 else np.nan),
            "eta2_body_site_no_lowq": (eta_squared(pair[t][good], sites[good])
                                       if pair[t][good].var() > 0 else np.nan),
            **{f"median_{s}": pair[t][sites == s].median() for s in SITE_ORDER},
        })
    df = pd.DataFrame(rows)
    df["rank_variance"] = df.variance.rank(ascending=False, method="min").astype(int)
    df["rank_cv"] = df.cv.rank(ascending=False, method="min")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--fig-dir", default="outputs/round5")
    args = ap.parse_args()
    base = yaml.safe_load(open(args.config))
    if base.get("max_unassigned_fraction") is not None:
        raise SystemExit("run with the pipeline default (max_unassigned_fraction: null)")
    out = Path(base["out_dir"])
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    lowq = set(pd.read_csv(out / "low_quality_studies.csv")["project"])

    rel, meta = load(rank_config(base, "phylum"))
    phy = table(rel, meta, list(rel.columns), "phylum", lowq)
    del rel

    rel, meta = load(rank_config(base, "genus"))
    named = [c for c in rel.columns if not c.endswith(";__") and not c.startswith("Unassigned")]
    proj_mean = rel[named].groupby(meta.project.values).mean().mean()
    top = proj_mean.sort_values(ascending=False).head(N_GENERA).index.tolist()
    gen = table(rel, meta, top, "genus", lowq)
    del rel

    df = pd.concat([phy, gen], ignore_index=True)
    df.to_csv(out / "variance_by_taxon.csv", index=False)

    # the round-3 eta^2 (abundance_by_body_site_summary.json) must be reproduced
    ref = json.loads((out / "abundance_by_body_site_summary.json").read_text())["eta_squared"]
    p = phy.set_index("taxon")
    check = {name: {"round3": ref[name], "here": round(float(p.loc[t, "eta2_body_site_no_lowq"]), 4)}
             for t, name in NAMED.items() if name in ref}

    # SDs against the round-4 protocol table, which uses only the 87 projects with >= 40 samples
    spread = pd.read_csv(out / "phylum_spread_vs_importance.csv").set_index("taxon")
    sd87 = {NAMED[t]: {"sd_96": round(float(p.loc[t, "sd"]), 4),
                       "sd_87": round(float(spread.loc[t, "sd"]), 4)} for t in NAMED}

    def top10(d, col):
        cols = ["name", "variance", "sd", "mean_of_project_means", "cv", "range",
                "n_projects_present", "eta2_body_site", "eta2_body_site_no_lowq"]
        return d.sort_values(col, ascending=False).head(10)[cols].round(5).to_dict("records")

    summary = {"eta2_check_vs_round3": check, "sd_96_vs_87_projects": sd87,
               "phylum_top10_by_variance": top10(phy, "variance"),
               "phylum_top10_by_cv": top10(phy[phy.n_projects_present >= 10], "cv"),
               "phylum_top10_by_cv_note": "phyla present in >= 10 projects (a phylum seen in "
                                          "1-2 projects has a huge CV from one value)",
               "genus_top10_by_variance": top10(gen, "variance"),
               "named_phyla": p.loc[list(NAMED), ["name", "variance", "sd",
                                                  "mean_of_project_means", "cv",
                                                  "eta2_body_site", "eta2_body_site_no_lowq"]
                                    + [f"median_{s}" for s in SITE_ORDER]]
               .round(5).to_dict("records")}
    (out / "variance_by_taxon_summary.json").write_text(json.dumps(summary, indent=2))

    # ---- figure: SD across projects vs mean, colour = eta^2 of body site ----
    academic_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    norm = Normalize(0, ETA_MAX)
    cmap = plt.get_cmap("Blues")
    shown = phy[phy.mean_of_project_means >= MIN_MEAN_PLOT]
    panels = [(axes[0], shown, PHYLUM_LABELS, (1e-4, 1.0), (2e-4, 1.0),
               f"Phyla with mean ≥ {MIN_MEAN_PLOT:.2%} ({len(shown)} of {len(phy)})"),
              (axes[1], gen, GENUS_LABELS, (2e-3, 0.3), (3e-3, 0.35),
               f"Top {N_GENERA} genera by mean abundance")]
    for ax, d, labels, xlim, ylim, title in panels:
        e = d.eta2_body_site.fillna(0).clip(0, ETA_MAX)
        sc = ax.scatter(d.mean_of_project_means, d.sd, c=e, cmap=cmap, norm=norm, s=38,
                        edgecolors="#555555", linewidths=0.5, zorder=3)
        xx = np.array([min(xlim[0], ylim[0]), max(xlim[1], ylim[1])])
        ax.plot(xx, xx, ls="--", lw=0.8, color="#999999", zorder=1)
        x0 = 10 ** (np.log10(xlim[0]) + 0.3 * np.log10(xlim[1] / xlim[0]))
        ax.text(x0, x0 / 1.6, "SD = mean", fontsize=8, color="#777777", ha="left", va="top")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xlabel("Mean of the project means (relative abundance)")
        ax.set_title(title)
        idx = d.set_index("name")
        for name, (xt, yt) in labels.items():
            r = idx.loc[name]
            ax.annotate(name, (r.mean_of_project_means, r.sd), xytext=(xt, yt),
                        textcoords="data", fontsize=8.5, ha="center", va="center",
                        arrowprops=dict(arrowstyle="-", color="#888888", lw=0.6,
                                        shrinkA=2, shrinkB=4))
    axes[0].set_ylabel("SD of the project means")
    cb = fig.colorbar(sc, ax=axes, fraction=0.025, pad=0.02, extend="max")
    cb.set_label("η² of body site (share of the variation among\n(project, body site) means)")
    fig.suptitle("Variation of mean relative abundance across projects", fontsize=12)
    path = fig_dir / "fig_variance_by_taxon.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(json.dumps({k: summary[k] for k in ["eta2_check_vs_round3", "sd_96_vs_87_projects"]},
                     indent=2))
    pd.set_option("display.width", 250)
    cols = ["name", "variance", "sd", "mean_of_project_means", "cv", "range",
            "n_projects_present", "eta2_body_site", "eta2_body_site_no_lowq", "rank_cv"]
    print(phy.sort_values("variance", ascending=False).head(12)[cols].round(4).to_string())
    print(phy[phy.n_projects_present >= 10].sort_values("cv", ascending=False).head(10)[cols]
          .round(4).to_string())
    print(gen.sort_values("variance", ascending=False).head(10)[cols].round(4).to_string())
    print(f"[save] {out / 'variance_by_taxon.csv'}  [plot] {path}")


if __name__ == "__main__":
    main()
