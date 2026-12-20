"""Which studies have a lot of Patescibacteria, and from which body site (round 5, Task 3).

Patescibacteria (the candidate phyla radiation, CPR; mostly Saccharibacteria/TM7 in the
human mouth) was one of the phyla with a strong study signal. This lists, per study and per
(study, body site) pair, its mean relative abundance and prevalence, with the protocol
columns that could explain a study effect.

Eligible samples only (6 body sites), pipeline default (no unassigned filter, 96 studies).
Relative abundance per sample, then averaged (as in the workbook). A (study, body site) pair
needs >= 5 samples, as in abundance_by_body_site.py.

Writes:
    outputs/patescibacteria_by_study.csv           one row per study
    outputs/patescibacteria_by_study_and_site.csv  one row per (study, body site) pair
    outputs/patescibacteria_summary.json           top 15 studies, distribution by body site
    outputs/round5/fig_patescibacteria.png

Run from bodysite_xproject/:
    python experiments/patescibacteria_by_study.py --config config.yaml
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from data import load_dataset  # noqa: E402
from validate import audit_design  # noqa: E402
from abundance_by_body_site import MIN_SAMPLES, SITE_ORDER, academic_style  # noqa: E402

PATES = "d__Bacteria;p__Patescibacteria"
CUTOFF = 0.70
BLUE, VERM = "#0072B2", "#D55E00"
LABEL_GAP = 0.0019   # vertical spacing of the study labels, in relative abundance


def mode(s):
    mo = s.dropna().mode()
    return mo.iloc[0] if len(mo) else "Unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--fig-dir", default="outputs/round5")
    args = ap.parse_args()
    config = yaml.safe_load(open(args.config))
    out = Path(config["out_dir"])
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    X, meta = load_dataset(config)
    _, eligible = audit_design(meta, config["min_projects_per_site"])
    m = meta.site_std.isin(eligible).values
    X, meta = X[m].reset_index(drop=True), meta[m].reset_index(drop=True)
    md = pd.read_csv(Path(config["prime"]["cache_dir"]) / "sample_metadata.csv",
                     low_memory=False)[["Run", "Project_name", "Variable_Region",
                                        "Instrument", "Country"]]
    meta = meta.merge(md, left_on="sample_id", right_on="Run", how="left")
    depth = X.sum(axis=1).values
    meta["pates_rel"] = X[PATES].values / depth
    meta["pates_reads"] = X[PATES].values
    meta["depth"] = depth

    lowq = set(pd.read_csv(out / "low_quality_studies.csv")["project"])
    ra = pd.read_csv(out / "read_assignment_by_study.csv", index_col="project")

    def describe(d):
        return pd.Series({
            "n_samples": len(d),
            "mean_rel": d.pates_rel.mean(),
            "median_rel": d.pates_rel.median(),
            "prevalence": (d.pates_reads > 0).mean(),
            "pooled_share": d.pates_reads.sum() / d.depth.sum(),
        })

    study = meta.groupby("project").apply(describe, include_groups=False)
    info = meta.groupby("project").agg(
        name=("Project_name", mode),
        body_sites=("site_std", lambda s: "|".join(f"{k}:{v}" for k, v in
                                                    s.value_counts().items())),
        region=("Variable_Region", mode), instrument=("Instrument", mode),
        country=("Country", mode))
    study = info.join(study)
    study["n_samples"] = study.n_samples.astype(int)
    study["low_quality"] = study.index.isin(lowq)
    study["removed_filter70_no_domain"] = study.index.map(ra.pct_unassigned_no_domain > CUTOFF)
    study["removed_filter70_no_phylum"] = study.index.map(ra.pct_not_assigned_to_phylum > CUTOFF)
    study = study.sort_values("mean_rel", ascending=False)
    study.round(6).to_csv(out / "patescibacteria_by_study.csv")

    pairs = meta.groupby(["project", "site_std"]).apply(describe, include_groups=False)
    pairs = pairs.reset_index().join(info, on="project")
    pairs["n_samples"] = pairs.n_samples.astype(int)
    pairs["low_quality"] = pairs.project.isin(lowq)
    pairs["kept"] = pairs.n_samples >= MIN_SAMPLES
    pairs = pairs.sort_values("mean_rel", ascending=False)
    pairs.round(6).to_csv(out / "patescibacteria_by_study_and_site.csv", index=False)
    kp = pairs[pairs.kept]

    site_reads = meta.groupby("site_std").pates_reads.sum()
    by_site = {}
    for s in SITE_ORDER:
        d = kp[kp.site_std == s]
        by_site[s] = {
            "n_pairs": int(len(d)), "median_of_study_means": round(float(d.mean_rel.median()), 5),
            "max_of_study_means": round(float(d.mean_rel.max()), 5),
            "n_pairs_above_1pct": int((d.mean_rel > 0.01).sum()),
            "share_of_all_patescibacteria_reads": round(float(site_reads[s] / site_reads.sum()), 4),
            "share_of_samples_with_patescibacteria": round(float(
                (meta[meta.site_std == s].pates_reads > 0).mean()), 4),
            "pooled_share_of_site_reads": round(float(
                site_reads[s] / meta[meta.site_std == s].depth.sum()), 5)}
    top15 = study.head(15)
    summary = {
        "n_studies": int(len(study)), "n_pairs_kept": int(len(kp)),
        "n_studies_with_patescibacteria": int((study.prevalence > 0).sum()),
        "by_body_site": by_site,
        "top15_studies": [{"project": p, "name": r["name"], "body_sites": r.body_sites,
                           "mean_rel": round(float(r.mean_rel), 5),
                           "prevalence": round(float(r.prevalence), 3),
                           "region": r.region, "instrument": r.instrument,
                           "country": r.country, "low_quality": bool(r.low_quality)}
                          for p, r in top15.iterrows()],
        "top15_body_site_composition": top15.body_sites.str.split("|").explode()
        .str.split(":").str[0].value_counts().to_dict(),
        "definition": "per-sample relative abundance, averaged within the study or the "
                      "(study, body site) pair; pairs need >= 5 samples"}
    (out / "patescibacteria_summary.json").write_text(json.dumps(summary, indent=2,
                                                                 ensure_ascii=False))

    # ---- figure: one dot per (study, body site), as in fig2b ----
    academic_style()
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    rng = np.random.default_rng(42)
    labelled = set(kp.head(6).index)
    for i, s in enumerate(SITE_ORDER):
        d = kp[kp.site_std == s]
        x = i + rng.uniform(-0.22, 0.22, len(d))
        good = ~d.low_quality.values
        ax.scatter(x[good], d.mean_rel.values[good], s=24, color=BLUE, alpha=0.85,
                   edgecolors="white", linewidths=0.4, zorder=3)
        ax.scatter(x[~good], d.mean_rel.values[~good], s=40, color=BLUE, marker="x",
                   linewidths=1.4, zorder=4)
        med = d.mean_rel.median()
        ax.plot([i - 0.3, i + 0.3], [med, med], color="black", lw=1.6, zorder=5)
        # labels in a column to the right of the dots, spaced so they never overlap
        lab = sorted([(r.mean_rel, xi, r["name"]) for xi, (idx, r) in zip(x, d.iterrows())
                      if idx in labelled], reverse=True)
        y_text = None
        for y, xi, name in lab:
            y_text = y if y_text is None else min(y, y_text - LABEL_GAP)
            ax.annotate(name, (xi, y), xytext=(i + 0.42, y_text), textcoords="data",
                        fontsize=7.5, va="center", color="#333333",
                        arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6,
                                        shrinkA=0, shrinkB=3))
    ax.set_xticks(range(len(SITE_ORDER)))
    ax.set_xticklabels([f"{s}\n(n={int((kp.site_std == s).sum())})" for s in SITE_ORDER],
                       fontsize=8.5)
    ax.set_xlim(-0.6, len(SITE_ORDER) - 0.4)
    ax.set_ylim(bottom=-0.002)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Mean relative abundance of Patescibacteria\n"
                  "(one dot = one study within one body site)")
    ax.set_title("Patescibacteria per study, by body site")
    handles = [Line2D([], [], ls="", marker="o", color=BLUE, label="study"),
               Line2D([], [], ls="", marker="x", color=BLUE, markersize=7,
                      label="low-quality study"),
               Line2D([], [], color="black", lw=1.6, label="median across studies")]
    ax.legend(handles=handles, loc="upper right")
    fig.tight_layout()
    path = fig_dir / "fig_patescibacteria.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)

    pd.set_option("display.width", 250)
    print(top15[["name", "body_sites", "mean_rel", "prevalence", "region", "instrument",
                 "country", "low_quality"]].round(4).to_string())
    print(json.dumps({k: summary[k] for k in ["n_studies", "n_pairs_kept",
                                              "n_studies_with_patescibacteria",
                                              "by_body_site",
                                              "top15_body_site_composition"]}, indent=2))
    print(f"[plot] {path}")


if __name__ == "__main__":
    main()
