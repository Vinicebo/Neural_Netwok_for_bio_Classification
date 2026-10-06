"""Per-study abundance profile, keyed by how many body sites the study covers.

Answers the professor's question directly: "what is the mean Firmicutes per study,
and how many different body sites does that study have?"

The hypothesis under test is a confound: studies that sample a SINGLE body site may
be the ones driving the abundance extremes, which would explain why Firmicutes /
Proteobacteria / Patescibacteria identify the study so well -- the study classifier
would partly be reading body site, not technical batch.

Descriptive only: relative abundance is computed locally here and the pipeline's
`normalization` setting is untouched.

Run from bodysite_xproject/:
    python experiments/study_taxon_profile.py --config config.yaml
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
from scipy.stats import mannwhitneyu, spearmanr  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import load_dataset  # noqa: E402
from validate import audit_design  # noqa: E402

# The three phyla the professor flagged as suspected amplification bias, plus
# Bacteroidota (Bacteroidetes), which she asked to see in figure 2 instead of
# Patescibacteria. Patescibacteria stays here so the earlier numbers remain reproducible.
FOCUS = {
    "firmicutes": "p__Firmicutes",
    "proteobacteria": "p__Proteobacteria",
    "patescibacteria": "p__Patescibacteria",
    "bacteroidota": "p__Bacteroidota",
}
# Studies she found with zero Firmicutes -- used only to CHECK our data-derived
# flag, never to define it. These are PRIME `Project_name`, not BioProject.
HER_ZERO_FIRMICUTES = ["SABS-KR-2023", "CFNS-DE-2025", "CHDH-CN-2024",
                       "CORE-US-2025", "MILKM-RU-2024"]


def resolve(colnames, suffix):
    """Find the full taxon column ending in `suffix` (e.g. 'p__Firmicutes')."""
    hits = [c for c in colnames if c.endswith(suffix)]
    if not hits:
        raise KeyError(f"no column ending in {suffix!r}")
    if len(hits) > 1:
        raise KeyError(f"ambiguous {suffix!r}: {hits}")
    return hits[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    config = yaml.safe_load(open(args.config))
    out = Path(config["out_dir"])
    out.mkdir(parents=True, exist_ok=True)

    X, meta = load_dataset(config)
    _, eligible = audit_design(meta, config["min_projects_per_site"])
    m = meta.site_std.isin(eligible).values
    X, meta = X[m].reset_index(drop=True), meta[m].reset_index(drop=True)
    print(f"[profile] {len(meta)} samples / {meta.project.nunique()} studies "
          f"/ {len(eligible)} body sites")

    # relative abundance, this analysis only
    rel = X.div(X.sum(axis=1), axis=0).fillna(0.0)
    cols = {k: resolve(X.columns, v) for k, v in FOCUS.items()}
    print(f"[profile] focus taxa: {cols}")

    # PRIME metadata for the human-readable study name and the amplification protocol
    cache = Path(config.get("prime", {}).get("cache_dir", "./data/prime"))
    md = pd.read_csv(cache / "sample_metadata.csv", low_memory=False)[
        ["Run", "Project_name", "Variable_Region"]]
    meta = meta.merge(md, left_on="sample_id", right_on="Run", how="left")

    def mode_or_na(s):
        mo = s.dropna().mode()
        return mo.iloc[0] if len(mo) else "Unknown"

    rows = []
    for project, idx in meta.groupby("project").groups.items():
        sub_meta = meta.loc[idx]
        sub_rel = rel.loc[idx]
        sub_cnt = X.loc[idx]
        row = {
            "project": project,
            "project_name": mode_or_na(sub_meta["Project_name"]),
            "n_samples": len(idx),
            "n_body_sites": int(sub_meta.site_std.nunique()),
            "body_sites": "|".join(sorted(sub_meta.site_std.unique())),
            "variable_region": mode_or_na(sub_meta["Variable_Region"]),
        }
        for key, col in cols.items():
            row[f"{key}_mean"] = float(sub_rel[col].mean())
            row[f"{key}_median"] = float(sub_rel[col].median())
            row[f"{key}_prevalence"] = float((sub_cnt[col] > 0).mean())
        rows.append(row)

    df = pd.DataFrame(rows).sort_values("firmicutes_mean", ascending=False)
    # Flag derived from the data, not from her list.
    df["suspect_zero_firmicutes"] = df["firmicutes_mean"] == 0
    df.to_csv(out / "study_taxon_profile.csv", index=False)
    print(f"[save] {out / 'study_taxon_profile.csv'}")

    show = ["project", "project_name", "n_samples", "n_body_sites", "body_sites",
            "firmicutes_mean", "proteobacteria_mean", "patescibacteria_mean",
            "bacteroidota_mean", "variable_region"]
    fmt = lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)  # noqa: E731
    print("\n=== TOP 15 by mean Firmicutes ===")
    print(df.head(15)[show].to_string(index=False, float_format=fmt))
    print("\n=== BOTTOM 15 ===")
    print(df.tail(15)[show].to_string(index=False, float_format=fmt))

    # ---- confound test: does n_body_sites explain the abundance extremes? ----
    stats = {}
    print("\n=== CONFOUND TEST: n_body_sites vs mean abundance ===")
    for key in FOCUS:
        col = f"{key}_mean"
        rho, p = spearmanr(df["n_body_sites"], df[col])
        single = df.loc[df.n_body_sites == 1, col]
        multi = df.loc[df.n_body_sites >= 2, col]
        u, pu = mannwhitneyu(single, multi, alternative="two-sided")
        stats[key] = {
            "spearman_rho": float(rho), "spearman_p": float(p),
            "n_single_site_studies": int(len(single)),
            "n_multi_site_studies": int(len(multi)),
            "mean_single_site": float(single.mean()),
            "mean_multi_site": float(multi.mean()),
            "mannwhitney_u": float(u), "mannwhitney_p": float(pu),
        }
        print(f"  {key:16s} Spearman rho={rho:+.3f} (p={p:.4f}) | "
              f"single-site mean={single.mean():.4f} (n={len(single)}) vs "
              f"multi-site mean={multi.mean():.4f} (n={len(multi)}) "
              f"Mann-Whitney p={pu:.4f}")

    # ---- how common are single-body-site studies? ----
    dist = df.n_body_sites.value_counts().sort_index()
    summary = {
        "n_studies": int(len(df)),
        "n_single_body_site_studies": int((df.n_body_sites == 1).sum()),
        "pct_single_body_site": round(float((df.n_body_sites == 1).mean() * 100), 1),
        "n_body_sites_distribution": {int(k): int(v) for k, v in dist.items()},
        "confound_tests": stats,
    }

    # ---- zero-Firmicutes studies: our flag vs her list ----
    ours = set(df.loc[df.suspect_zero_firmicutes, "project_name"])
    hers = set(HER_ZERO_FIRMICUTES)
    summary["zero_firmicutes"] = {
        "found_by_us": sorted(ours),
        "reported_by_professor": sorted(hers),
        "agreement": sorted(ours & hers),
        "only_ours": sorted(ours - hers),
        "only_hers": sorted(hers - ours),
    }
    print(f"\n=== zero-Firmicutes studies (flag derived from data) ===")
    print(f"  ours   : {sorted(ours)}")
    print(f"  hers   : {sorted(hers)}")
    print(f"  matched: {sorted(ours & hers)} | only ours: {sorted(ours - hers)} "
          f"| only hers: {sorted(hers - ours)}")
    print(f"\n[summary] {summary['n_single_body_site_studies']}/{summary['n_studies']} studies "
          f"({summary['pct_single_body_site']}%) cover a single body site")
    print(f"[summary] n_body_sites distribution: {summary['n_body_sites_distribution']}")

    (out / "study_taxon_profile_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[save] {out / 'study_taxon_profile_summary.json'}")

    # ---- plot: are the extremes single-body-site studies? ----
    top = df.head(25).iloc[::-1]
    palette = plt.get_cmap("viridis")
    vmax = max(df.n_body_sites.max(), 1)
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(range(len(top)), top["firmicutes_mean"],
            color=[palette(n / vmax) for n in top["n_body_sites"]])
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels([f"{pn} ({n} site{'s' if n > 1 else ''})"
                        for pn, n in zip(top["project_name"], top["n_body_sites"])],
                       fontsize=8)
    ax.set_xlabel("mean relative abundance of Firmicutes")
    ax.set_title("Top 25 studies by mean Firmicutes\n(colour = number of body sites in the study)")
    sm = plt.cm.ScalarMappable(cmap=palette, norm=plt.Normalize(1, vmax))
    fig.colorbar(sm, ax=ax, label="n_body_sites")
    fig.tight_layout()
    fig.savefig(out / "firmicutes_by_study.png", dpi=130)
    plt.close(fig)
    print(f"[plot] saved {out / 'firmicutes_by_study.png'}")


if __name__ == "__main__":
    main()
