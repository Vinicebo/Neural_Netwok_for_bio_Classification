"""Where do the Eukaryota and fungal reads come from? (round 5, Task 8)

At the 06/10 meeting the hypothesis was that the Eukaryota reads are mitochondrial 16S. In
SILVA 138 mitochondria are classified INSIDE Bacteria (Proteobacteria > Alphaproteobacteria >
Rickettsiales > Mitochondria) and chloroplasts inside Cyanobacteria, so mitochondrial reads
would not be labelled Eukaryota. Round 2 found 'd__Eukaryota;__' ~0 in V1-V2 and ~0.9% in V4,
which fits 18S rRNA amplified by the V4 primers better. This tabulates:

  * mitochondria and chloroplast (genus table: the g__Mitochondria / g__Chloroplast columns)
  * every 'd__Eukaryota' column of the phylum table: all eukaryotic reads, the ones with no
    phylum ('d__Eukaryota;__'), the fungal phyla, and each eukaryotic phylum with >= 0.01% of
    all reads
  * by variable region and by body site: samples, studies, prevalence (share of samples with
    any read), mean per-sample relative abundance, and pooled share of all reads
  * the fungi per study

Caveat: region and laboratory go together (each study uses one protocol), so a region effect
cannot be separated from a study effect; n_studies says how many studies are behind each row.

Eligible samples only (6 body sites), pipeline default (no unassigned filter, 96 studies).

Writes:
    outputs/eukaryota_origin.csv          long table: taxon group x (all | region | body site)
    outputs/fungi_by_study.csv            every study with fungal reads
    outputs/eukaryota_origin_summary.json

Run from bodysite_xproject/:
    python experiments/eukaryota_origin.py --config config.yaml
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from data import load_dataset  # noqa: E402
from validate import audit_design  # noqa: E402
from exclude_low_quality import rank_config  # noqa: E402

FUNGI = ["Ascomycota", "Basidiomycota", "Mucoromycota", "Chytridiomycota", "Cryptomycota",
         "Zoopagomycota"]
MIN_POOLED = 1e-4        # eukaryotic phyla listed on their own above this share of all reads
SITE_ORDER = ["Gut", "Oral", "Skin", "Urogenital", "Nasal", "LowerAirway"]


def load(config):
    X, meta = load_dataset(config)
    _, eligible = audit_design(meta, config["min_projects_per_site"])
    m = meta.site_std.isin(eligible).values
    return X[m].reset_index(drop=True), meta[m].reset_index(drop=True)


def mode(s):
    mo = s.dropna().mode()
    return mo.iloc[0] if len(mo) else "Unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    base = yaml.safe_load(open(args.config))
    if base.get("max_unassigned_fraction") is not None:
        raise SystemExit("run with the pipeline default (max_unassigned_fraction: null)")
    out = Path(base["out_dir"])

    # ---- phylum table: eukaryotic columns ----
    X, meta = load(rank_config(base, "phylum"))
    euk = [c for c in X.columns if c.startswith("d__Eukaryota")]
    fungi = [f"d__Eukaryota;p__{f}" for f in FUNGI if f"d__Eukaryota;p__{f}" in X.columns]
    assert len(fungi) == len(FUNGI), set(FUNGI) - {f.split("p__")[1] for f in fungi}
    depth = X.sum(axis=1)
    reads = pd.DataFrame({"eukaryota_all": X[euk].sum(axis=1),
                          "eukaryota_no_phylum": X["d__Eukaryota;__"],
                          "eukaryota_with_phylum": X[[c for c in euk if c != "d__Eukaryota;__"]]
                          .sum(axis=1),
                          "fungi": X[fungi].sum(axis=1)})
    pooled = X[euk].sum() / depth.sum()
    own = [c for c in euk if c != "d__Eukaryota;__" and pooled[c] >= MIN_POOLED]
    for c in own:
        reads[c.split("p__")[1]] = X[c]
    fungi_reads = X[fungi].copy()
    fungi_reads.columns = [c.split("p__")[1] for c in fungi]
    euk_phylum_pooled = (pooled.sort_values(ascending=False)
                         .rename(lambda c: c.replace("d__Eukaryota;", "")).round(6))
    del X

    # ---- genus table: mitochondria and chloroplast ----
    Xg, meta_g = load(rank_config(base, "genus"))
    mito = [c for c in Xg.columns if c.endswith("g__Mitochondria")]
    chloro = [c for c in Xg.columns if c.endswith("g__Chloroplast")]
    assert len(mito) == 1 and len(chloro) == 1, (mito, chloro)
    g = pd.DataFrame({"sample_id": meta_g.sample_id, "mitochondria": Xg[mito[0]].values,
                      "chloroplast": Xg[chloro[0]].values, "depth_genus": Xg.sum(axis=1).values})
    del Xg
    reads.insert(0, "sample_id", meta.sample_id.values)
    reads = reads.merge(g, on="sample_id", how="left")
    assert reads.mitochondria.notna().all(), "genus and phylum tables hold different samples"
    # same samples, same total reads at both ranks
    assert (abs(reads.depth_genus - depth.values) <= 1e-6 * depth.values).all()
    reads = reads.drop(columns=["sample_id", "depth_genus"])

    md = pd.read_csv(Path(base["prime"]["cache_dir"]) / "sample_metadata.csv",
                     low_memory=False)[["Run", "Project_name", "Variable_Region", "Instrument"]]
    meta = meta.merge(md, left_on="sample_id", right_on="Run", how="left")
    meta["region"] = meta.Variable_Region.fillna("Unknown")
    meta["depth"] = depth.values

    groups = list(reads.columns)

    def describe(mask, kind, name):
        d, r = meta[mask], reads[mask.values]
        rows = []
        for t in groups:
            rows.append({"grouping": kind, "group": name, "taxon_group": t,
                         "n_samples": int(mask.sum()), "n_studies": int(d.project.nunique()),
                         "prevalence": round(float((r[t] > 0).mean()), 4),
                         "mean_rel": round(float((r[t] / d.depth.values).mean()), 6),
                         "pooled_share": round(float(r[t].sum() / d.depth.sum()), 6)})
        return rows

    rows = describe(pd.Series(True, index=meta.index), "all", "all")
    for reg in meta.region.value_counts().index:
        rows += describe(meta.region == reg, "variable_region", reg)
    for s in SITE_ORDER:
        rows += describe(meta.site_std == s, "body_site", s)
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "eukaryota_origin.csv", index=False)

    # ---- per study: Eukaryota vs mitochondria; fungi ----
    per = pd.concat([meta[["project", "depth"]], reads], axis=1).groupby("project").sum()
    share = per[groups].div(per.depth, axis=0)
    rho, p = spearmanr(share.eukaryota_all, share.mitochondria)
    info = meta.groupby("project").agg(
        name=("Project_name", mode), region=("region", mode), instrument=("Instrument", mode),
        body_sites=("site_std", lambda s: "|".join(f"{k}:{v}" for k, v in
                                                    s.value_counts().items())),
        n_samples=("Run", "count"))
    fr = pd.concat([meta[["project"]], fungi_reads, reads[["fungi"]],
                    meta[["depth"]]], axis=1)
    fr["fungi_rel"] = fr.fungi / fr.depth
    fr["has_fungi"] = fr.fungi > 0
    fs = fr.groupby("project").agg(fungal_reads=("fungi", "sum"), depth=("depth", "sum"),
                                   fungi_prevalence=("has_fungi", "mean"),
                                   fungi_mean_rel=("fungi_rel", "mean"),
                                   **{f"reads_{f}": (f, "sum") for f in FUNGI})
    fs = info.join(fs)
    fs["fungi_pooled_share"] = fs.fungal_reads / fs.depth
    fs["top_fungal_phylum"] = fs[[f"reads_{f}" for f in FUNGI]].idxmax(axis=1).str.replace(
        "reads_", "")
    fs = fs[fs.fungal_reads > 0].drop(columns="depth").sort_values("fungi_pooled_share",
                                                                    ascending=False)
    fs.round(6).to_csv(out / "fungi_by_study.csv")

    def pick(kind, t):
        d = tab[(tab.grouping == kind) & (tab.taxon_group == t)]
        return d.set_index("group")[["n_samples", "n_studies", "prevalence", "mean_rel",
                                     "pooled_share"]].to_dict("index")

    summary = {
        "mitochondria_column": mito[0], "chloroplast_column": chloro[0],
        "n_eukaryotic_columns": len(euk), "fungal_phyla": FUNGI,
        "all": pick("all", "eukaryota_all") | {"_": None},
        "eukaryota_all_by_region": pick("variable_region", "eukaryota_all"),
        "eukaryota_no_phylum_by_region": pick("variable_region", "eukaryota_no_phylum"),
        "mitochondria_by_region": pick("variable_region", "mitochondria"),
        "chloroplast_by_region": pick("variable_region", "chloroplast"),
        "fungi_by_region": pick("variable_region", "fungi"),
        "eukaryota_all_by_site": pick("body_site", "eukaryota_all"),
        "mitochondria_by_site": pick("body_site", "mitochondria"),
        "fungi_by_site": pick("body_site", "fungi"),
        "overall": {t: tab[(tab.grouping == "all") & (tab.taxon_group == t)]
                    .iloc[0][["prevalence", "mean_rel", "pooled_share"]].to_dict()
                    for t in groups},
        "eukaryotic_phyla_pooled_share_top15": euk_phylum_pooled.head(15).to_dict(),
        "spearman_studies_eukaryota_vs_mitochondria": {"rho": round(float(rho), 3),
                                                       "p": float(p), "n_studies": len(share)},
        "n_studies_with_fungi": int(len(fs)),
        "fungi_top10_studies": fs.head(10)[["name", "body_sites", "region", "n_samples",
                                            "fungi_prevalence", "fungi_pooled_share",
                                            "top_fungal_phylum"]].round(5)
        .reset_index().to_dict("records"),
    }
    summary["all"].pop("_")
    (out / "eukaryota_origin_summary.json").write_text(json.dumps(summary, indent=2,
                                                                  ensure_ascii=False))
    pd.set_option("display.width", 250)
    for t in ["eukaryota_all", "eukaryota_no_phylum", "fungi", "mitochondria", "chloroplast"]:
        d = tab[(tab.taxon_group == t) & (tab.grouping != "all")]
        print(f"\n== {t} ==")
        print(d.drop(columns=["taxon_group"]).to_string(index=False))
    print(json.dumps({k: summary[k] for k in ["eukaryotic_phyla_pooled_share_top15",
                                              "spearman_studies_eukaryota_vs_mitochondria",
                                              "n_studies_with_fungi"]}, indent=2))
    print(fs.head(12).drop(columns=[f"reads_{f}" for f in FUNGI]).round(5).to_string())


if __name__ == "__main__":
    main()
