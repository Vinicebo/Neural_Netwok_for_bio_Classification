"""Which studies have gut samples, and which of them are stool only (round 5, Task 2).

The professor's reading at the 06/10 meeting: "most projects have at least one gut sample,
which explains why Firmicutes is so prevalent". This script lists, per modelled study, its gut
samples broken down by PRIME's raw Body_Site term, classifies the study, and reports how much
Firmicutes the studies WITHOUT gut samples have.

Raw Body_Site terms mapped to Gut by harmonize.py, grouped here into four categories:
    feces              Stool/feces, Stool/feces (meconium)
    stomach            Stomach, Cardia of stomach, gastric adenocarcinoma and adjacent tissue
    intestinal_tissue  Rectum, Colon (and segments), Ileum, Ileal mucosal/mesentery, Cecum,
                       Intestinal tract/Gut (unspecified, 5 samples)
    other_gi           Extrahepatic bile duct tissue swab (harmonize.py maps it to Gut)

Study classes:
    gut_class   no_gut | gut_feces_only (every gut sample is feces) | gut_with_other_tissues
    site_class  no_gut | gut_only (no other body site) | gut_plus_other_sites

Eligible samples only (6 body sites), with the pipeline default (no unassigned filter, 96
studies). The columns removed_filter70_no_domain / removed_filter70_no_phylum mark the
studies the round 5 sensitivity filter would drop (outputs/read_assignment_by_study.csv), so
the counts without them can be read from the same file.

Firmicutes: per-sample relative abundance averaged within the study (as in the workbook), the
share of samples with any Firmicutes read, and the pooled share of the study's reads.

Writes outputs/gut_studies.csv and outputs/gut_studies_summary.json.

Run from bodysite_xproject/:
    python experiments/gut_studies.py --config config.yaml
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import load_dataset  # noqa: E402
from validate import audit_design  # noqa: E402

F = "d__Bacteria;p__Firmicutes"
CUTOFF = 0.70
SITE_ORDER = ["Gut", "Oral", "Skin", "Urogenital", "Nasal", "LowerAirway"]


def gut_category(term):
    t = str(term).lower()
    if t.startswith("stool/feces"):
        return "feces"
    if "stomach" in t or "gastric" in t:
        return "stomach"
    if "bile duct" in t:
        return "other_gi"
    return "intestinal_tissue"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    config = yaml.safe_load(open(args.config))
    if config.get("max_unassigned_fraction") is not None:
        raise SystemExit("run with the pipeline default (max_unassigned_fraction: null); the "
                         "filter is reported through the removed_filter70_* columns")
    out = Path(config["out_dir"])

    X, meta = load_dataset(config)
    _, eligible = audit_design(meta, config["min_projects_per_site"])
    m = meta.site_std.isin(eligible).values
    X, meta = X[m].reset_index(drop=True), meta[m].reset_index(drop=True)

    md = pd.read_csv(Path(config["prime"]["cache_dir"]) / "sample_metadata.csv",
                     low_memory=False)[["Run", "Body_Site", "Project_name"]]
    meta = meta.merge(md, left_on="sample_id", right_on="Run", how="left")
    assert len(meta) == len(X) and meta.Body_Site.notna().all()
    meta["firm_rel"] = (X[F] / X.sum(axis=1)).values
    meta["firm_reads"] = X[F].values
    meta["depth"] = X.sum(axis=1).values
    gut = meta[meta.site_std == "Gut"].copy()
    gut["category"] = gut.Body_Site.map(gut_category)

    rows = []
    for p, d in meta.groupby("project"):
        g = gut[gut.project == p]
        cats = g.category.value_counts()
        sites = d.site_std.value_counts()
        n_gut = len(g)
        if n_gut == 0:
            gut_class = site_class = "no_gut"
        else:
            gut_class = "gut_feces_only" if cats.get("feces", 0) == n_gut \
                else "gut_with_other_tissues"
            site_class = "gut_only" if len(sites) == 1 else "gut_plus_other_sites"
        rows.append({
            "project": p, "name": d.Project_name.mode().iloc[0], "n_samples": len(d),
            "body_sites": "|".join(f"{s}:{sites[s]}" for s in SITE_ORDER if s in sites),
            "n_gut": n_gut,
            **{f"n_gut_{c}": int(cats.get(c, 0))
               for c in ["feces", "stomach", "intestinal_tissue", "other_gi"]},
            "gut_raw_terms": "|".join(f"{t}:{n}" for t, n in g.Body_Site.value_counts().items()),
            "gut_class": gut_class, "site_class": site_class,
            "firmicutes_mean_rel": round(float(d.firm_rel.mean()), 5),
            "firmicutes_prevalence": round(float((d.firm_reads > 0).mean()), 4),
            "firmicutes_pooled_share": round(float(d.firm_reads.sum() / d.depth.sum()), 5),
            "has_firmicutes": bool(d.firm_reads.sum() > 0),
            "firmicutes_mean_rel_non_gut_samples": (round(float(d[d.site_std != "Gut"]
                                                                .firm_rel.mean()), 5)
                                                    if (d.site_std != "Gut").any() else None),
        })
    tab = pd.DataFrame(rows).set_index("project")

    ra = pd.read_csv(out / "read_assignment_by_study.csv", index_col="project")
    tab["removed_filter70_no_domain"] = tab.index.map(ra.pct_unassigned_no_domain > CUTOFF)
    tab["removed_filter70_no_phylum"] = tab.index.map(ra.pct_not_assigned_to_phylum > CUTOFF)
    lowq = set(pd.read_csv(out / "low_quality_studies.csv")["project"])
    tab["low_quality"] = tab.index.isin(lowq)
    tab = tab.sort_values(["n_gut", "n_samples"], ascending=False)
    tab.to_csv(out / "gut_studies.csv")

    def counts(t):
        withf = t[t.has_firmicutes]
        nogut = withf[withf.gut_class == "no_gut"]
        return {
            "n_studies": len(t), "n_with_firmicutes": len(withf),
            "with_firmicutes": {
                "with_gut": int((withf.n_gut > 0).sum()),
                "with_feces": int((withf.n_gut_feces > 0).sum()),
                "with_stomach": int((withf.n_gut_stomach > 0).sum()),
                "stomach_samples": int(withf.n_gut_stomach.sum()),
                "stomach_studies": withf.index[withf.n_gut_stomach > 0].map(
                    lambda p: t.loc[p, "name"]).tolist(),
                "without_gut": len(nogut)},
            "gut_class": t.gut_class.value_counts().to_dict(),
            "site_class": t.site_class.value_counts().to_dict(),
            "gut_samples": int(t.n_gut.sum()),
            "feces_share_of_gut_samples": round(float(t.n_gut_feces.sum() / t.n_gut.sum()), 4),
            "gut_samples_by_category": {c: int(t[f"n_gut_{c}"].sum()) for c in
                                        ["feces", "stomach", "intestinal_tissue", "other_gi"]},
            "no_gut_studies_firmicutes_mean_rel": {
                "median": round(float(nogut.firmicutes_mean_rel.median()), 4),
                "min": round(float(nogut.firmicutes_mean_rel.min()), 4),
                "max": round(float(nogut.firmicutes_mean_rel.max()), 4),
                "n_above_10pct": int((nogut.firmicutes_mean_rel > 0.10).sum())},
            "studies_without_firmicutes": t.index[~t.has_firmicutes].map(
                lambda p: t.loc[p, "name"]).tolist(),
        }

    # Firmicutes by body site in the studies with no gut samples: one value per
    # (study, body site) pair with >= 5 samples, as in abundance_by_body_site.py
    nogut_ids = tab.index[(tab.gut_class == "no_gut") & tab.has_firmicutes]
    pairs = (meta[meta.project.isin(nogut_ids)].groupby(["site_std", "project"])
             .agg(n=("firm_rel", "size"), firm=("firm_rel", "mean")).reset_index())
    pairs = pairs[pairs.n >= 5]
    by_site = {s: {"n_pairs": int(len(d)), "median": round(float(d.firm.median()), 4),
                   "min": round(float(d.firm.min()), 4), "max": round(float(d.firm.max()), 4)}
               for s, d in pairs.groupby("site_std")}

    keep70 = tab[~tab.removed_filter70_no_phylum]
    summary = {"all_96": counts(tab),
               "without_filter70_no_phylum": counts(keep70),
               "without_filter70_no_domain": counts(tab[~tab.removed_filter70_no_domain]),
               "no_gut_studies_firmicutes_by_site": by_site,
               "definition": "firmicutes_mean_rel = per-sample relative abundance averaged "
                             "within the study; has_firmicutes = any Firmicutes read"}
    (out / "gut_studies_summary.json").write_text(json.dumps(summary, indent=2,
                                                              ensure_ascii=False))
    pd.set_option("display.width", 250)
    print(tab.drop(columns=["gut_raw_terms", "body_sites"]).head(20).to_string())
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[save] {out / 'gut_studies.csv'}")


if __name__ == "__main__":
    main()
