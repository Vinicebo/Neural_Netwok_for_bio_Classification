"""Read assignment per study, and the low-quality studies (22/09 and 06/10 meetings).

Every percentage here is a share of ALL reads in the study (reads summed over the study's
modelled samples, then divided by the study's total). This is the professor's definition: for
PRJNA1078153 it gives 729,981 completely unassigned reads out of 1,067,328 = 68.4%.

(Corrected on 07/10. The first version reported, under the label "unassigned", the four
not-assigned-to-a-phylum bins added together and averaged per sample, which gave 96.3% for the
same study: 68.4% completely unassigned + 19.6% Eukaryota with no phylum + 1.2% Bacteria with no
phylum, with per-sample averaging on top.)

Read groups (they add up to the total):
    completely unassigned   'Unassigned;__'   (no domain)
    Bacteria, no phylum     'd__Bacteria;__'
    Eukaryota, no phylum    'd__Eukaryota;__'
    Archaea, no phylum      'd__Archaea;__'
    assigned to a phylum    every 'd__<domain>;p__<phylum>' column, split by domain

A study is listed as low quality when more than 40% of its reads are not assigned to a phylum,
or it has no Firmicutes reads at all. No exclusion filter has been decided; the workbook flags
the studies above an example 70% cutoff for a possible test, and the cutoff can be edited there.

Writes:
    outputs/read_assignment_by_study.csv   every study: read counts per group + metadata
    outputs/low_quality_studies.csv        the flagged studies (read by export_round3_workbook.py)
    outputs/low_quality_reference.json     reference: gut samples in all other studies
    outputs/unassigned_by_study.csv        kept for older scripts (n, % unassigned, depth)

Run from bodysite_xproject/:
    python experiments/low_quality_studies.py --config config.yaml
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

LIST_CUTOFF = 0.40          # share of reads not assigned to a phylum, to be listed
F, B, P = ("d__Bacteria;p__Firmicutes", "d__Bacteria;p__Bacteroidota",
           "d__Bacteria;p__Proteobacteria")


def read_groups(columns):
    groups = {
        "reads_unassigned_no_domain": [c for c in columns if c.startswith("Unassigned")],
        "reads_bacteria_no_phylum": ["d__Bacteria;__"],
        "reads_eukaryota_no_phylum": ["d__Eukaryota;__"],
        "reads_archaea_no_phylum": ["d__Archaea;__"],
        "reads_assigned_bacteria": [c for c in columns if c.startswith("d__Bacteria;p__")],
        "reads_assigned_archaea": [c for c in columns if c.startswith("d__Archaea;p__")],
        "reads_assigned_eukaryota": [c for c in columns if c.startswith("d__Eukaryota;p__")],
    }
    covered = sum(groups.values(), [])
    missing = set(columns) - set(covered)
    assert not missing and len(covered) == len(set(covered)), f"unmapped columns: {missing}"
    return groups


def pretty(taxon):
    if taxon == "Unassigned;__":
        return "Unassigned (no domain)"
    if taxon.endswith(";__"):
        return taxon.split(";")[0].replace("d__", "") + ", no phylum"
    return taxon.split("p__")[-1] + (" (eukaryote)" if taxon.startswith("d__Eukaryota") else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    config = yaml.safe_load(open(args.config))
    config["max_unassigned_fraction"] = None  # the audit must see every study
    out = Path(config["out_dir"])

    X, meta = load_dataset(config)
    _, eligible = audit_design(meta, config["min_projects_per_site"])
    m = meta.site_std.isin(eligible).values
    X, meta = X[m].reset_index(drop=True), meta[m].reset_index(drop=True)

    md = pd.read_csv(Path(config["prime"]["cache_dir"]) / "sample_metadata.csv",
                     low_memory=False)[["Run", "Project_name", "Variable_Region",
                                        "Instrument", "Country"]]
    meta = meta.merge(md, left_on="sample_id", right_on="Run", how="left")
    meta["depth"] = X.sum(axis=1).values

    def mode(s):
        mo = s.dropna().mode()
        return mo.iloc[0] if len(mo) else "Unknown"

    # ---- read counts summed per study ----
    groups = read_groups(X.columns)
    S = X.groupby(meta.project.values).sum()                  # studies x taxa, read counts
    counts = pd.DataFrame({k: S[v].sum(axis=1) for k, v in groups.items()})
    counts["total_reads"] = S.sum(axis=1)
    counts["reads_firmicutes"] = S[F]
    counts["reads_bacteroidota"] = S[B]
    counts["reads_proteobacteria"] = S[P]
    counts = counts.astype("int64")
    assert (counts[list(groups)].sum(axis=1) == counts.total_reads).all()

    info = meta.groupby("project").agg(
        name=("Project_name", mode), n=("Run", "count"),
        body_sites=("site_std", lambda s: "|".join(f"{k}:{v}" for k, v in
                                                    s.value_counts().items())),
        region=("Variable_Region", mode), instrument=("Instrument", mode),
        country=("Country", mode), median_depth=("depth", "median"))
    tab = info.join(counts)
    tab["median_depth"] = tab["median_depth"].astype(int)
    tab["pct_unassigned_no_domain"] = tab.reads_unassigned_no_domain / tab.total_reads
    not_phylum = ["reads_unassigned_no_domain", "reads_bacteria_no_phylum",
                  "reads_eukaryota_no_phylum", "reads_archaea_no_phylum"]
    tab["pct_not_assigned_to_phylum"] = tab[not_phylum].sum(axis=1) / tab.total_reads
    tab["top4"] = [
        "; ".join(f"{pretty(t)} {v / S.loc[p].sum():.1%}"
                  for t, v in S.loc[p].sort_values(ascending=False).head(4).items())
        for p in tab.index]
    tab = tab.sort_values("pct_unassigned_no_domain", ascending=False)
    tab.index.name = "project"
    tab.to_csv(out / "read_assignment_by_study.csv")

    flagged = tab.index[(tab.pct_not_assigned_to_phylum > LIST_CUTOFF)
                        | (tab.reads_firmicutes == 0)]
    tab.loc[flagged].reset_index().to_csv(out / "low_quality_studies.csv", index=False)

    # kept for older scripts that read it
    tab[["n", "pct_unassigned_no_domain", "median_depth"]].rename(
        columns={"pct_unassigned_no_domain": "unassigned_pct_of_reads"}).to_csv(
        out / "unassigned_by_study.csv")

    gut = (meta.site_std == "Gut") & ~meta.project.isin(flagged)
    g = X[gut.values].sum()
    gtot = g.sum()
    ref = {"gut_other_studies": {
        "unassigned_no_domain": round(float(g[groups["reads_unassigned_no_domain"]].sum() / gtot), 4),
        "not_assigned_to_phylum": round(float(g[sum((groups[k] for k in not_phylum), [])].sum()
                                              / gtot), 4),
        "firmicutes": round(float(g[F] / gtot), 3),
        "bacteroidota": round(float(g[B] / gtot), 3),
        "proteobacteria": round(float(g[P] / gtot), 3)},
        "definition": "share of all reads, summed over samples (pooled)",
        "median_study_unassigned_no_domain": round(float(tab.pct_unassigned_no_domain.median()), 5),
        "median_study_not_assigned_to_phylum": round(float(tab.pct_not_assigned_to_phylum.median()),
                                                     5),
        "n_studies_with_unassigned_reads": int((tab.reads_unassigned_no_domain > 0).sum()),
        "n_flagged_samples": int(meta.project.isin(flagged).sum()),
        "n_eligible_samples": int(len(meta))}
    (out / "low_quality_reference.json").write_text(json.dumps(ref, indent=2))

    pd.set_option("display.width", 250)
    show = ["name", "n", "total_reads", "pct_unassigned_no_domain", "pct_not_assigned_to_phylum",
            "reads_firmicutes"]
    print(tab.loc[flagged, show].to_string())
    print(json.dumps(ref, indent=2))


if __name__ == "__main__":
    main()
