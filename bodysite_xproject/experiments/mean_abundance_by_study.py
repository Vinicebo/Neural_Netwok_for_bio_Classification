"""Mean relative abundance of every phylum in every study (06/10 meeting).

The professor asked for the variance, across projects, of the mean relative abundance of
each taxon. This script writes the underlying matrix; the variance itself is computed by
live formulas in the workbook (export_round3_workbook.py, tab "Variance by project").

Eligible samples only (6 body sites, 96 studies), relative abundance computed per sample and
then averaged within each study.

Writes:
    outputs/mean_abundance_by_study.csv   rows = taxa, columns = studies (BioProject)
    outputs/study_names.csv               BioProject -> PRIME Project_name, n samples

Run from bodysite_xproject/:
    python experiments/mean_abundance_by_study.py --config config.yaml
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import load_dataset  # noqa: E402
from validate import audit_design  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    config = yaml.safe_load(open(args.config))
    out = Path(config["out_dir"])

    X, meta = load_dataset(config)
    _, eligible = audit_design(meta, config["min_projects_per_site"])
    m = meta.site_std.isin(eligible).values
    X, meta = X[m].reset_index(drop=True), meta[m].reset_index(drop=True)
    rel = X.div(X.sum(axis=1), axis=0).fillna(0.0)

    means = rel.groupby(meta.project.values).mean().T          # taxa x studies
    means.index.name = "taxon"
    means.to_csv(out / "mean_abundance_by_study.csv")

    md = pd.read_csv(Path(config["prime"]["cache_dir"]) / "sample_metadata.csv",
                     low_memory=False)[["Run", "Project_name"]]
    names = (meta.merge(md, left_on="sample_id", right_on="Run", how="left")
             .groupby("project").agg(project_name=("Project_name", lambda s: s.mode().iloc[0]),
                                     n_samples=("Run", "count")))
    names.to_csv(out / "study_names.csv")
    print(f"[save] {means.shape[0]} taxa x {means.shape[1]} studies -> "
          f"{out / 'mean_abundance_by_study.csv'}")
    v = means.var(axis=1).sort_values(ascending=False)
    print("top 10 by variance of the per-study mean:")
    print(v.head(10).to_string())


if __name__ == "__main__":
    main()
