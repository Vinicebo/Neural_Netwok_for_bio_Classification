"""Load the Human Microbiome Compendium for the round 6 model test.

Abdill et al., Cell 2025 (doi:10.1016/j.cell.2024.12.017); Zenodo 10.5281/zenodo.8186993,
record 22035984 (v1.1.2), CC BY 4.0. Human gut 16S, DADA2, SILVA 138.2, read counts at genus.
Separate preprocessing from PRIME: the two are never merged.

Filters, in order. The first three are the ones the paper states (preprint Methods), so the
counts can be compared with its 150,721 samples and 1,422 taxa:
    1. >= 10,000 reads per sample
    2. <= 10% of the sample's reads without a phylum assignment
    3. taxa with >= 1,000 total reads and in >= 100 samples
    4. ours: projects whose sample_type in projects.csv is exactly "stool". The table holds
       other material (mice, blood, saliva, biopsies) and 65 projects with no sample_type.

Writes (outputs/round6/compendium/):
    counts.npz            samples x taxa, scipy CSR, int32 read counts
    taxa.txt              one column name per line
    meta.csv              sample, project, srr, iso, region, instrument, amplicon, depth
    filter_steps.csv      samples, projects and taxa left after each filter
    data_inventory.csv    samples, projects, depth, sparsity, regions, countries

Run from bodysite_xproject/:
    python experiments/compendium_load.py
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

MIN_READS, MAX_NO_PHYLUM = 10_000, 0.10
MIN_TAXON_READS, MIN_TAXON_SAMPLES = 1_000, 100


def read_table(path, chunksize=10_000):
    """The table is about 168k x 4.7k and mostly zeros: read in chunks into a sparse matrix."""
    taxa = pd.read_csv(path, nrows=0).columns[2:].tolist()    # some names hold quotes or commas
    blocks, samples = [], []
    t0 = time.time()
    dtype = {c: np.int32 for c in taxa}
    for chunk in pd.read_csv(path, usecols=["sample"] + taxa, dtype=dtype, chunksize=chunksize):
        samples += chunk["sample"].tolist()
        blocks.append(sp.csr_matrix(chunk[taxa].to_numpy()))
        print(f"[load] {len(samples)} samples ({time.time() - t0:.0f}s)", flush=True)
    return sp.vstack(blocks, format="csr"), samples, taxa


def no_phylum_mask(taxa):
    """'Kingdom.Phylum....' with the phylum missing ('NA'), or no kingdom at all."""
    parts = [t.split(".") for t in taxa]
    return np.array([len(p) < 2 or p[0] == "NA" or p[1] == "NA" for p in parts])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/compendium")
    ap.add_argument("--out-dir", default="outputs/round6/compendium")
    args = ap.parse_args()
    data, out = Path(args.data_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    X, samples, taxa = read_table(data / "taxonomic_table.csv.gz")
    taxa = np.array(taxa)
    md = pd.read_csv(data / "sample_metadata.tsv", sep="\t", low_memory=False)
    proj = pd.read_csv(data / "projects.csv")
    meta = pd.DataFrame({"sample": samples})
    meta[["project", "srr"]] = meta["sample"].str.split("_", n=1, expand=True)
    n0 = len(meta)
    meta = meta.merge(md[["project", "srr", "iso", "region", "instrument"]],
                      on=["project", "srr"], how="left")
    meta = meta.merge(proj[["project", "amplicon", "sample_type"]], on="project", how="left")
    assert len(meta) == n0 and meta.region.notna().all(), "metadata did not join one to one"

    steps = []

    def step(name, keep_samples=None, keep_taxa=None):
        nonlocal X, meta, taxa
        if keep_samples is not None:
            X, meta = X[keep_samples], meta[keep_samples].reset_index(drop=True)
        if keep_taxa is not None:
            X, taxa = X[:, keep_taxa], taxa[keep_taxa]
        steps.append({"step": name, "n_samples": X.shape[0], "n_projects": meta.project.nunique(),
                      "n_taxa": X.shape[1]})
        print(f"[filter] {steps[-1]}", flush=True)

    step("as downloaded")
    depth = np.asarray(X.sum(axis=1)).ravel()
    step(f"depth >= {MIN_READS}", keep_samples=depth >= MIN_READS)
    depth = np.asarray(X.sum(axis=1)).ravel()
    no_phy = np.asarray(X[:, no_phylum_mask(taxa)].sum(axis=1)).ravel() / depth
    step(f"no-phylum share <= {MAX_NO_PHYLUM}", keep_samples=no_phy <= MAX_NO_PHYLUM)
    reads = np.asarray(X.sum(axis=0)).ravel()
    prevalence = np.asarray((X > 0).sum(axis=0)).ravel()
    step(f"taxa >= {MIN_TAXON_READS} reads and >= {MIN_TAXON_SAMPLES} samples (paper filters end)",
         keep_taxa=(reads >= MIN_TAXON_READS) & (prevalence >= MIN_TAXON_SAMPLES))
    step("project sample_type == stool", keep_samples=(meta.sample_type == "stool").values)

    # a sample can lose all of its reads only if every taxon it had was filtered out
    depth = np.asarray(X.sum(axis=1)).ravel()
    step("no empty samples", keep_samples=depth > 0)
    meta["depth"] = np.asarray(X.sum(axis=1)).ravel()

    sp.save_npz(out / "counts.npz", X.tocsr())
    (out / "taxa.txt").write_text("\n".join(taxa) + "\n", encoding="utf-8")
    meta.drop(columns="sample_type").to_csv(out / "meta.csv", index=False)
    pd.DataFrame(steps).to_csv(out / "filter_steps.csv", index=False)

    per_project = meta.groupby("project").region.nunique()
    inv = {"n_samples": X.shape[0], "n_projects": meta.project.nunique(), "n_taxa": X.shape[1],
           "n_countries": meta.loc[meta.iso != "unknown", "iso"].nunique(),
           "n_samples_region_unknown": int((meta.region == "unknown").sum()),
           "n_projects_one_region": int((per_project == 1).sum()),
           "depth_median": float(meta.depth.median()),
           "depth_q25": float(meta.depth.quantile(.25)),
           "depth_q75": float(meta.depth.quantile(.75)),
           "sparsity_pct_zeros": round(100 * (1 - X.nnz / (X.shape[0] * X.shape[1])), 2),
           "dense_float32_gb": round(X.shape[0] * X.shape[1] * 4 / 1e9, 2)}
    pd.DataFrame([inv]).to_csv(out / "data_inventory.csv", index=False)
    print(pd.DataFrame(steps).to_string(index=False))
    print(inv)
    print(meta.groupby("region").agg(samples=("srr", "count"),
                                     projects=("project", "nunique")).to_string())
    print(meta.amplicon.value_counts(dropna=False).head(8).to_string())


if __name__ == "__main__":
    main()
