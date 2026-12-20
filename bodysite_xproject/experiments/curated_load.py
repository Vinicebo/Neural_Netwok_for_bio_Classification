"""Load curatedMetagenomicData for the round 7 model test, without R.

Waldron lab; shotgun, MetaPhlAn3, reprocessed uniformly. Separate preprocessing from PRIME and the
Compendium: never merged with them, never compared taxon by taxon. Values are relative abundance
in percent, not counts.

Sources, in data/curated/ (gitignored; read with the rdata package):
    sampleMetadata.rda    github.com/waldronlab/curatedMetagenomicData, devel, data/
    files.csv             newest relative_abundance file of each study, from the ExperimentHub
                          index; the files are .rda matrices, taxa x samples
The body sites with >= 5 studies are decided later, by validate.audit_design.

Writes (outputs/round7/curated/):
    profiles.npz          samples x genera, scipy CSR, percent
    taxa.txt              one genus clade per line
    meta.csv              sample, project, site_std, depth (number_reads), country, release
    filter_steps.csv      samples, projects and taxa after each step

Run from bodysite_xproject/:
    python experiments/curated_load.py
"""
import argparse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import rdata
import scipy.sparse as sp


def genus_rows(clades):
    """MetaPhlAn clades that stop at genus: ...|g__X with no species below."""
    return [c for c in clades if "|g__" in c and "|s__" not in c]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/curated")
    ap.add_argument("--out-dir", default="outputs/round7/curated")
    args = ap.parse_args()
    data, out = Path(args.data_dir), Path(args.out_dir)
    (data / "rda").mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    md = rdata.read_rda(data / "sampleMetadata.rda")["sampleMetadata"]
    md = pd.DataFrame({c: md[c].astype(object) for c in ["study_name", "sample_id", "body_site",
                                                         "number_reads", "country"]})
    files = pd.read_csv(data / "files.csv")
    frames, missing = [], []
    for f in files.itertuples():
        path = data / "rda" / f"{f.study}.rda"
        if not path.exists():
            urllib.request.urlretrieve(f.url, path)
        arr = next(iter(rdata.read_rda(path).values()))
        clades = [str(c) for c in arr.coords[arr.dims[0]].values]
        samples = [str(s) for s in arr.coords[arr.dims[1]].values]
        keep = genus_rows(clades)
        if not keep:
            missing.append(f.study)
            continue
        idx = [clades.index(c) for c in keep]
        d = pd.DataFrame(np.asarray(arr.values, dtype=float)[idx].T, index=samples, columns=keep)
        d.index.name = "sample"
        frames.append((f.study, f.release, d))
        print(f"[curated] {f.study}: {d.shape[0]} samples, {d.shape[1]} genera", flush=True)
    if missing:
        raise SystemExit(f"no genus rows in {missing}")

    taxa = sorted({c for _, _, d in frames for c in d.columns})
    pos = {t: j for j, t in enumerate(taxa)}
    blocks, rows = [], []
    for study, release, d in frames:
        m = sp.coo_matrix(d.values)
        blocks.append(sp.csr_matrix((m.data, (m.row, [pos[d.columns[j]] for j in m.col])),
                                    shape=(d.shape[0], len(taxa))))
        rows.append(pd.DataFrame({"sample": d.index, "project": study, "release": release}))
    X = sp.vstack(blocks, format="csr")
    meta = pd.concat(rows, ignore_index=True)

    steps = [{"step": "files as downloaded", "n_samples": len(meta),
              "n_projects": meta.project.nunique(), "n_taxa": len(taxa)}]
    n0 = len(meta)
    meta = meta.merge(md.rename(columns={"study_name": "project", "sample_id": "sample",
                                         "body_site": "site_std", "number_reads": "depth"}),
                      on=["project", "sample"], how="left")
    assert len(meta) == n0, "metadata did not join one to one"
    keep = meta.site_std.notna().values & (np.asarray(X.sum(axis=1)).ravel() > 0)
    X, meta = X[keep], meta[keep].reset_index(drop=True)
    steps.append({"step": "in sample metadata, some genus reported", "n_samples": len(meta),
                  "n_projects": meta.project.nunique(), "n_taxa": len(taxa)})

    sp.save_npz(out / "profiles.npz", X.astype(np.float32))
    (out / "taxa.txt").write_text("\n".join(taxa) + "\n", encoding="utf-8")
    meta.to_csv(out / "meta.csv", index=False)
    pd.DataFrame(steps).to_csv(out / "filter_steps.csv", index=False)
    print(pd.DataFrame(steps).to_string(index=False))
    print(meta.groupby("site_std").agg(samples=("sample", "count"),
                                       studies=("project", "nunique")).to_string())
    print("genus sum per sample, percent:", pd.Series(np.asarray(X.sum(axis=1)).ravel()).describe().round(1).to_dict())


if __name__ == "__main__":
    main()
