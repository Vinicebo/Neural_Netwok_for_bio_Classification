"""Count the BioProject placeholder '-' in the MicrobeAtlas run table (source of the README correction, 18/12/2026).

Run from bodysite_xproject/:

    PYTHONIOENCODING=utf-8 python -I .audit/microbeatlas_placeholder_count.py \
        data/microbeatlas/metadata_2026-12-17 data/microbeatlas > .audit/microbeatlas_placeholder_count.out.txt
"""
import csv
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

folder, outdir = Path(sys.argv[1]), Path(sys.argv[2])

n = 0
kinds = Counter()
for ch in pd.read_csv(folder / "runs.info.tsv.gz", sep="\t", header=0, dtype=str, quoting=csv.QUOTE_NONE,
                      on_bad_lines="skip", keep_default_na=False, compression="gzip",
                      usecols=["Run", "BioProject"], chunksize=400_000):
    n += len(ch)
    bp = ch.BioProject
    kinds["placeholder '-'"] += int((bp == "-").sum())
    kinds["empty"] += int((bp == "").sum())
    kinds["accession (PRJ/ERP/SRP/DRP)"] += int(bp.str.match(r"^(PRJ|ERP|SRP|DRP)").sum())
print(f"runs.info rows read: {n:,}")
for k, v in kinds.items():
    print(f"  {k}: {v:,} ({v / n:.4%})")
print(f"  other: {n - sum(kinds.values()):,}")

lab = pd.read_csv(outdir / "labelled_main.csv.gz", dtype=str, keep_default_na=False)
ph = lab[lab.project == "-"]
print(f"\nlabelled runs: {len(lab):,}; with project '-': {len(ph):,} ({len(ph) / len(lab):.4%})")
print("  by site:", ph.site.value_counts().to_dict())
print("  by instrument family:", ph.instrument_family.value_counts().to_dict())
print(f"labelled projects with the placeholder removed: {lab[lab.project != '-'].project.nunique():,}")
