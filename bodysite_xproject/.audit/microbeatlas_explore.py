"""Value distributions of the MicrobeAtlas metadata files (reads them as data only).
Run from bodysite_xproject/: python -I .audit/microbeatlas_explore.py data/microbeatlas/metadata_2026-12-17
> .audit/microbeatlas_explore.out.txt
"""
import csv
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

folder = Path(sys.argv[1])
pd.set_option("display.width", 200, "display.max_colwidth", 80)

ENV_COLS = ["sid", "env", "c2", "tech", "kw", "c5", "project", "inst", "c8"]
env = pd.read_csv(folder / "samples.env.info.tsv", sep="\t", header=0, names=ENV_COLS, dtype=str,
                  quoting=csv.QUOTE_NONE, on_bad_lines="skip", keep_default_na=False)
print(f"env rows parsed {len(env):,} (file lines 2,690,736 incl. header)")
print("unique sid", env.sid.nunique(), "| unique sample part", env.sid.str.split(".").str[1].nunique())
print("project nonempty:", (env.project != "").mean().round(4), "| unique", env.project.nunique())
print("tech:", env.tech.value_counts().head(8).to_dict())
print("env empty:", (env.env == "").mean().round(4), "| c2 empty:", (env.c2 == "").mean().round(4))

tok = Counter()
for v in env.env.values:
    for t in v.split("|"):
        tok[t] += 1
print("\nTop 45 Environments entries (split on '|'):")
for k, n in tok.most_common(45):
    print(f"  {n:>9,}  {k}")
c2 = Counter()
for v in env.c2.values:
    for t in v.split(";"):
        c2[t] += 1
print("\nTop 40 tokens of column 3 (split on ';'):")
for k, n in c2.most_common(40):
    print(f"  {n:>9,}  {k!r}")

runs = pd.read_csv(folder / "runs.info.tsv.gz", sep="\t", header=0, dtype=str, quoting=csv.QUOTE_NONE,
                   on_bad_lines="skip", keep_default_na=False, compression="gzip")
print(f"\nruns rows parsed {len(runs):,}; columns {len(runs.columns)}")
print("BioProject nonempty:", (runs.BioProject != "").mean().round(4), "| unique", runs.BioProject.nunique(),
      "| Project nonempty", (runs.Project != "").mean().round(4), "| unique", runs.Project.nunique())
print("Instrument top 25:")
print(runs.Instrument.value_counts().head(25).to_string())
print("Strategy:", runs.Strategy.value_counts().head(6).to_dict())
print("runs per Run unique:", runs.Run.nunique())
env_run = env.sid.str.split(".").str[0]
print("env runs found in runs.info:", env_run.isin(set(runs.Run)).mean().round(4))
