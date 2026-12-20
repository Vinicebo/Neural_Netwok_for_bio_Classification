"""MicrobeAtlas stage 1, step 1: export the labelled human runs and read what stands behind the Nasal label.

Design (fixed before any statistic): .audit/microbeatlas_stage1_design.md.
Reads only the metadata already on disk. Run from bodysite_xproject/:

    PYTHONIOENCODING=utf-8 python -I .audit/microbeatlas_stage1_export.py \
        data/microbeatlas/metadata_2026-12-17 data/microbeatlas "$(pwd)" > .audit/microbeatlas_stage1_export.out.txt

Writes, in the second folder: labelled_main.csv.gz, labelled_no_prime_overlap.csv.gz, labelled_six_sites.csv.gz
(columns run, sample, project, site, instrument_model, instrument_family). Gitignored with data/.
"""
import csv
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

folder, outdir, root = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(root / "experiments"))
sys.path.insert(0, str(root))
from instrument_correction_hmc import instrument_family  # noqa: E402  (same family rules as the Compendium audit)

SITES = {"gut": "Gut", "oral": "Oral", "skin": "Skin", "urogenital": "Urogenital", "nose": "Nasal",
         "lung": "LowerAirway", "gastric": "Stomach (extra)"}
README_RUNS = {"Gut": 255638, "Oral": 60876, "Skin": 44164, "Urogenital": 42064, "LowerAirway": 19895,
               "Nasal": 6212, "Stomach (extra)": 3005}
ENV_COLS = ["sid", "env", "tok", "tech", "kw", "c5", "project", "inst", "c8"]

# ---- pass 1: the environment file, in chunks (the Keywords column is long) -------------------------
parts = []
n_rows = 0
for ch in pd.read_csv(folder / "samples.env.info.tsv", sep="\t", header=0, names=ENV_COLS, dtype=str,
                      quoting=csv.QUOTE_NONE, on_bad_lines="skip", keep_default_na=False,
                      usecols=[0, 1, 2, 3, 4], chunksize=400_000):
    n_rows += len(ch)
    ch = ch[ch.env.str.split("|").map(lambda t: "animal;human" in t)].copy()
    toks = ch.tok.str.split(";").map(lambda t: sorted({SITES[x] for x in t if x in SITES}))
    ch = ch[(toks.str.len() == 1) & (ch.tech != "RNAseq")].copy()
    ch["site"] = toks[ch.index].str[0]
    ch["kw"] = ch.kw.where(ch.site == "Nasal", "")  # keep the free text only where it is read below
    parts.append(ch[["sid", "site", "kw"]])
lab = pd.concat(parts, ignore_index=True)
lab["run"] = lab.sid.str.split(".").str[0]
assert lab.run.is_unique
print(f"env rows read {n_rows:,}; labelled human runs {len(lab):,}")
got = lab.site.value_counts().to_dict()
assert got == README_RUNS, f"labelled runs per site differ from the README: {got}"
print("runs per site equal the README table:", got)

# ---- pass 2: runs.info, only the labelled runs ----------------------------------------------------------
want = set(lab.run)
rparts = []
for ch in pd.read_csv(folder / "runs.info.tsv.gz", sep="\t", header=0, dtype=str, quoting=csv.QUOTE_NONE,
                      on_bad_lines="skip", keep_default_na=False, compression="gzip",
                      usecols=["Run", "Sample", "BioProject", "Instrument", "Description"], chunksize=400_000):
    ch = ch[ch.Run.isin(want)]
    rparts.append(ch)
ri = pd.concat(rparts, ignore_index=True)
assert ri.Run.is_unique, "runs.info lists a run twice"
d = lab.merge(ri, left_on="run", right_on="Run", how="left", validate="one_to_one")
assert len(d) == len(lab) and d.BioProject.notna().all() and (d.BioProject != "").all()
d["instrument_model"] = d.Instrument.str.strip()
fam = {m: instrument_family(m) for m in d.instrument_model.unique()}
d["instrument_family"] = d.instrument_model.map(fam)
d = d.rename(columns={"BioProject": "project", "Sample": "sample"})
print(f"projects {d.project.nunique():,}; instrument families {d.instrument_family.value_counts().to_dict()}")

# ---- the projects PRIME also holds ----------------------------------------------------------------------
pm = pd.read_csv(root / "data/prime/sample_metadata.csv", usecols=["Run", "BioProject"], dtype=str).dropna()
shared_runs = pm[pm.Run.isin(set(d.run))]
shared_projects = sorted(set(shared_runs.BioProject) & set(d.project))
print("PRIME BioProjects with a labelled run in MicrobeAtlas:", shared_projects)
assert set(shared_projects) <= {"PRJEB11419", "PRJNA398089", "PRJEB29237"}, shared_projects
OVERLAP = ["PRJEB11419", "PRJNA398089", "PRJEB29237"]
print("labelled runs in those three projects:", int(d.project.isin(OVERLAP).sum()),
      {p: int((d.project == p).sum()) for p in OVERLAP})

# ---- write the three inputs -----------------------------------------------------------------------------
cols = ["run", "sample", "project", "site", "instrument_model", "instrument_family"]
variants = {"main": d, "no_prime_overlap": d[~d.project.isin(OVERLAP)], "six_sites": d[d.site != "Stomach (extra)"]}
for name, v in variants.items():
    v[cols].to_csv(outdir / f"labelled_{name}.csv.gz", index=False)
    print(f"labelled_{name}.csv.gz: {len(v):,} runs, {v.project.nunique():,} projects, sites {v.site.nunique()}")

# ---- the Nasal read: no threshold, changes nothing above --------------------------------------------
nas = d[d.site == "Nasal"].copy()
NASAL = re.compile(r"nare|nasal|nasopharyn|nostril")
OTHER = re.compile(r"\b(skin|oral|mouth|saliva|gut|stool|fecal|feces|vagin\w*|lung|sputum|throat|pharyn\w*)\b")
tokens = nas.kw.str.lower().str.split(";")
has_nasal_word = tokens.map(lambda t: any(NASAL.search(x) for x in t))
other_site = tokens.map(lambda t: any(OTHER.search(x) for x in t if not NASAL.search(x)))
print(f"\nNASAL READ. Nasal runs {len(nas):,} in {nas.project.nunique()} projects")
print(f"  Keywords hold a nasal word besides the token 'nose' (nare, nasal, nasopharyn, nostril): "
      f"{has_nasal_word.mean():.3f} of runs")
print(f"  Keywords also name another body site: {other_site.mean():.3f} of runs")
generic = {"nose", "human", "human-associated", "association", "mucosa", ""}
rows = []
for p, g in nas.groupby("project"):
    c = Counter(x for t in g.kw.str.lower().str.split(";") for x in set(t) if x not in generic)
    desc = g.Description.str.strip().replace("", "(empty)").value_counts().index[0][:70]
    rows.append((p, len(g), ", ".join(k for k, _ in c.most_common(7)), desc))
tab = pd.DataFrame(rows, columns=["project", "runs", "top keywords besides nose/human", "most common description"])
print(tab.sort_values("runs", ascending=False).to_string(index=False, max_colwidth=75))
