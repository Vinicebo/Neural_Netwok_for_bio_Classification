"""Apply the criteria fixed before the download to the MicrobeAtlas metadata (data only).
Run from bodysite_xproject/: python -I .audit/microbeatlas_metadata_check.py data/microbeatlas/metadata_2026-12-17 "$(pwd)" > .audit/microbeatlas_metadata_check.out.txt
"""
import csv
import sys
from pathlib import Path

import pandas as pd

folder, root = Path(sys.argv[1]), Path(sys.argv[2])
ENV_COLS = ["sid", "env", "c2", "tech", "kw", "c5", "project", "inst", "c8"]
env = pd.read_csv(folder / "samples.env.info.tsv", sep="\t", header=0, names=ENV_COLS, dtype=str,
                  quoting=csv.QUOTE_NONE, on_bad_lines="skip", keep_default_na=False,
                  usecols=[0, 1, 2, 3, 6])
runs = pd.read_csv(folder / "runs.info.tsv.gz", sep="\t", header=0, dtype=str, quoting=csv.QUOTE_NONE,
                   on_bad_lines="skip", keep_default_na=False, compression="gzip",
                   usecols=["Run", "Sample", "BioProject", "Instrument", "Strategy"])
env["run"] = env.sid.str.split(".").str[0]
env["sample"] = env.sid.str.split(".").str[1]
d = env.merge(runs[["Run", "BioProject", "Instrument"]], left_on="run", right_on="Run", how="left")
print(f"runs {len(d):,}; samples {d['sample'].nunique():,}; BioProjects {d.BioProject.nunique():,}; "
      f"BioProject present {d.BioProject.notna().mean():.4f}; instrument present {(d.Instrument.fillna('') != '').mean():.4f}")

# human, one body-site token, not transcriptomic
SITES = {"gut": "Gut", "oral": "Oral", "skin": "Skin", "urogenital": "Urogenital", "nose": "Nasal",
         "lung": "LowerAirway", "gastric": "Stomach (extra)"}
d["is_human"] = d.env.str.split("|").map(lambda t: "animal;human" in t)
d["site_tokens"] = d.c2.str.split(";").map(lambda t: sorted({SITES[x] for x in t if x in SITES}))
d["n_sites"] = d.site_tokens.str.len()
h = d[d.is_human]
print(f"\nhuman runs {len(h):,} ({len(h) / len(d):.3f} of all); samples {h['sample'].nunique():,}; "
      f"projects {h.BioProject.nunique():,}")
print("human runs with 0 / 1 / 2+ site tokens:", (h.n_sites == 0).sum(), (h.n_sites == 1).sum(), (h.n_sites >= 2).sum())
print("human tech:", h.tech.value_counts().to_dict())
lab = h[(h.n_sites == 1) & (h.tech != "RNAseq")].copy()
lab["site"] = lab.site_tokens.str[0]
g = lab.groupby("site").agg(runs=("run", "size"), samples=("sample", "nunique"), projects=("BioProject", "nunique"))
g["projects_>=2_sites?"] = 0
print("\nHuman, exactly one site token, not RNA-seq (candidate labels):")
print(g.sort_values("projects", ascending=False).drop(columns="projects_>=2_sites?").to_string())
ok = g[(g.projects >= 5) & (~g.index.str.contains("extra"))]
print(f"\nCriterion: at least 5 of the 6 PRIME sites with >= 5 projects each -> {len(ok)} sites pass: {list(ok.index)}")

# project x site confound on the labelled human runs
ps = lab.groupby("BioProject").site.agg(lambda s: s.nunique())
print(f"\nlabelled projects {len(ps):,}; single-site projects {(ps == 1).sum():,} ({(ps == 1).mean():.3f}); "
      f"samples in single-site projects {lab.BioProject.map(ps).eq(1).mean():.3f}")
big = lab.groupby("BioProject").size()
print("projects with >= 25 labelled runs:", (big >= 25).sum(), "| runs in them", int(big[big >= 25].sum()))

# instrument family among labelled human runs
def fam(x):
    x = (x or "").lower()
    for k, v in [("novaseq", "NovaSeq"), ("miniseq", "MiniSeq"), ("nextseq", "NextSeq"), ("miseq", "MiSeq"),
                 ("hiseq", "HiSeq"), ("454", "454"), ("ion torrent", "Ion Torrent"), ("pacbio", "PacBio"),
                 ("minion", "Nanopore"), ("genome analyzer", "Genome Analyzer"), ("unspecified", "Unspecified")]:
        if k in x:
            return v
    return "Other"
lab["family"] = lab.Instrument.map(fam)
print("\nInstrument family, labelled human runs:")
print((lab.family.value_counts()).to_string())
print("site x family (rows = site, runs):")
print(pd.crosstab(lab.site, lab.family).to_string())

# location
ll = pd.read_csv(folder / "samples.info.latlon.parsed.tsv", sep="\t", dtype=str, quoting=csv.QUOTE_NONE,
                 on_bad_lines="skip", keep_default_na=False, usecols=["Sample", "LatitudeParsed"])
has = set(ll.Sample[ll.LatitudeParsed != "None"])
print(f"\nlat/lon parsed: {len(has):,} of {len(ll):,} samples ({len(has) / len(ll):.3f}); "
      f"in labelled human samples: {lab['sample'].isin(has).mean():.3f}; in all runs: {d['sample'].isin(has).mean():.3f}")

# overlap with PRIME cache and the Compendium
pm = pd.read_csv(root / "data/prime/sample_metadata.csv", usecols=["Run", "BioProject"], dtype=str)
cf = pd.read_csv(root / "outputs/round6/compendium/folds_groupkfold10.csv", usecols=["sample", "project"], dtype=str)
cf["run"] = cf["sample"].str.split("_", n=1).str[1]
allruns = set(d.run)
print(f"\nPRIME cached metadata: {len(pm):,} runs, {pm.BioProject.nunique()} BioProjects; "
      f"runs also in MicrobeAtlas {pm.Run.isin(allruns).mean():.3f}; projects also in MicrobeAtlas "
      f"{pm.BioProject.drop_duplicates().isin(set(d.BioProject)).mean():.3f}")
print(f"Compendium drawn: {len(cf):,} runs, {cf.project.nunique()} projects; "
      f"runs also in MicrobeAtlas {cf.run.isin(allruns).mean():.3f}; projects also in MicrobeAtlas "
      f"{cf.project.drop_duplicates().isin(set(d.BioProject)).mean():.3f}")

# ---- follow-up diagnostics -------------------------------------------------------------------
print("\n=== follow-up ===")
for thr in (25, 40):
    keep = big[big >= thr].index
    sub = lab[lab.BioProject.isin(keep)]
    pss = sub.groupby("BioProject").site.nunique()
    per_site = sub.groupby("site").BioProject.nunique().to_dict()
    print(f"projects with >= {thr} labelled runs: {len(keep):,}; single-site {(pss == 1).sum():,} ({(pss == 1).mean():.3f}); "
          f"runs in single-site projects {sub.BioProject.map(pss).eq(1).mean():.3f}; projects per site {per_site}")
# PRIME: run overlap by project
pmr = pm.dropna().copy()
pmr["in_ma"] = pmr.Run.isin(allruns)
byp = pmr.groupby("BioProject").in_ma.agg(["size", "sum"])
print(f"\nPRIME projects: {len(byp)}; with any run in MicrobeAtlas {(byp['sum'] > 0).sum()}; with all runs {(byp['sum'] == byp['size']).sum()}")
ma_proj = set(d.BioProject.dropna())
hit = byp[byp["sum"] > 0].copy()
hit["project_id_in_MA"] = [p in ma_proj for p in hit.index]
print(hit.sort_values("sum", ascending=False).head(12).to_string())
# which MicrobeAtlas project id do those PRIME runs carry?
rm = d.drop_duplicates("run").set_index("run").BioProject
mm = pmr[pmr.in_ma].copy()
mm["ma_project"] = mm.Run.map(rm)
print("PRIME runs in MA whose MA BioProject equals the PRIME BioProject:", (mm.ma_project == mm.BioProject).mean().round(4))
cfm = cf.copy(); cfm["ma_project"] = cfm.run.map(rm)
print("Compendium runs in MA whose MA BioProject equals the Compendium project:",
      (cfm.dropna(subset=["ma_project"]).ma_project == cfm.dropna(subset=["ma_project"]).project).mean().round(4))

# ---- label agreement on the runs shared with PRIME ---------------------------------------------
pmb = pd.read_csv(root / "data/prime/sample_metadata.csv", usecols=["Run", "Body_Site", "Systems"], dtype=str)
sh = pmb.merge(d.drop_duplicates("run")[["run", "is_human", "site_tokens", "n_sites", "tech"]], left_on="Run", right_on="run")
sh["ma_label"] = sh.apply(lambda r: (r.site_tokens[0] if r.n_sites == 1 else "none/ambiguous") if r.is_human else "not human", axis=1)
print(f"\nshared runs PRIME x MicrobeAtlas: {len(sh):,}")
top = sh.Body_Site.fillna("NA").value_counts().head(10).index
print(pd.crosstab(sh.Body_Site.fillna("NA").where(sh.Body_Site.fillna("NA").isin(top), "other"), sh.ma_label).to_string())
