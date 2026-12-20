# MicrobeAtlas, stage 1: the project x region tests, with body site as the label

Written on 18/12/2026, before any statistic below was computed. Stage 1 uses only the metadata already
on disk (`data/microbeatlas/metadata_2026-12-17`). Nothing is downloaded. No model is trained.

## Data

- Unit: the run. Project: the BioProject from `runs.info.tsv.gz`. Instrument: its `Instrument` field.
- Labelled runs: the rule of the README section "MicrobeAtlas as a candidate database". Environment
  terms include `animal;human`, the third column of `samples.env.info.tsv` (its header is `_`) holds
  exactly one of gut, oral, skin, urogenital, nose, lung, gastric, and the technology is not RNA-seq.
  nose is read as Nasal, lung as LowerAirway, gastric as Stomach (extra). 431,854 runs expected.
- The README calls that third column "the keyword column". It is not the column the header calls
  `Keywords` (the fifth). The README wording is corrected when the results are recorded.

## Runs

| Variant | Runs | What it answers |
|---|---|---|
| main | all 431,854 labelled runs, 7 labels | The same tests as the Compendium, on every label the rule gives |
| no_prime_overlap | main minus PRJEB11419, PRJNA398089 and PRJEB29237 | Does the result depend on the 3 projects that PRIME also holds |
| six_sites | main minus Stomach, 6 labels | The label set of PRIME |

Same script as the Compendium (`experiments/project_region_analysis.py`, `--region-col site`), seed 0,
10,000 permutations, bootstrap over projects with 10,000 draws (the draws the README quotes for the
Compendium). The five metrics (accuracy, balanced accuracy, weighted F1, macro F1, micro F1) come with
the bootstrap SD, recomputed from the contingency table as `.audit/project_region_section.py` does.
Micro F1 equals accuracy. There are no seeds, so the SD is the bootstrap over projects.

Instrument block, main variant only: the `audit()` function of `experiments/instrument_correction_hmc.py`
(the same definitions as the Compendium audit: instrument family from `instrument_family()`, 1,000
permutations), on the same runs. Added here: the share of projects with one instrument family.

## Nasal read (no threshold, changes nothing above)

The Nasal label comes from the single token `nose`. To see what stands behind it, for the labelled Nasal
runs: the share whose `Keywords` hold a nasal word other than the token itself (nare, nasal,
nasopharyn, nostril), the share that also name another body site (skin, oral, mouth, saliva, gut, stool,
fecal, feces, vagin, lung, sputum, throat, pharyn), and for each of the 30 projects its run count, most
common keywords and most common description. Nasal stays as labelled in every variant.

## Comparator and how to read it

The Compendium (263 projects, 7 regions): 253 projects with one region (96.2%), majority accuracy
0.992, balanced 0.978, U 0.983, constant guess 0.665 and 0.143. This stage is descriptive. It has no
pass or fail. "Comparable" means U within 0.03 and accuracy within 0.02 of those values.

## Expectations, written beforehand (guesses)

1. U(site | project) is at least 0.90, and majority-site accuracy at least 0.95. Reason: 95.1% of the
   labelled projects hold one site (measured on 16/12).
2. The instrument family tells little about the site: U(site | family) at most 0.15 (0.055 in the
   Compendium).
3. The instrument is nearly nested in the project: at least 90% of projects use a single family.

## Addendum, 18/12/2026, after the first run of the three variants (not part of the design above)

The first run turned up the project id `-` on 3,948 labelled runs (0.9%) and on 16,263 of 2,690,734 runs
overall (0.6%). It is a placeholder for a missing project, not a study, and the three variants above
treat it as one project. The README sentence "the BioProject is present for all 2,690,735 runs" is
therefore too strong (99.4% hold an accession) and is corrected when the results are recorded.

A fourth variant, `no_placeholder` (main minus those runs, 427,906 runs), runs with the same procedure.
Both are reported, and expectations 1 to 3 are judged on both. A quick count on the contingency tables,
made before this run, gave accuracy 0.926 and U 0.851 without the placeholder against 0.920 and 0.843
with it. So the placeholder is not what keeps U below the expectation. The instrument block was
started before this was found and keeps the placeholder as one project; it matters only for the share
of projects with one family (1 project of 1,849).
