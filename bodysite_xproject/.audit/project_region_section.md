## Project × region and instrument confounding on the Compendium (Prof. Rosen's emails; run 12/12, written up 15/12)

Two emails from Prof. Rosen ask for this. The first (08/12) asks how much the project tells about the
geographic region, because DEBIAS-M by project may then remove region signal along with project
signal. The second asks whether to correct for the instrument (MiSeq, 454, HiSeq, NovaSeq and so on)
instead of the project, because it has fewer categories and the Compendium is large. This section holds
the confounding numbers for both. The correction test itself is T5, in the section below.

### Project × region (email of 08/12)

Design. The 37,378 samples of 263 projects that the DEBIAS-M runs score (list in
`resultados_projeto_regiao/debiasm_scored_samples.txt`, metadata `outputs/round6/compendium/meta.csv`),
7 world regions. Script `experiments/project_region_analysis.py`, run on 12/12 with
10,000 permutations (seed 0). Sources, all in `resultados_projeto_regiao/`: `contingency_table.csv`
(step 1), `summary.json`, `summary.md`, `project_summary.csv`, `region_summary.csv`,
`heatmap_all_projects.png` (every project), `heatmap_mixed_projects.png` (the 10 projects with
more than one region) and `permutation_null.png`. On 15/12 every number below was recomputed from
`contingency_table.csv` by `.audit/project_region_section.py`. Point values equal `summary.json`; the SDs
differ in the third decimal (see the note under the table).

| Step | Result |
|---|---|
| 1. Contingency table | 263 projects × 7 regions, `contingency_table.csv` |
| 2. Projects with samples from one region only | 253 of 263 (96.2%), holding 35,839 samples (95.9%). The other 10 projects hold 1,539 samples. |
| 3. Predict region from the project's majority region | Table below. |
| 4. Uncertainty coefficient U(R given P) = I(P;R) / H(R) | H(R) = 1.641 bits, I(P;R) = 1.614 bits, U = 0.983 (SD 0.006 over projects, 95% interval 0.968 to 0.994). |
| 5. Permutation test | 10,000 shuffles of region among samples with projects fixed. Null U: mean 0.020, maximum 0.023. p = 0.0001, the smallest possible with 10,000 shuffles. |
| 6. Heatmaps | `heatmap_all_projects.png`, `heatmap_mixed_projects.png` |

Step 3 uses the projects that exist, and no project is held out. It is one computation without seeds,
so ± is the SD of a bootstrap over projects (10,000 draws):

| Predictor | Accuracy | Balanced accuracy | F1 (weighted) | Macro F1 | Micro F1 |
|---|---|---|---|---|---|
| Project's majority region | 0.992 ± 0.003 | 0.978 ± 0.017 | 0.992 ± 0.003 | 0.981 ± 0.015 | 0.992 ± 0.003 |

Micro F1 equals accuracy (one label per sample). A constant guess of the largest region
(Europe and Northern America) scores accuracy 0.665 and balanced accuracy 0.143. The SDs here are
recomputed with 10,000 draws; `summary.md` quotes 1,000-draw values that differ in the third decimal
(macro F1 0.014 there, 0.015 here; U 0.007 there, 0.006 here). The draws depend on the row order of
the table, and the saved table is sorted differently from the run, so the 1,000-draw values cannot be
reproduced bit for bit.

Region balanced accuracy and the project fingerprint (the study control: a forest that guesses the
project, accuracy), mean ± SD over seeds 0–4 on the same frozen folds (`outputs/debiasm/compendium/debiasm_runs.csv`,
`outputs/compendium_linear/runs.csv`; D's region value is `lopo_foldmodel_balacc`, as in T1):

| Arm | Region balanced accuracy | Project fingerprint |
|---|---|---|
| A, raw genus | 0.230 ± 0.002 | 0.774 ± 0.001 |
| D, DEBIAS-M by project | 0.144 ± 0.000 | 0.699 ± 0.001 |
| P1, PCA(32) per fold | 0.231 ± 0.001 | 0.541 ± 0.001 |

**Reading.**

- The project almost determines the region. U is 0.983, and 253 of 263 projects hold one region. The
  p-value sits at its floor, so the effect size is the result.
- This is association inside the projects that exist. It does not test generalisation to unseen
  projects, which is what LOPO measures (the email says the same).
- Under the permutation null the majority-region accuracy averages 0.665 and the balanced
  accuracy 0.143, the same as the constant-guess baselines. The observed
  0.992 and 0.978 are far from them.
- DEBIAS-M lowers the fingerprint (0.774 to 0.699) and region falls (0.230 to 0.144). That
  fits the confounding. It does not show the confounding is the cause. P1 lowers the fingerprint more
  (0.541) and keeps region (0.231), on the same folds and seeds. So the confounding makes a loss possible
  and does not make it inevitable (inference; D and P1 remove different things from the data).
- The confounding is near perfect, not perfect: 10 projects mix regions and U is below 1. As the email
  says, even perfect confounding would not prove that every project effect is biological. Here the
  data cannot tell which differences between most projects are technical and which are geographic.

### Instrument (email on correcting by instrument)

Audit run on 12/12 on the same 37,378 samples: `experiments/instrument_correction_hmc.py --audit-only`
(1,000 permutations). Outputs in `out_hmc_instrument_37378/` (`audit.md`, `audit_confounding.csv`,
`audit_instrument_family_counts.csv`, `audit_instrument_x_region.csv` and `.png`, `analysed_samples.csv`).
On 15/12 the counts and the confounding table were recomputed from `analysed_samples.csv` and match.
`audit.md` predates the fix of audit finding 4 and labels one family iSeq. Its only model is Illumina
MiniSeq (checked in `analysed_samples.csv`), so only the label is old.

| Instrument family | Samples | Projects | Regions | Share of samples |
|---|---|---|---|---|
| MiSeq | 31,721 | 227 | 7 | 84.9% |
| HiSeq | 2,718 | 20 | 4 | 7.3% |
| 454 | 737 | 5 | 1 | 2.0% |
| Unspecified | 660 | 5 | 3 | 1.8% |
| NextSeq | 659 | 4 | 1 | 1.8% |
| NovaSeq | 537 | 5 | 2 | 1.4% |
| MiniSeq (shown as iSeq in `audit.md`) | 346 | 2 | 1 | 0.9% |

How much each factor tells about region (one computation, so no SD; U = I(F;R) / H(R); p from 1,000
shuffles, so 0.001 is the smallest possible):

| Factor | Levels | Majority-region accuracy | Majority-region balanced accuracy | U(R given F) | I (bits) | p |
|---|---|---|---|---|---|---|
| Project | 263 | 0.992 | 0.978 | 0.983 | 1.614 | 0.001 |
| Instrument family | 7 | 0.674 | 0.153 | 0.055 | 0.090 | 0.001 |
| Instrument model | 11 | 0.679 | 0.157 | 0.065 | 0.106 | 0.001 |

**Reading.**

- The instrument family tells little about region. U is 0.055, and the balanced accuracy
  of guessing region from the family is 0.153, near the 0.143 of chance. For the project they
  are 0.983 and 0.978. Two parts of the email's premise hold. There are 7 categories against 263, and they
  are far less tied to region. Correcting the instrument is therefore less likely to remove region than
  correcting the project (inference). Whether it is a better variable to denoise on is what T5 tests.
- The instrument is nearly nested in the project. 258 of 263 projects use one family and
  U(F given P) = 0.984. A correction by instrument is close to a coarse correction by project. MiSeq
  holds 84.9% of the samples.
- Three small families sit in Europe and Northern America only: 454 (737 samples), NextSeq
  (659) and MiniSeq (346). NovaSeq has two regions (Eastern and South-Eastern Asia
  437, Europe and Northern America 100).
- The correction results are in T5. DEBIAS-M by instrument has five seeds ("Five seeds of DEBIAS-M by
  instrument") and meets the criterion in 0 of 5. The four CLR corrections have seed 0 only, and none of
  them meets it there.
