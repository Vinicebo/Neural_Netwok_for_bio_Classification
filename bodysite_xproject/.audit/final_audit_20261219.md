# Final audit of the tests and methods, 19/12/2026

Goal: confirm that the numbers and methods behind the meeting of 21/12 are correct. Read-only apart from this
file, two scripts and the log. Nothing in the README, the roteiro or CLAUDE.md was changed by the audit.

## What was rerun or recomputed (measured)

| Check | Result |
|---|---|
| `.audit/t6_check_readme.py` (T1, T2, T4, T6 tables against their CSVs) | 337 cells, 0 wrong |
| `.audit/t5_5seed_table.py` against the README T5 tables | 29 table rows, all verbatim in the README |
| `.audit/project_region_section.py` against the README Project x region section | 25 table rows, all verbatim in the README |
| `.audit/microbeatlas_stage1_report.py`, rerun | Output byte-identical to `.audit/microbeatlas_stage1_report.out.txt` |
| U, majority accuracy, balanced accuracy and single-label shares, new independent code and sklearn, from the two contingency tables | Compendium U 0.9834, accuracy 0.9922, balanced 0.9785, 253 of 263 projects; MicrobeAtlas U 0.8432, accuracy 0.9201, balanced 0.8200, 1,758 of 1,849. All equal the README |
| Instrument criterion recomputed from `outputs/instrument_correction/results_per_seed.csv` | DEBIAS-M by instrument 0 of 5 seeds (region -0.0065, instrument +0.2015); DEBIAS-M by project 0 of 5; the four CLR variants and plain CLR 0 of 1 |
| PRIME T4 paired differences recomputed from `outputs/debiasm/prime/runs.csv` | P0 +0.0031 and -0.0470, P1 -0.0012 and -0.0500, D -0.0498 and -0.0238 (K-fold balanced accuracy and study control); control lower in 5 of 5 seeds for all three. Equal to `verdict.csv` and the README |
| Class weights of the roteiro (47,330 samples, 6 classes) recomputed from `outputs/phase0/predictions/A_lopo_s0.csv.gz` | Counts, studies and weights equal the roteiro. The ratio LowerAirway to Gut is 52.26, the roteiro says 51 (finding 3) |
| Every number of the roteiro looked up in the README | 17 not found: 11 are the class table above (checked separately), 1 is a format false positive (37,378), 3 are roundings (0.66 twice, 0.98), 1 is 55 min (README 54.6), 1 is 98.1% (258 of 263). The 51 of finding 3 was found by the recomputation, not by this lookup |

## Method read in code

- DEBIAS-M (`experiments/debiasm_compendium.py`) fits on training projects with their labels. Held-out projects
  enter only the batch-similarity term, with no labels. The forest is trained on corrected training rows and
  scored on corrected held-out rows. No held-out label is used.
- PCA P1 (`experiments/compendium_linear.py`) is fitted inside each fold on its training rows. P0 is fitted once
  on 93,612 pre-training samples (transductive) and is labelled so.
- Every new Compendium arm reads the frozen folds file and asserts that its sample order matches. The A gate
  (A rerun against `debiasm_runs.csv`, within 0.001) is in the script.
- D's mixed score and study control use rows corrected by 10 different fold models. The README says so and
  calls D's control possibly overstated, which makes the reported fall of D's study control conservative
  (inference, not tested). It does not change a verdict, because D fails on the target metric.

## Findings

| # | Severity | Finding | Evidence |
|---|---|---|---|
| 1 | High | **The MicrobeAtlas against Compendium comparison of stage 1 is not like for like.** The Compendium scored set keeps at most 200 samples per project (118 of its 263 projects sit at 200, fixed draw, seed 42). Stage 1 used every labelled MicrobeAtlas run, up to 23,661 per project. Capping a database dilutes its large mixed projects, so it raises U and the share of runs in single-label projects. With the same cap MicrobeAtlas gives accuracy 0.972, balanced 0.919, U 0.950, 92.7% of runs in single-site projects, mixed projects 7.3% of runs. Without the cap the Compendium pool gives accuracy 0.978, balanced 0.952, U 0.942, 88.0% of runs in single-region projects. The gap in U to the Compendium is 0.033 capped and 0.099 uncapped, against the 0.140 the README and the roteiro quote. The direction survives (MicrobeAtlas is less nested), the size does not. Expectation 1 (U at least 0.90, accuracy at least 0.95) is met with the cap and not met without it. | `.audit/final_audit_cap_check.py` and its output |
| 2 | Medium | The instrument rows of the same comparison also move with the cap. MicrobeAtlas capped: MiSeq 53.4% of runs, U(site given family) 0.036, U(family given project) 0.966, 93.0% of projects and 90.3% of runs in one-family projects. Uncapped (README): 44.0%, 0.075, 0.930, 93.0% and 74.1%. The Compendium: 84.9%, 0.055, 0.984, 98.1% and 97.3%. "Less nested in the project than in the Compendium" holds only in part. "The family tells little about the site" holds in every version. | same output |
| 3 | Low | The roteiro says one LowerAirway sample weighs "about 51" Gut samples. The ratio is 52.26 (it divided rounded weights, 12.83 by 0.25). Gut also has 51 studies, which makes the 51 easy to misread. | recomputed from the saved predictions |
| 4 | Low | The new PRIME paragraph of the roteiro does not carry the README caveat that D's study control mixes 10 fold models, so the 0.024 fall is probably an understatement. | README T4 reading, last bullet |
| 5 | Low | Two log rows (audit-prime, audit-ae) still read "open". Of their items only finding 9 (resume keys by name and seed, not fixed, use a fresh folder) is still open. | `.audit/audit_and_tests.tsv` rows 6 and 9, README finding 9 |
| 6 | Low | CLAUDE.md still says "the next one is about 08/12". The meeting is 21/12. The memory note `next-test-pca-nmf-control.md` says the PCA control runs first, and it is done. | CLAUDE.md line 22 |
| 7 | Risk | Nothing is committed since `8afb5a0` (round 4). 67 untracked and 9 modified files, among them the README, the experiments of rounds 5 to 7 and `.audit/`. `outputs*/` and `data/` are gitignored by design, so the results live only on this disk. | `git status` |
| 8 | Info | U is the plug-in estimate, so it carries the positive bias that the permutation null shows: 0.010 for MicrobeAtlas and 0.020 for the Compendium. Net of it, U is 0.834 and 0.964. No conclusion changes. | `summary.json`, README step 5 |

## Not checked

- No model was retrained. The checks reuse the saved predictions and CSVs, and the gates of the original runs.
- The older sections of the README (rounds 1 to 6) were not re-audited cell by cell. `t6_check_readme.py`
  covers only T1, T2, T4 and T6.
- The MicrobeAtlas label rule rests on the third column of `samples.env.info.tsv` and was checked against PRIME
  only on 25,714 shared runs, 99.2% of them American Gut. Nasal is not validated.

## Applied on 19/12/2026 (after the user answered "pode corrigir o roteiro e o readme com os achados")

- Findings 1 and 2. README, stage 1 section: new subsection "Like for like" (tables generated from the
  full-precision CSVs of the two cap scripts), Reading bullets, expectations table, comparator sentence, labels of
  the Compendium rows, Corrections item 3, Not done, plus two sentences of the section "MicrobeAtlas as a
  candidate database". Roteiro, MicrobeAtlas block: table, bullets and English quote.
- New script `.audit/final_audit_cap_bootstrap.py` adds the SD of a bootstrap over projects (10,000 draws).
  It qualifies finding 1. With both databases capped at 200 per project, U is 0.950 +- 0.007 against
  0.983 +- 0.007, a gap of 0.033 (SD of the gap 0.009, 3.6 SDs). With neither capped, 0.843 +- 0.038 against
  0.942 +- 0.034, a gap of 0.099 (SD 0.051, 1.9 SDs, within what noise can explain). So "the direction survives"
  holds at equal cap and is not established without a cap.
- Finding 2 value corrected here: U(family given project) with the cap is 0.966 (0.96646). The first version of
  this report rounded the 4-decimal print (0.9665) up to 0.967.
- Finding 3. Roteiro: 51 changed to 52 (52.3 from 32,137 / 615), table text and English quote.
- Finding 4. Roteiro, PRIME paragraph: the caveat that D's study control mixes 10 fold models, so the 0.024 fall may
  be an understatement, with a matching English sentence.
- Not applied, not asked: finding 5 (log rows 6 and 9 stay as logged), finding 6 (CLAUDE.md line 22 and the memory
  note) and finding 7 (nothing committed).
- Check of the correction: `.audit/final_audit_fix_check.py` (generated tables verbatim in the README and the
  roteiro; every number on an added or changed line found in a source other than the new text; no dash characters).
  Result: 4 of 4 tables verbatim; README 310 tokens, 0 not found; roteiro 148 tokens, 0 not found (52.3 is the
  ratio 32,137 / 615 = 52.26 rounded, which this report states; before it did, 52.3 was the one token not found).
  `t6_check_readme.py`: 337 cells, 0 wrong. Output: `.audit/final_audit_fix_check.out.txt`.
