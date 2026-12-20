# Progress since the 03/11 meeting

Overview for the next meeting with Prof. Rosen. Every number comes from the README sections cited,
which cite their CSVs. PRIME, genus, body site; LOPO = balanced accuracy on held-out studies (92
studies, 47,330 samples); study control = a forest that guesses the study (87 studies, lower is
better). Comparisons are paired by seed (0–4) and judged by a rule fixed before running.

## 1. The 03/11 action items

| action item | status | result in one line | README section |
|---|---|---|---|
| Autoencoder length on the Compendium | **Done** | Smaller is better: latent 8 or 16 raises LOPO and lowers the study control; 64 is worse (section 6) | "Autoencoder latent size on the Compendium" |
| Balanced accuracy, macro/micro F1, precision, recall | **Done on all three databases** | The autoencoders never reduce errors: they trade them between classes (PRIME, Compendium) or lose the smallest class to the largest (curatedMetagenomicData) (sections 2 and 7) | "Audit phase 0", "Per-class metrics on the Compendium and curatedMetagenomicData" |
| Feature selection for noisy features | **Done** | Keeping genera seen in ≥ 20 studies raises LOPO by +0.008, but the study control rises too. The 0.01% cutoff by genus does the same; by entry it lowers the study control slightly, with no clear effect on LOPO | "Audit phase 1", "Audit phase 1b", "Audit phase 1: the 0.01% cutoff" |
| Masking in the autoencoder | **First version done** | No clear effect on PRIME; helps on the Compendium and curatedMetagenomicData; study control rises everywhere | "Round 7" |
| Why extreme samples are removed, and applying it | **Done** | Neither the per-study 3 SD filter nor a depth floor gives a clear gain | "Round 7", "Audit phase 1" |
| Review the Excel table | Student | — | — |

## 2. Metrics beyond balanced accuracy (phase 0)

Mean of 5 seeds, LOPO.

| | A (raw genus + forest) | M0 (autoencoder) | M2 (autoencoder + study) |
|---|---|---|---|
| Balanced accuracy, 6 classes | **0.626** | 0.624 | 0.623 |
| Balanced accuracy, 4 classes (Gut, Oral, Skin, Urogenital) | **0.890** | 0.879 | 0.865 |
| Macro-F1 | 0.610 | 0.625 | **0.626** |
| Micro-F1 | 0.888 | **0.894** | 0.891 |
| Recall Nasal / LowerAirway | 0.19 / 0.00 | 0.23 / 0.00 | 0.28 / 0.00 |

- On six classes the three cannot be told apart. On the four large classes M2 is below A (−0.026,
  95% interval over studies [−0.048, −0.010]).
- **Most of the uncertainty comes from which studies are in PRIME, not from the seed.** The 95%
  interval over studies is about 0.06 wide, against a between-seed SD of 0.001–0.005.
- **Proposal:** report the 4-class number next to the 6-class one.

## 3. Feature selection and other cheap changes to the forest (phases 1 and 1b)

LOPO with 5 seeds, against A (0.626) or against prev20 (0.633).

| change | Δ LOPO (seeds higher) | studies better / worse | Δ study control | verdict |
|---|---|---|---|---|
| **Genera detected in ≥ 20 studies (prev20, 435 of 4,593)** | **+0.0078 (5)** | 34 / 27 | +0.0099 | **helps** |
| Genera detected in ≥ 10 studies (751) | +0.0070 (5) | 33 / 24 | +0.0115 | helps |
| Depth ≥ 1,000 reads | +0.0050 (5) | 26 / 24 | +0.0023 | no clear effect |
| Relative abundance | +0.0062 (5) | 29 / 29 | −0.0038 | no clear effect |
| HistGradientBoosting instead of the forest (on prev20) | +0.0208 (5) | 36 / 39 | not run | no clear effect |

Screened but not passed: CLR, presence/absence, study-balanced weights, logistic regression, phylum
added to genus, depth floor on top of prev20.

- **Removing rare genera helps body site, but does not hide the study.** Both tasks improve, so it
  removes noise rather than study signal. This does not yet meet the goal of lowering the study
  control while raising accuracy. The forest is also about 2.5 times faster.
- **HistGradientBoosting:** the 6-class gain comes from shifting predictions toward the small
  classes:
  - Nasal recall 0.24 → 0.32, and LowerAirway 0.00 → 0.07, but with a precision of 0.03;
  - Oral 0.89 → 0.83;
  - more studies lose than gain.

  It shows how much a 6-class number can move without a better model.
- **The 0.01% cutoff, read two ways** (both passed the screen; LOPO with 5 seeds, against A):

  | reading | genera | Δ LOPO (seeds higher) | studies better / worse | Δ study control (seeds lower) | verdict |
  |---|---|---|---|---|---|
  | Drop genera with mean relative abundance < 0.01% | 339 (296 in prev20) | +0.0073 (5) | 34 / 27 | +0.0173 (0) | helps |
  | Zero each sample's entries < 0.01% of its depth | 4,593 | +0.0052 (5) | 27 / 31 | **−0.0067 (5)** | no clear effect |

  - **By genus,** it is prev20 again: the same gain and the same per-study split, with a larger
    rise in the study control.
  - **By entry,** it is the only feature-selection arm that lowers the study control, in all 5
    seeds. But more held-out studies get worse than better, so the rule says no clear effect, and
    the drop is small.

## 4. Where the errors are (phase 2, no new model)

| class | recall (A) | what happens |
|---|---|---|
| LowerAirway (9 studies) | **0 for every sample type** | Sputum → Oral 69%; BAL → Oral 56% / Gut 41%; lung and bronchus swabs → mostly Gut |
| Nasal (11 studies) | 0.19 | Nasal cavity → Skin 64%; "Nasopharynx" → Skin 75%. 299 of these 549 samples are from the American Gut Project |
| Tissue samples (542, 1%) | 0.50–0.71 | Against 0.85–0.95 for swabs and stool |

- Without the LowerAirway class, the 5-class balanced accuracy would be 0.751 (A) and 0.760 (prev20),
  with the predictions unchanged.
- **Narrowing LowerAirway to sputum and BAL cannot help without retraining**, because those samples
  are also at zero.

## 5. scDifformer methods on three databases (round 7)

| method | PRIME (body site) | Compendium (world region) | curatedMetagenomicData (body site) |
|---|---|---|---|
| Rank encoding | worse in all 3 models | worse for the autoencoders | worse |
| Masking, M0 / M2 | no clear effect (−0.004 / −0.002) | helps (+0.017 / +0.008) | helps (+0.009 / +0.008) |
| Per-study 3 SD outlier filter | no clear effect (+0.003) | no clear effect (−0.003, fixed folds) | no clear effect (+0.003) |

Masking raises the study control in every arm (+0.001 to +0.034), so it keeps more information
rather than removing study signal. The masked autoencoders are still not above raw genus on PRIME.

## 6. Autoencoder latent size on the Compendium

World region, 10 folds by project, mean of 5 seeds, paired against latent 32.

| model | latent 8 | latent 16 | latent 32 | latent 64 |
|---|---|---|---|---|
| M0, LOPO | **0.286** | 0.283 | 0.251 | 0.224 |
| M0, study control | **0.438** | 0.535 | 0.565 | 0.576 |
| M2, LOPO | **0.250** | 0.250 | 0.235 | 0.216 |
| M2, study control | **0.340** | 0.443 | 0.508 | 0.545 |

- Latent 8 and 16 both **help** (LOPO higher in 5 of 5 seeds, +0.015 to +0.035). Latent 64 is
  **worse** (−0.020 to −0.028, 0 of 5 higher). Raw genus is at 0.245.
- **Same direction as PRIME,** where M2 was 0.638 at 16, 0.623 at 32 and 0.614 at 64. But the peak
  is not at 16 on the Compendium: 8 ties with it on LOPO (+0.003 for M0, +0.0005 for M2). PRIME
  never tested 8.
- **The study control falls as the latent shrinks.** At latent 8 it falls by 0.13 (M0) and 0.17
  (M2) while LOPO rises, which is the pattern we look for. A caveat: a smaller latent holds less of
  everything, and the country fingerprint does not fall with it for M0.

**Follow-up on PRIME (M2, 5 seeds, body site):**

| M2 latent | LOPO | study control | verdict against 32 |
|---|---|---|---|
| 8 | 0.6245 | **0.8077** | helps (study control: −0.039, 5 of 5 seeds) |
| 16 | **0.6312** | 0.8435 | helps (LOPO: +0.008, 4 of 5 seeds) |
| 32 | 0.6231 | 0.8466 | baseline |

- With 5 seeds, latent 16 is at 0.631, not the 0.638 that 3 seeds gave.
- Latent 8 ties with 16 on LOPO, as on the Compendium. It keeps LOPO at the raw-genus level (0.6256)
  and lowers the study control in every seed (raw genus: 0.896), but it does not raise accuracy.

## 7. Per-class metrics on the Compendium and curatedMetagenomicData

A, M0 and M2 (latent 32), 5 seeds, rerun with the predictions kept. All 30 runs reproduce the saved
numbers exactly.

**curatedMetagenomicData** (body site, 89 held-out studies):

| class (studies) | recall A | recall M0 | recall M2 |
|---|---|---|---|
| stool (83) | 0.999 | 0.999 | 0.999 |
| oral cavity (8) | 0.905 | 0.893 | 0.902 |
| skin (6) | **0.912** | 0.875 | 0.858 |
| balanced accuracy | **0.939** | 0.922 | 0.920 |

- Every error goes to stool. The autoencoders lose skin samples to stool: 7.9% (A) → 11.8% (M0) and
  13.4% (M2). M2 − A on skin recall is −0.054 in all 5 seeds.

**Compendium** (world region, 263 scored projects; chance 0.143):

| region (projects) | recall A | recall M0 | recall M2 |
|---|---|---|---|
| Europe and Northern America (178) | 0.994 | 0.990 | 0.991 |
| Eastern and South-Eastern Asia (46) | 0.065 | 0.086 | 0.080 |
| Sub-Saharan Africa (18) | 0.374 | 0.357 | 0.310 |
| Central and Southern Asia (11) | 0.282 | 0.322 | 0.264 |
| Australia/New Zealand (10), Northern Africa and Western Asia (6), Latin America (8) | 0 | ≤ 0.003 | ≤ 0.001 |
| balanced accuracy | 0.245 | **0.251** | 0.235 |

- Almost every error goes to Europe and Northern America, and three regions stay at or near zero recall under every model.
- M0 finds more of the two Asian regions, but with lower precision (−0.054 and −0.060, all 5 seeds):
  it trades errors, as on PRIME. 42 of 56 Asian projects improve, but 90 European/North American
  projects get slightly worse, so more projects lose (110) than gain (73).
- **The common pattern across the three databases is that the majority class absorbs the minority
  classes:** LowerAirway → Oral/Gut on PRIME, oral/skin → stool on curated, every region → Europe on
  the Compendium. None of the autoencoders fixes it.

**Follow-up: M0 at latent 8 on the Compendium** (the best latent size, section 6; 5 seeds, exact
reproduction):

| region | recall A → M0 (32) → M0 (8) | precision A → M0 (32) → M0 (8) |
|---|---|---|
| Europe and Northern America | 0.994 → 0.990 → 0.964 | 0.704 → 0.708 → 0.738 |
| Eastern and South-Eastern Asia | 0.065 → 0.086 → **0.182** | 0.779 → 0.720 → **0.542** |
| Sub-Saharan Africa | 0.374 → 0.357 → **0.435** | 0.723 → 0.708 → **0.671** |
| Central and Southern Asia | 0.282 → 0.322 → **0.401** | 0.724 → 0.670 → **0.533** |
| the other three regions | ≤ 0.015 at every size | |

- Latent 8 sends fewer samples to Europe: it finds more of the Asian and African samples, but names
  those regions with lower precision. By the rule fixed before running, it is still a trade in
  every region, not a reduction of errors.
- For M0 the trade is favourable: more samples are right in total (micro-F1 +0.008 against A, 5 of
  5 seeds). The pooled balanced accuracy rises by +0.041 [+0.025, +0.060]. Most projects still get
  slightly worse (159 against 80), because 151 of the 173 European projects lose a little.
- For M2 at latent 8 the trade is not favourable: micro-F1 falls (−0.011, 0 of 5).

## 8. Decisions for Prof. Rosen

1. **LowerAirway:**
   - keep it and report it as unsolved;
   - merge sputum into Oral;
   - or report 5 classes.
2. **Nasal:** what are the American Gut "Nasopharynx" samples? They may be nostril swabs, which
   would explain a skin-like profile. This needs the original metadata (Qiita 10317).
3. **The 0.01% cutoff:** both definitions are now tested. Was one of them the intended one? By genus
   it adds nothing over prev20. By entry it is the only filter that lowers the study control, but
   with no clear gain on LOPO.
4. **Reporting the 4-class balanced accuracy** next to the 6-class one.

## 9. Planned

- Masking with the loss on the hidden genera only (closer to the paper).
- The autoencoders on the prev20 genera.
