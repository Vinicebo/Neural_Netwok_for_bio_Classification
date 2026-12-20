# Cross-study body-site classifier: results of rounds 4 and 5

*Rosen lab · PRIME 16S · body-site project*

What the analyses requested at the 22/09 and 06/10 meetings found: sensitivity tests, error
bars, protocol effects, grouped importance, descriptive questions about specific phyla, and the
study-conditioned autoencoder with seeds and Optuna.

- **Author:** Vinícius da Luz
- **Compiled:** 12 Oct 2026
- **Data:** PRIME, SILVA 138, raw read counts
- **Default design:** 96 studies · 47,382 samples · 6 body sites

Figure paths are relative to `bodysite_xproject/`.

---

## How to read the numbers

Every score comes from the same random forest (200 trees, balanced class weights, raw counts,
seed 42 unless seeds are stated) and the same validation code (`validate.py`, unchanged in both
rounds). Four numbers recur:

| Score | What it is | Scale |
|---|---|---|
| **LOPO** | Leave one study out: train on all other studies, predict the body site of the held-out one. The honest score. | balanced accuracy · chance 1/6 = 0.167 |
| **Mixed 5-fold** | Random folds that keep part of every study in training. An upper bound: it can use the study fingerprint. | balanced accuracy |
| **Gap** | Mixed minus LOPO. How much of the mixed score depends on having seen the study. | lower is better |
| **Study control** | Predict which study a sample came from (87 studies with ≥ 40 samples). Measures the study fingerprint. | accuracy · chance 1/87 = 0.011 · lower is better |

**Condition B** (the "ablation") is the same pipeline with the uninterpretable `;__` columns
deleted (4 at phylum, 567 at genus). **Seed noise**: with seeds 0–4 the LOPO standard deviation
is about 0.002 at both ranks, so single-seed LOPO differences below ~0.004 mean nothing.

![The three validation schemes](outputs/round3/fig_methods_validation.png)

*The three validation schemes (from round 3, for reference). Blue = training samples,
vermillion = test samples, bar length = study size.*

---

## Main findings

- **[robust] The study-conditioned autoencoder (M2) removes study signal without costing
  LOPO.** Study control −0.050 ± 0.001 against raw genus, the same in all 5 seeds (about 50
  times the seed noise); LOPO −0.0025 ± 0.004 (p = 0.22). It still does not raise LOPO, and
  ablation B keeps a 0.006 higher LOPO.
- **[robust] Deleting the `;__` columns (B) reliably lowers the study fingerprint** (study
  control −3.4 points at phylum, −2.5 at genus; gap −2.7 / −1.7), and the genus macro-F1 rises
  1.7 points. Its LOPO gain is small (+0.003) and about the size of the seed noise.
- **[within noise] Removing low-quality studies barely changes anything.** Without the 6
  low-quality studies, or with the proposed 70% unassigned filter (2 or 3 studies), LOPO moves
  by +0.003 to +0.005 and the study control does not move. They are too few to explain the
  study effect.
- **[within noise] Tuning the autoencoder does not beat the default.** Optuna, run without ever
  seeing the LOPO it is judged on, found configurations that remove more study signal (control
  0.806 vs 0.877), but each one costs LOPO. Removing study signal also removes body-site signal:
  the confound again.
- **[descriptive] Abundance by protocol:** no Kruskal–Wallis test of the four main phyla against
  variable region or instrument survives correction. Region and lab are confounded, so this
  cannot rule a protocol effect in or out.
- **[descriptive] Lachnospiraceae is redundant, not irrelevant:** its genera score zero one by
  one, but the family as a block is the most important body-site group (5.7 points). The
  *Prevotella* clades are truly irrelevant for body site.
- **[descriptive] Specific phyla.** Firmicutes is abundant at every body site, not only because
  of gut samples. Patescibacteria is an oral phylum. About 30% of the variation of
  Actinobacteriota is body site (η² = 0.30). The Eukaryota reads look like host 18S picked up by
  the V4 primers, not mitochondria.
- **[decision] Open for the professor:** whether to filter low-quality studies (cutoff,
  definition, zero Firmicutes); how to continue with M2 (smaller latent, count likelihood,
  strict per-fold check). See the last section.

### Contents

**Round 4 · 06/10 meeting**

1. [Rerun check](#task-0--round-3-rerun-in-this-repository)
2. [Without the 6 low-quality studies](#task-1--without-the-6-low-quality-studies)
3. [Error bars for ablation A vs B](#task-2--error-bars-for-ablation-a-vs-b)
4. [Phyla vs sequencing protocol](#task-3--are-proteobacteria-and-firmicutes-protocol-artifacts)
5. [Grouped importance at genus](#task-4--grouped-family-level-importance-at-genus)
6. [First autoencoder test](#task-5--is-deep-learning-denoising-viable-here-first-test)
7. [Figures requested at the meeting](#figures-requested-at-the-meeting)

**Round 5 · requests of 06/10**

1. [Test: 70% unassigned filter](#task-1--test-exclude-studies-with-more-than-70-unassigned-reads)
2. [Studies with gut samples](#task-2--studies-with-gut-samples-and-stool-only-studies)
3. [Patescibacteria](#task-3--which-studies-have-a-lot-of-patescibacteria)
4. [Variance across projects](#task-4--variance-of-the-mean-relative-abundance-across-projects)
5. [Eukaryota and fungi](#task-8--eukaryota-and-fungi-where-do-they-come-from)
6. [Autoencoder implementation](#task-7--autoencoder-implementation)
7. [M2 with seeds and variants](#task-5--the-study-conditioned-decoder-with-seeds-and-variants)
8. [Optuna search](#task-6--hyperparameter-search-with-optuna)
9. [Questions for the professor](#questions-for-the-professor)

---

## Round 4

Sensitivity analyses, error bars, protocol effects, grouped importance and a first
deep-learning test. Nothing in the main pipeline changed; every script is in `experiments/` and
writes to its own folder.

### Task 0 — Round 3 rerun in this repository

All round-3 scripts were rerun here and compared with the files produced outside the
repository: every CSV and JSON is numerically identical, and the workbook recalculated in Excel
with 0 formula errors. One data incident was caught: the genus table had been replaced by a
34-line partial copy (a OneDrive sync conflict). It was re-downloaded from Zenodo and matches
the published MD5, so no earlier genus result is affected; genus scripts now refuse to run on
fewer than 50,000 samples.

### Task 1 — Without the 6 low-quality studies

The 6 studies flagged as low quality (more than 40% of reads not assigned to a phylum, or zero
Firmicutes) hold 699 samples, 1.5% of the data. Removing them keeps every body site above 5
studies. Condition a′ trains on everything but only scores the 86 remaining studies, which
separates "not scoring them" from "not training on them".

| Rank · condition | Studies | LOPO | Mixed | Gap | Study control |
|---|---|---|---|---|---|
| Phylum · a: all studies | 96 | 0.497 | 0.685 | 0.188 | 0.821 |
| Phylum · a′: train on all, score the 86 good | 96 | 0.501 | — | — | — |
| Phylum · b: without the 6 | 90 | 0.500 | 0.673 | 0.173 | 0.820 |
| Phylum · b + B: without the 6 and without `;__` | 90 | 0.505 | 0.656 | 0.150 | 0.802 |
| Phylum · reference B, all studies | 96 | 0.503 | 0.660 | 0.158 | 0.787 |
| Genus · a: all studies | 96 | 0.623 | 0.807 | 0.184 | 0.896 |
| Genus · a′: train on all, score the 86 good | 96 | 0.628 | — | — | — |
| Genus · b: without the 6 | 90 | 0.631 | 0.806 | 0.174 | 0.898 |
| Genus · b + B | 90 | 0.634 | 0.803 | 0.169 | 0.892 |
| Genus · reference B, all studies | 96 | 0.629 | 0.796 | 0.167 | 0.870 |

*Source: `outputs_lowq/summary.csv` (`experiments/exclude_low_quality.py`)*

- Most of the small LOPO gain comes from no longer scoring studies the model gets wrong
  (a → a′: +0.004 phylum, +0.005 genus), not from a cleaner model (a′ → b: −0.001 / +0.003).
- The study control does not move (0.821 → 0.820; 0.896 → 0.898), and the gap falls about half
  as much as with B. At 1.5% of the samples, these studies are too few to explain the study
  effect.

### Task 2 — Error bars for ablation A vs B

A (all features) and B (no `;__` columns) rerun with seeds 0–4. The same seed is used for A and
B, so B − A is a paired difference. At genus, round 4 ran 3 seeds; round 5 added seeds 3 and 4,
so the genus columns below have 5 seeds.

| Metric (B − A, paired) | Phylum, 5 seeds | B better | Paired t p | Genus, 5 seeds | B better | Paired t p |
|---|---|---|---|---|---|---|
| LOPO balanced accuracy | +0.003 ± 0.002 | 4/5 | 0.03 | +0.003 ± 0.002 | 5/5 | 0.03 |
| LOPO macro-F1 | +0.001 ± 0.002 | 3/5 | 0.67 | +0.017 ± 0.003 | 5/5 | < 0.001 |
| Gap | −0.027 ± 0.002 | 5/5 | < 0.001 | −0.017 ± 0.004 | 5/5 | < 0.001 |
| Study control | −0.034 ± 0.001 | 5/5 | < 0.001 | −0.025 ± 0.001 | 5/5 | < 0.001 |

*Source: `outputs_seeds/ablation_seeds_summary.csv` (phylum),
`outputs_seeds_round5/ablation_seeds_summary.csv` (genus, 5 seeds); `experiments/ablation_seeds.py`*

- **B reliably removes study signal**: the drops in gap and study control are several times the
  seed spread and go the same way for every seed.
- **The LOPO gain is real in direction but tiny**: +0.003, the size of one seed SD. The +0.006
  published from the single seed-42 run was a favourable draw. "B improves LOPO" should read
  "B does not hurt LOPO".
- At genus, macro-F1 rises 1.7 points in every seed: the gain sits in the small classes.

### Task 3 — Are Proteobacteria and Firmicutes protocol artifacts?

Kruskal–Wallis tests of the per-(study, body site) mean abundance of Firmicutes,
Proteobacteria, Bacteroidota and Actinobacteriota against variable region and against
instrument, within Gut and within Oral (16 tests; low-quality studies excluded; only levels with
≥ 3 studies, which leaves V3-V4 vs V4).

- **No test survives correction.** Two are nominally significant, both in Gut by region:
  Proteobacteria (median 12.3% in V3-V4 vs 4.9% in V4, p = 0.027, BH q = 0.27) and
  Actinobacteriota (6.6% vs 3.9%, p = 0.034, q = 0.27). Instrument shows nothing (all
  p > 0.07).
- **Spread and study importance:** across the 87 study-control studies, the range of a phylum's
  per-study mean correlates with its study permutation importance (Spearman ρ = 0.69), but mean
  abundance does just as well (ρ = 0.70), and controlling for it the partial correlation is
  ρ = −0.11 (p = 0.21). Firmicutes has the second-widest range (0.81, after Proteobacteria
  0.90) and is importance rank 1, but range adds nothing beyond abundance.
- Each study uses one region and one lab, so region and lab are confounded: an association would
  not show that the region causes it.

*Source: `outputs/phylum_vs_protocol.csv`, `outputs/phylum_spread_summary.json`
(`experiments/phylum_vs_protocol.py`)*

![Relative abundance per study by variable region](outputs/round3/fig_phylum_vs_region.png)

*Relative abundance per study by variable region, in Gut (top) and Oral (bottom). One dot is one
study within one body site; the bar is the median. Every BH-corrected q is ≥ 0.27.*

### Task 4 — Grouped (family-level) importance at genus

The professor asked whether the genera flagged as "spurious" (study-informative, body-site
useless) are irrelevant or only redundant. Each family's genera were shuffled together, as a
block, in the same models used for the single-genus importances.

| Group (genera) | Body-site block | Sum of members | Reading | Study block |
|---|---|---|---|---|
| All *Prevotella* clades (10) | 0.0005 ± 0.0007 | 0.0002 | irrelevant | 0.010 |
| Prevotellaceae (14) | 0.0025 ± 0.0014 | 0.0022 | additive, small | 0.019 |
| **Lachnospiraceae (93)** | **0.0572 ± 0.0018** | **−0.0061** | **redundant** | **0.096** |
| Tannerellaceae (7) | 0.000 | −0.0006 | irrelevant | 0.005 |
| Campylobacteraceae (1) | 0.000 | −0.0004 | irrelevant | 0.005 |
| Fusobacteriaceae (6) | −0.0006 | −0.0007 | irrelevant | 0.004 |

*Source: `outputs_genus/grouped_importance.csv` (`experiments/grouped_importance.py`)*

- **Lachnospiraceae:** its genera are individually zero, yet the family is the single most
  important body-site block (shuffling it costs 5.7 accuracy points). *Blautia*, *Coprococcus*,
  *Fusicatenibacter* and *Anaerostipes* are redundant, not irrelevant. Family XI,
  Ruminococcaceae and Oscillospiraceae show the same pattern.
- **The *Prevotella* study markers are truly uninformative for body site**, as are
  *Parabacteroides*, *Campylobacter* and *Fusobacterium*.
- For study identification, a family block is close to the sum of its genera: the study
  fingerprint is spread over individual genera, while body-site signal is shared within
  families.

### Task 5 — Is deep-learning denoising viable here? (first test)

Three autoencoders pre-trained on all 52,826 PRIME genus profiles without body-site labels, one
seed, 32-dimensional latent, evaluated with the same LOPO, mixed and study control. The
criterion was fixed in advance: lower the study control below raw genus (0.896) and keep
LOPO ≥ 0.623.

| Representation | LOPO | Gap | Study control |
|---|---|---|---|
| Raw genus (4,593 genera) | 0.623 | 0.184 | 0.896 |
| Ablation B (no `;__`) | 0.629 | 0.167 | 0.870 |
| M0 plain autoencoder | 0.628 | 0.184 | 0.878 |
| M1 study adversary, λ = 0.3 / 1 | 0.431 / 0.429 | 0.045 / 0.051 | 0.615 / 0.617 |
| **M2 study-conditioned decoder** | **0.622** | **0.166** | **0.845** |

*Source: `outputs_dl/dl_results.csv` (`experiments/dl_denoise_prototype.py`)*

The adversary erases the body site together with the study (65 of the 96 studies sample a single
site). The study-conditioned decoder was the one promising variant: −5.1 points of study control
with LOPO unchanged. Round 5 tested it with seeds. About 4.5 minutes per model on the CPU, so
compute is not the limit; data is (≈53 k samples).

### Figures requested at the meeting

Figure 2 now shows Bacteroidetes in place of Patescibacteria; the body-site version (2b) and the
ablation figure (3b) were redrawn in the same academic style. The "~3×" claim was removed from
the rank figure, whose labels now show only absolute changes.

![Figure 2: abundance per study, single-site vs multi-site studies](outputs/figures/fig2_confound_body_sites.png)

*Figure 2: abundance per study, single-site vs multi-site studies (Bacteroidetes in place of
Patescibacteria). No difference for any of the three phyla (Bacteroidota ρ = −0.09, p = 0.39;
Mann–Whitney p = 0.34). Orange = zero-Firmicutes studies.*

![Figure 2b: the same phyla, one dot per study within one body site](outputs/round3/fig2b_abundance_by_body_site.png)

*Figure 2b: the same phyla, one dot per study within one body site. Body site explains
η² = 0.13 (Firmicutes), 0.14 (Proteobacteria) and 0.32 (Bacteroidota) of the variation among
these means; the rest is study-to-study variation within a site.*

![Figure 3b: what each ablation removes and what it does to the scores](outputs/round3/fig3b_ablation_feature_sets.png)

*Figure 3b: what each ablation removes and what it does to the scores (phylum, conditions A–D).
The footnote carries the seed result of Task 2.*

![Figure 5b: scores by taxonomic rank](outputs/round3/fig5b_scores_by_rank.png)

*Figure 5b: scores by taxonomic rank. Finer ranks raise LOPO (0.497 → 0.623 from phylum to
genus) and the study control together.*

---

## Round 5

The pipeline default is unchanged. The 70% unassigned filter is a test we propose, not a
decision, so it stays off in `config.yaml`; every descriptive table uses the 96 modelled studies
and marks the studies the filter would remove.

### Task 1 — Test: exclude studies with more than 70% unassigned reads

New options in `config.yaml` (`max_unassigned_fraction`, default off; `unassigned_definition`)
drop whole studies before the body-site filter, using the share of all the study's reads that
is unassigned. Two definitions: **no_domain** (completely unassigned) and **no_phylum** (also
reads whose taxonomy stops at the domain). With the filter off, `main.py` reproduces the
published numbers exactly.

- **no_domain > 70%** removes CHDH-CN-2024 (77.0%) and SABS-KR-2023 (75.8%): 94 studies,
  47,100 samples.
- **no_phylum > 70%** also removes CFCOP-DE-2024 (89.2%): 93 studies, 47,036 samples.
- LowerAirway drops from 9 to 8 or 7 studies; no body site falls below 5. CORE-US-2025 and
  CFNS-DE-2025 stay under both definitions, although they have zero Firmicutes.

| Rank · filter · condition | Studies | LOPO | Mixed | Gap | Study control |
|---|---|---|---|---|---|
| Phylum · none · A | 96 | 0.497 | 0.685 | 0.188 | 0.821 |
| Phylum · no_domain · A | 94 | 0.501 | 0.684 | 0.183 | 0.822 |
| Phylum · no_phylum · A | 93 | 0.500 | 0.673 | 0.174 | 0.821 |
| Phylum · none · B | 96 | 0.503 | 0.660 | 0.158 | 0.787 |
| Phylum · no_domain · B | 94 | 0.500 | 0.661 | 0.161 | 0.792 |
| Phylum · no_phylum · B | 93 | 0.502 | 0.660 | 0.157 | 0.802 |
| Genus · none · A | 96 | 0.623 | 0.807 | 0.184 | 0.896 |
| Genus · no_domain · A | 94 | 0.627 | 0.809 | 0.182 | 0.897 |
| Genus · no_phylum · A | 93 | 0.627 | 0.803 | 0.176 | 0.897 |
| Genus · none · B | 96 | 0.629 | 0.796 | 0.167 | 0.870 |
| Genus · no_domain · B | 94 | 0.630 | 0.796 | 0.167 | 0.878 |
| Genus · no_phylum · B | 93 | 0.631 | 0.802 | 0.171 | 0.890 |

*Source: `outputs_filter70/summary.csv`, `outputs_filter70/design.json`
(`experiments/unassigned_filter_test.py`); seed 42*

- **The filter barely moves anything.** LOPO rises 0.003–0.004 (phylum) and 0.004–0.005
  (genus), the size of the seed spread; part of it is just not scoring the removed studies. The
  study control does not change.
- **The filter and ablation B overlap:** with the filter on, B lowers the genus study control
  less (−0.025 without the filter, −0.019 with no_domain, −0.007 with no_phylum). The unassigned
  columns B deletes were largely what made these studies recognisable.
- Its case is data quality, not accuracy. Whether to apply it is the professor's call (see the
  last section).

### Task 2 — Studies with gut samples, and stool-only studies

The gut samples split by PRIME's raw `Body_Site` term into feces (31,345, including 20
meconium), stomach (366), intestinal tissue (415: rectum, colon, ileum, cecum) and 16 bile-duct
swabs that the harmonizer maps to Gut. Feces are 97.5% of the 32,142 gut samples. The hand count
reproduces exactly:

| Count (96 studies) | Expected | Obtained |
|---|---|---|
| Studies with any Firmicutes read | 92 | 92 |
| … of which with gut samples | 48 | 48 (39 stool only, 9 with gut tissue) |
| … with stool | 40 | 40 |
| … with stomach (samples) | 4 (366) | 4 (366) |
| Feces share of gut samples | ~98% | 97.5% |

*Source: `outputs/gut_studies.csv`, `outputs/gut_studies_summary.json` (`experiments/gut_studies.py`)*

> **"Most projects have a gut sample, which explains why Firmicutes is so prevalent"**
>
> The data do not support the explanation. **44 of the 92 studies with Firmicutes have no gut
> sample**, and in them Firmicutes is still a major phylum: median per-study mean 37.4%, 41 of
> 44 above 10%. By site (studies without gut samples): Urogenital 48.7%, Nasal 43.7%, Skin
> 39.6%, Oral 37.0%, LowerAirway 27.2%, against 48.8% in gut. Firmicutes is abundant everywhere
> through different genera: *Streptococcus* in the mouth (median 18.3%), *Staphylococcus* on
> skin (18.5%), *Lactobacillus* in the urogenital tract (12.0%).

### Task 3 — Which studies have a lot of Patescibacteria?

- **It is an oral phylum.** 14 of the 15 studies with the highest mean have oral samples; the
  exception is COPDE-CN-2024 (lower airway, 1.10%). The top values: SSSS-FI-2024 3.74%,
  SMVS-CN-2024 3.06%, NOBE-CN-2024 2.39% (oral samples).
- Median of the study means: Oral 0.75% (13 of 35 studies above 1%), LowerAirway 0.17%, every
  other site ≤ 0.03%. 78.9% of all Patescibacteria reads come from oral samples.
- Body site explains η² = 0.41 of its variation among (study, body site) means. Within the mouth
  the spread is still large (0 to 3.7%), and the top oral studies use different regions (V4,
  V3-V4, V1-V2).

*Source: `outputs/patescibacteria_by_study.csv`, `outputs/patescibacteria_summary.json`
(`experiments/patescibacteria_by_study.py`)*

![Patescibacteria per study, by body site](outputs/round5/fig_patescibacteria.png)

*Patescibacteria per study, by body site. One dot is one study within one body site (≥ 5
samples); crosses mark low-quality studies; the six highest values are labelled.*

### Task 4 — Variance of the mean relative abundance across projects

**Check.** The workbook tab "Variance by project" was rebuilt and recalculated in Excel: 0
formula errors in 3,047 formulas, and every expected value reproduces. "Projects where present"
equals the TF-IDF table's count for all 134 phyla.

| Phylum | Variance | SD | Mean of project means | CV | Projects present | η² body site |
|---|---|---|---|---|---|---|
| Firmicutes | 0.0379 | 19.5% | 42.9% | 0.45 | 92 | 0.12 |
| Proteobacteria | 0.0279 | 16.7% | 19.9% | 0.84 | 96 | 0.09 |
| Unassigned (no domain) | 0.0246 | 15.7% | 4.5% | 3.46 | 73 | 0.08 |
| Bacteroidota | 0.0144 | 12.0% | 15.3% | 0.78 | 92 | 0.27 |
| **Actinobacteriota** | **0.0084** | **9.2%** | **11.3%** | **0.82** | **92** | **0.30** |
| Fusobacteriota | 0.0009 | 3.0% | 2.2% | 1.36 | 92 | 0.46 |

*Source: `outputs/round3/phyla_rankings_and_study_quality.xlsx`, `outputs/variance_by_taxon.csv`
(`experiments/variance_by_taxon.py`)*

- **The tab now has** the coefficient of variation (SD / mean), the range and the rank by
  variance and by CV as formulas, plus η² of body site. The variance grows with abundance, so the
  CV is the fairer comparison: among the five highest-variance phyla, Unassigned has by far the
  largest CV (3.46: near zero in most projects, very high in a few). Rare phyla seen in a handful
  of projects have even larger CVs, with η² ≤ 0.10: project-specific, not body site.
- **Actinobacteriota (her hypothesis): partly confirmed.** Body site explains η² = 0.30 of its
  variation, the highest of the five abundant phyla with every study, in the expected direction
  (median 24.1% in skin vs 4.9% in gut). The other 70% is variation between projects within the
  same site.
- Firmicutes, Proteobacteria and Unassigned vary mostly between projects within a site
  (η² 0.08–0.14). η² decomposes the variation among (study, body site) means; it reproduces the
  round-3 values exactly (0.1273 / 0.1400 / 0.3244 without low-quality studies).
- The round-4 protocol table uses only the 87 study-control projects, so its SDs differ slightly
  (Firmicutes 19.2% vs 19.5%).

![Variation across projects against mean abundance](outputs/round5/fig_variance_by_taxon.png)

*Variation across projects against mean abundance, coloured by η² of body site. Left: phyla with
mean ≥ 0.01%. Right: the 50 most abundant genera, where body-site genera (*Lactobacillus*,
*Staphylococcus*, *Bacteroides*, *Streptococcus*) separate from project-specific ones
(*Lysobacter*, up to 89% in one project; the mitochondria column).*

### Task 8 — Eukaryota and fungi: where do they come from?

In SILVA 138 mitochondria are classified inside Bacteria (Rickettsiales, family Mitochondria)
and chloroplasts inside Cyanobacteria, so mitochondrial 16S cannot be what is labelled
Eukaryota. The two also follow opposite variable regions:

| Region (share of all reads) | Studies | Samples | All Eukaryota | Eukaryota, no phylum | Mitochondria | Chloroplast |
|---|---|---|---|---|---|---|
| V4 | 24 | 36,280 | 1.23% | 1.20% | 0.09% | 0.20% |
| V3-V4 | 50 | 6,402 | 0.80% | 0.47% | 1.77% | 0.23% |
| V4-V5 | 4 | 809 | 0.016% | 0.001% | 0.50% | 0.85% |
| V3-V5 | 2 | 330 | 0.05% | 0.001% | 0.01% | 0.05% |
| V1-V2 | 3 | 716 | 0.000% | 0.000% | 0.003% | 0.03% |
| Unknown | 13 | 2,845 | 0.03% | 0.03% | 2.61% | 0.28% |

*Source: `outputs/eukaryota_origin.csv`, `outputs/eukaryota_origin_summary.json`,
`outputs/fungi_by_study.csv` (`experiments/eukaryota_origin.py`)*

- Eukaryota peak in V4 and are absent in V1-V2, which fits 18S rRNA amplified off-target by the
  V4 primers. Mitochondria peak in V3-V4.
- Yet the two go together across studies (Spearman ρ = 0.54, p = 1 × 10⁻⁸) and are highest in
  host-rich, low-biomass sites (lower airway: Eukaryota 1.95%, mitochondria 2.16%). The simplest
  reading: both come from host DNA (host 18S labelled Eukaryota, host mitochondrial 16S labelled
  Mitochondria), in proportions set by the primers.
- 1.01% of all reads are eukaryotic; 92% of those have no phylum. Fungi are 0.019% of reads, in
  12 studies, mostly Basidiomycota; 96.7% of fungal reads come from the American Gut Project,
  and skin is where they are most often detected (32% of samples).
- Region and laboratory go together, and V4 is dominated by the American Gut Project (30,817 of
  36,280 samples), so a region effect cannot be separated from a study effect.

### Task 7 — Autoencoder implementation

> **No diffusion model is involved.** The automatic meeting summary called it a "diffusion
> autoencoder". What exists are three ordinary, deterministic autoencoders: no noise schedule,
> no denoising steps, no variational term. It is not scDifformer's method; "scVI-style" refers
> only to giving the decoder the batch (here, the study).

- **Input:** all 4,593 genera of every PRIME sample with counts (52,826 samples, 111 studies,
  all body sites), transformed to log1p(counts / depth × 10⁴), with no body-site label.
- **Architecture:** encoder 4,593 → 512 → 128 → 32 (ReLU, dropout 0.1); a 32-dimensional
  latent; mirrored decoder. About 4.85 million parameters. Loss: mean squared error of the
  reconstruction. Adam, learning rate 10⁻³, batch 512, 30 epochs.
- **M0** uses only the reconstruction loss. **M1** adds an adversary (32 → 128 → study) behind a
  gradient-reversal layer, so the encoder learns to hide the study. **M2** concatenates the study
  one-hot to the latent at the decoder input; the encoder never sees the study, so it can embed a
  study it has never seen.
- **Evaluation:** the latent of the 47,382 labelled samples goes into the same random forest and
  validation as everything else.
- **Caveats:** pre-training is transductive (it sees the counts and study ids of the held-out
  studies, never their labels); MSE on log abundances, not a count likelihood; removing study
  information also removes body-site information where the two are confounded.

![The three autoencoders](outputs/round5/fig_autoencoder_variants.png)

*The three autoencoders. Vermillion marks where the study label enters: the adversary's target
in M1, the decoder input in M2.*

### Task 5 — The study-conditioned decoder with seeds and variants

24 runs on the default data (about 17 minutes each). A seed sets both the network and the
evaluation folds, and raw genus (A) and ablation B were run with the same seeds 0–4, so every
comparison is paired.

| Representation | Seeds | LOPO | Macro-F1 | Mixed | Gap | Study control |
|---|---|---|---|---|---|---|
| Raw genus (A) | 5 | 0.626 ± 0.001 | 0.610 ± 0.002 | 0.808 ± 0.001 | 0.183 ± 0.002 | 0.896 ± 0.001 |
| Ablation B (no `;__`) | 5 | 0.629 ± 0.002 | 0.627 ± 0.002 | 0.795 ± 0.002 | 0.166 ± 0.003 | 0.871 ± 0.001 |
| M0 plain, latent 32 | 5 | 0.624 ± 0.005 | 0.625 ± 0.006 | 0.810 ± 0.005 | 0.186 ± 0.009 | 0.878 ± 0.001 |
| **M2, latent 32, 30 epochs** | **5** | **0.623 ± 0.004** | **0.626 ± 0.004** | **0.781 ± 0.002** | **0.158 ± 0.003** | **0.847 ± 0.001** |
| M2, latent 16 | 3 | 0.638 ± 0.009 | 0.640 ± 0.010 | 0.790 ± 0.006 | 0.153 ± 0.005 | 0.843 ± 0.005 |
| M2, latent 64 | 3 | 0.614 ± 0.006 | 0.619 ± 0.007 | 0.775 ± 0.001 | 0.161 ± 0.006 | 0.837 ± 0.003 |
| M2, 60 epochs | 3 | 0.621 ± 0.005 | 0.625 ± 0.006 | 0.776 ± 0.004 | 0.155 ± 0.009 | 0.835 ± 0.002 |
| M2, 100 epochs | 3 | 0.616 ± 0.006 | 0.624 ± 0.007 | 0.769 ± 0.003 | 0.153 ± 0.009 | 0.824 ± 0.002 |
| M1, λ = 0.03 with warm-up (unstable) | 1 | 0.625 | 0.613 | 0.707 | 0.083 | 0.751 |
| M1, site-conditional (unstable; not honest LOPO) | 1 | 0.625 | 0.618 | 0.722 | 0.098 | 0.743 |

| Paired by seed (M2, latent 32) | LOPO | Gap | Study control | Seeds M2 better (control) |
|---|---|---|---|---|
| M2 − M0 | −0.001 ± 0.007 (p = 0.79) | −0.028 ± 0.010 | −0.031 ± 0.001 | 5/5 |
| **M2 − raw genus (A)** | **−0.003 ± 0.004 (p = 0.22)** | **−0.025 ± 0.004** | **−0.050 ± 0.001** | **5/5** |
| M2 − ablation B | −0.006 ± 0.004 (p = 0.03) | −0.008 ± 0.004 | −0.024 ± 0.002 | 5/5 |

*Source: `outputs_dl/round5/dl_summary.csv`, `dl_paired_summary.csv`, `dl_training_log.csv`
(`experiments/dl_extended.py`); `outputs_seeds_round5/ablation_seeds.csv`*

- **The central question: is the ~5-point drop in the study control larger than the seed noise,
  and does LOPO hold?** Yes to both. The drop against raw genus is −0.050 ± 0.001 in all 5 seeds,
  about 50 times the seed SD; 3.1 points come from the conditioned decoder itself (M2 − M0).
  LOPO holds (−0.003, p = 0.22) and macro-F1 rises 0.016 in every seed.
- Against ablation B, M2 removes 2.4 more points of study control but its LOPO is 0.006 lower
  (B better in all 5 seeds).
- Longer training keeps lowering the study control (0.847 → 0.835 → 0.824 at 30 / 60 / 100
  epochs) with a slight loss of LOPO.
- **A smaller latent (16) gave the best LOPO of the round**, 0.638 ± 0.009, above raw genus in
  each of its 3 seeds. This is exploratory: picking 16 because it scored best on LOPO would be
  tuning on the test.
- The gentle adversary kept LOPO at 0.625 and cut the study control to 0.751, but its training is
  unstable (the adversary's loss swings to 100–600, against 4.7 at chance; reconstruction error
  4–5 times higher). One seed: a lead, not a result.

### Task 6 — Hyperparameter search with Optuna

To keep the LOPO honest, the 96 studies were split once (seed 42, stratified by dominant body
site) into **29 tuning studies** and **67 evaluation studies**. Each trial trained M2 on the
tuning studies only and scored it there with two objectives: body-site balanced accuracy
(GroupKFold by study, maximise) and study-identification accuracy (minimise). Sampler:
Gaussian-process Bayesian optimisation (`GPSampler`, multi-objective), 10 random start-up
trials, 36 trials in 27 minutes. Three Pareto points were then retrained and evaluated once, on
the evaluation studies only, next to the defaults.

![The search on the tuning studies](outputs/round5/fig_optuna_pareto.png)

*The search on the tuning studies. Marker shape = input transform. After the start-up trials the
search moved to relative-abundance inputs (squares), which lower study accuracy but never raise
body site; the best body-site point is a start-up trial with the default input.*

| Model (67 evaluation studies, seed 42) | Latent | Input | LOPO | Mixed | Gap | Study control |
|---|---|---|---|---|---|---|
| Raw genus | 4,593 | counts | 0.599 | 0.814 | 0.215 | 0.913 |
| M0, default | 32 | log1p | 0.599 | 0.813 | 0.215 | 0.901 |
| **M2, default** | **32** | **log1p** | **0.584** | **0.794** | **0.210** | **0.877** |
| Pareto: best body site (trial 0) | 22 | log1p | 0.578 | 0.738 | 0.160 | 0.847 |
| Pareto: lowest study accuracy (trial 14) | 20 | relative | 0.563 | 0.679 | 0.115 | 0.811 |
| Pareto: knee (trial 15) | 83 | relative | 0.554 | 0.673 | 0.118 | 0.806 |

*Source: `outputs_optuna/final_eval.csv`, `trials.csv`, `study_split.csv`, `run_info.json`
(`experiments/optuna_m2.py`)*

- **Every step down in the study control costs LOPO** (−0.006 to −0.030 against the default M2).
  None of the tuned configurations generalises body site better: the confound again. The tuning
  confirms the hand-picked M2 rather than improving on it.
- On these 67 studies with one seed, the default M2 is 0.015 below raw genus on LOPO; on all 96
  studies with 5 paired seeds the same difference was −0.003 and not significant. Scores here are
  lower overall because LOPO trains on 66 studies instead of 95.
- A second search with `BoTorchSampler` (same split, 36 trials) found the same two groups (log1p
  inputs: better body site, high study accuracy; relative inputs: the reverse) and a front of
  about the same size (hypervolume 0.047 vs 0.050). Only the GP search went to the final
  evaluation, so the evaluation studies were used once.
- Several guided trials sit at the edge of the search space (learning rate 3·10⁻³, dropout 0.3),
  so the space was probably too narrow on those two.

![The BoTorch search](outputs/round5/fig_optuna_pareto_botorch.png)

*The BoTorch search, same split and start-up trials. It explored the log1p input more and found
a slightly better body-site point on the tuning studies (0.532 vs 0.521).*

---

## Questions for the professor

- **Filter.** Apply an unassigned filter at all? If so, which cutoff and which definition:
  completely unassigned removes 2 studies, not assigned to a phylum removes 3. Should zero
  Firmicutes be a criterion too (it would also remove CORE-US-2025 and CFNS-DE-2025)? The test
  shows the choice does not change the benchmark; it is a data-quality decision.
- **M2.** Continue with the study-conditioned decoder? Candidate next steps: confirm the
  latent-16 result with more seeds and a pre-registered criterion; a count likelihood (negative
  binomial) instead of MSE; a strict check that retrains the encoder inside each LOPO fold; a
  stable adversarial loss.
- **Scope.** No GPU scaling and no disease variables yet, as agreed: both wait until the method
  is stable on body site.

---

All numbers come from the files named under each table, in `bodysite_xproject/`; the README's
"Round 4" and "Round 5" sections hold the full detail and the run commands. `validate.py` is
unchanged; the pipeline default is unchanged (no study filter).
