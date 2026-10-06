# Body-site classification across studies

> **Research goal:** a general method that removes inter-study noise from microbiome data, so
> that models trained on many studies generalize to new ones and can later be applied to
> disease classification. Body site is the test case: a good method lowers the
> study-identification score without lowering honest (LOPO) body-site accuracy. See the
> [repository README](../README.md#research-goal) for the full statement.

A cross-study body-site classifier for microbiome samples, used as a clean validation
target before tackling subtler phenotypes. Body site varies **within** a study, so
(unlike the earlier allergy label) it is not confounded with the study of origin, which
lets us honestly measure whether the model generalizes to studies it has never seen.

See [../plano_body_site_cross_project.md](../plano_body_site_cross_project.md) for the full spec.

## Data source

**Primary: the PRIME database** (<https://primedb.sjtu.edu.cn>) — 16S rRNA data with
uniform bioinformatic processing (SILVA 138.2 / Greengenes2 2024.09), curated metadata,
~53k samples across 111 studies. Reference:
[Nucleic Acids Research 2026](https://academic.oup.com/nar/article/54/D1/D255/8307359).

The key gain over the old source is the **real `BioProject` / study_id per sample**, which
replaces the accession-prefix proxy we previously had to infer. `ingest_prime.py` pulls:

- the bulk count table: `GET /api/v1/abundances/cache/silva/phylum/absolute` (CSV)
- sample metadata (`BioProject`, `Body_Site`, ...): `POST /api/v1/metadatas/sample`, batched
  1000 runs/call (there is no bulk-metadata cache endpoint)

Both are cached under `data/prime/` (~54 MB, gitignored), so repeat runs don't re-hit the API.
No authentication or rate limiting is enforced.

**Fallback:** `source: existing_phylum` still reads the older in-repo table, where `project`
is the coarse accession-prefix proxy from `harmonize.project_id`. Kept for comparison only.

## Counts, not relative abundance

Per the professor's decision, the default is **raw read counts** (`normalization: none`).
`relative` and `rarefy` (subsample to a common depth, needs `rarefy_depth`) are also wired
up; rarefaction is pending her answer on rarefy vs. raw counts.

## Method

1. `data.py` — load table (PRIME or fallback), drop zero-depth samples, apply the configured
   normalization, attach a harmonized body site (`harmonize.harmonize_site_column`, which
   also *reports* unmapped terms rather than silently dropping them) and the study id.
2. `validate.audit_design` — keep only body sites present in >= `min_projects_per_site`
   studies (so leave-one-project-out is meaningful).
3. Honest metric — **leave-one-project-out (LOPO)**: train on all studies but one, test
   on the held-out study; pool predictions for balanced accuracy / macro-F1.
4. Baselines — a mixed Stratified k-fold (upper bound, leaks study) and a
   "predict the study" control (shows the study fingerprint). The gap between LOPO and
   the mixed baseline quantifies how much the model leans on study signal.
5. `main.depth_by_project_report` — sequencing depth per study, since with raw counts a
   large depth spread across studies is a possible technical shortcut.

### Sample and study selection: why 111 studies become 96 (and then 92 / 87)

The number of studies is not chosen by hand. It follows from one filter on body site, plus two
minimum-size rules in the validation.

**Step 1, body-site filter (`validate.audit_design`, `min_projects_per_site: 5`).** A body site
is modelled only if it appears in at least 5 studies. LOPO needs this: if a site existed in
only 2 studies, holding one out would leave a single study to learn that site from, and the
test would say nothing about generalization. `Other` (strings the harmonizer could not map:
tumour tissue, "Non-human", "Unknown") is always excluded.

| body site | studies | kept? |
|---|---|---|
| Gut | 52 | yes |
| Oral | 35 | yes |
| Urogenital | 17 | yes |
| Skin | 14 | yes |
| Nasal | 11 | yes |
| LowerAirway | 9 | yes |
| Other | 16 | no (unmapped) |
| Blood | 4 | no |
| Milk | 3 | no |
| Eye | 2 | no |

Samples removed: Other 4,787, Blood 336, Milk 224, Eye 97 (5,444 in total).

**Consequence: 15 studies disappear entirely**, because all of their samples come from excluded
sites:

- 10 tissue studies (`Other`): liver cancer / HCC (5), breast cancer (2), pancreatic IPMN, head
  and neck cancer, paraganglioma, heart valves;
- 3 milk studies (including MILKM-RU-2024, the fifth zero-Firmicutes study);
- 1 eye study (conjunctiva) and 1 blood study.

Another 7 studies lose some samples (e.g. the American Gut "Non-human" blank controls) but stay.
Result: **111 studies / 52,826 samples → 96 studies / 47,382 samples.**

**Step 2, minimum sizes inside the validation** (all 96 studies are always used for training):

| score | rule | studies |
|---|---|---|
| LOPO | a study is held out as a test fold only if it has ≥ `min_test_samples` (25) samples, for a stable per-study score | 92 |
| study control | a study is a class only if it has ≥ 40 samples, so it appears in all 3 folds | 87 |
| mixed 5-fold | no study-level rule (stratified by body site) | 96 |

The 5,444 excluded samples are still usable where no body-site label is needed (e.g. the
unlabelled pre-training in `experiments/dl_denoise_prototype.py`, which uses all 52,826).
Lowering `min_projects_per_site` would bring Blood back (4 studies) but leave it with too few
studies for an honest LOPO.

## Usage

```bash
pip install -r requirements.txt
python main.py --config config.yaml
```

Outputs (in `outputs/`): `metrics.json`, `lopo_per_project.csv`, `project_by_site.csv`,
`depth_by_project.csv`, `lopo_confusion.png`.

## Results (full PRIME run, phylum, raw counts, 200 trees)

47,382 samples / 6 eligible body sites / 92 held-out studies. Chance = 0.167.
Runtime ~3 min with a warm cache (plus a one-off ~7 min metadata fetch).

| metric | value | (earlier env, sklearn 1.9.0) |
|---|---|---|
| **LOPO balanced acc (honest)** | **0.497** (2.98× chance) | 0.523 |
| LOPO macro-F1 | 0.491 | 0.490 |
| Mixed k-fold baseline | 0.685 | 0.746 |
| gap (baseline − LOPO) | 0.188 | 0.223 |
| study-fingerprint control | 0.821 (chance 0.011) | 0.733 |

Per-class LOPO F1: Gut 0.92, Oral 0.78, Skin 0.65, Urogenital 0.52,
**Nasal 0.08, LowerAirway 0.000**.

> ⚠️ **Environment caveat.** The right-hand column is the same pipeline on the same data
> under **sklearn 1.9.0 / numpy 2.4.6**; the venv was later rebuilt to **sklearn 1.6.0 /
> numpy 2.2.1** and every number moved — the study control most of all (0.733 → 0.821).
> Sample count, fold count and class set are identical, so this is a library-version
> effect, not a data change. Every other number in this README is from the current
> environment — the leakage and site-scheme experiments were re-run in it — except the
> original single-`Airway` F1 in the next section, which is marked. Old outputs are archived
> at `outputs/metrics_sklearn190_ARCHIVE.json` and `outputs_*_sklearn190_ARCHIVE/`.
> **Absolute values are not comparable across that boundary — only compare within one
> environment.**

### The airway does not separate — and that is biological

The original single `Airway` class scored F1 0.12 (5-class scheme, earlier environment; not
re-run), so it was split into Nasal / Throat / LowerAirway against PRIME's real vocabulary.
Splitting **did not** rescue it:

- **Throat** on its own scores F1 0.005, with **79% of its samples predicted Oral** (and 16%
  Gut). It is now folded into Oral (decided by the data), which lifts Oral F1 from 0.73 to
  0.78.
- **Nasal** stays at F1 0.08. Its largest destination is **Skin (40% of its samples)**, then
  Gut (31%) and Oral (18%); only 6% are called Nasal. The pull toward skin is real, not a
  labelling artifact, but nasal samples do not collapse onto any single site.
- **LowerAirway** (sputum/BALF/bronchus) is at F1 0.00 and splits between Oral (45%) and
  Gut (37%) — the Oral share is expected, since sputum transits the mouth. It clears the
  `min_projects_per_site` bar (9 studies) but carries no usable cross-study signal.

`experiments/site_scheme_test.py` compares three labelling schemes head-to-head. It rebuilds
the Throat class from the raw PRIME `Body_Site`, since `harmonize.py` now folds it into Oral,
and its 6-class row reproduces `main.py` exactly. The headline is that **how you carve the
classes barely changes the signal** — all three sit at essentially the same multiple of
chance:

| scheme | classes | LOPO balacc | ×chance | macro-F1 | worst class |
|---|---|---|---|---|---|
| Nasal/Throat/LowerAirway split | 7 | 0.423 | 2.96× | 0.413 | LowerAirway 0.000 |
| **Throat→Oral (current)** | **6** | **0.497** | **2.98×** | **0.491** | LowerAirway 0.000 |
| Throat→Oral, Nasal→Skin, Lower→Oral | 4 | 0.721 | 2.88× | 0.716 | Urogenital 0.522 |

Recarving classes redistributes the same ~3× chance rather than creating signal. The
4-class scheme is the only one with **no degenerate class** (every F1 ≥ 0.52); adopting it
is a call for the professor, since it means declaring nose≈skin and sputum≈oral at phylum
level.

## Feature importance / spurious taxa

Which phyla give away the **study of origin**? `experiments/study_feature_importance.py`
trains one RF to predict the study (87 studies with ≥40 samples — the same sampling as
`validate.project_control`) and one to predict body site, then extracts MDI (Gini) and
permutation importance on a held-out split for both. Ranking is by permutation importance,
which is the trustworthy one for correlated compositional features. Artifacts:
`outputs/study_feature_importance.csv`, `outputs/bodysite_feature_importance.csv`,
`outputs/spurious_taxa_candidates.csv`, `outputs/study_feature_importance_top20.png`.

The study model here scores 0.824 holdout accuracy (re-checked in the current environment),
in line with the 0.821 that `project_control` reports — same sampling, one 75/25 split
instead of 3-fold CV.

**Top spurious candidates** — high importance for study, low for body site:

| taxon | study/site ratio | prevalence | mean rel. abundance | reading |
|---|---|---|---|---|
| `p__Deferribacterota` | 2600× | 1.3% | 0.001% | environmental phylum, kit/reagent contaminant |
| `p__Zixibacteria` | 200× | 0.13% | ~0% | sediment phylum, not human-associated |
| `p__Caldatribacteriota` | 200× | 0.03% | ~0% | 12 samples total — pure noise |
| `p__Sumerlaeota` | 160× | 0.4% | ~0% | soil/sediment phylum |
| `p__Mucoromycota` | 40× | 0.9% | 0.003% | **a fungus** — off-target in a 16S bacterial assay |
| `p__Nitrospirota` | 20× | 1.3% | 0.001% | soil nitrite-oxidiser, classic "kitome" |
| `p__Vertebrata` | 9.4× | 1.9% | 0.002% | **host DNA** — extraction/primer artifact |
| `p__Armatimonadota` | 5.9× | 1.5% | 0.001% | soil/wastewater phylum, environmental |
| `p__Patescibacteria` | 5.4× | 22.9% | 0.14% | ultra-small CPR bacteria, detection depends on filtration |
| `d__Bacteria;__` | 5.3× | 63.4% | 0.31% | **unclassified at phylum level** — see below |
| `d__Eukaryota;__` | 3.9× | 12.3% | 0.78% | eukaryotic reads in a bacterial assay |

**The mechanism is study-exclusive detection, not rare biology.** `p__Vertebrata` is
detected in only **14 of 96 studies** but reaches 71% prevalence inside one of them;
`p__Mucoromycota` appears in **2 of 96 studies**. A taxon present in a couple of studies and
absent everywhere else is a near-perfect study fingerprint while carrying no biological
signal — exactly the shape of a batch effect.

**The unclassified bins are technical, and that is verifiable.** Mean relative abundance of
`d__Bacteria;__` tracks the sequenced variable region — 0.015% in V1-V2 vs 0.35% in V3-V4, a
~23× swing — and `d__Eukaryota;__` is essentially absent in V1-V2 (0.0000%) but at 0.93% in
V4, consistent with the well-known 18S cross-amplification of V4 primers. How many reads
fail to classify past domain is a function of variable region, read length and denoising
parameters: all study-level choices, none of them biology.

For contrast, the taxa that matter for **body site** are the abundant, prevalent ones —
`p__Desulfobacterota`, `p__Actinobacteriota`, `p__Proteobacteria`, `p__Bacteroidota`,
`p__Firmicutes` — which is reassuring: the body-site signal rests on real community
structure, not on the contaminant tail.

Nothing has been removed from the pipeline: this is diagnosis only. Whether to drop these
features or batch-correct them is a decision for the professor.

## Post-meeting round: confound, ablation, TF-IDF, taxonomic rank

Four questions from the meeting with Prof. Rosen, answered with numbers. Figures for every
result in this section: `python experiments/plot_post_meeting.py` → `outputs/figures/` (it
reads the saved CSV/JSON only; nothing is retrained).

### Vocabulary size by rank — is a foundation model even viable?

`experiments/vocab_size_by_rank.py` → `outputs/vocab_size_by_rank.csv`

| rank | taxa | ≥1% prevalence | % zeros | median non-zero taxa/sample | vs scDifformer (23,698 tokens) |
|---|---|---|---|---|---|
| phylum | 134 | 42 | 93.4% | **8** | 0.6% — 177× smaller |
| order | 836 | 188 | 96.6% | **27** | 3.5% — 28× smaller |
| genus | 4,593 | 759 | 98.0% | **88** | 19.4% — 5.2× smaller |

The vocabulary PRIME's API reports (`/taxa/silva/list`) matches the matrix at every rank
(134 / 836 / 4,593), so the table covers the full vocabulary, not a subset.

**Reading.** At phylum a sample carries a median of **8 non-zero taxa** — a context model
has essentially nothing to attend over, so the token-per-taxon direction is not viable
there, regardless of how many samples we have. Genus gives **88** tokens per sample with a
vocabulary within ~5× of the reference model, which is the only level where that direction
is worth discussing. Sparsity rises to 98%, which is normal for token-style data and not
disqualifying on its own.

### The study↔body-site confound does NOT explain the abundance extremes

`experiments/study_taxon_profile.py` → `outputs/study_taxon_profile.csv`, `..._summary.json`

**67.7% of studies (65/96) sample a single body site**, so the confound is real in the
design. But it does not drive the abundance of the three suspect phyla — no test is
significant:

| phylum | Spearman ρ (n_body_sites) | p | single-site mean | multi-site mean | Mann-Whitney p |
|---|---|---|---|---|---|
| Firmicutes | −0.046 | 0.655 | 0.4374 | 0.4104 | 0.675 |
| Proteobacteria | +0.126 | 0.221 | 0.1856 | 0.2279 | 0.294 |
| Patescibacteria | +0.051 | 0.625 | 0.0040 | 0.0028 | 0.715 |
| Bacteroidota (Bacteroidetes) | −0.088 | 0.392 | 0.1645 | 0.1303 | 0.341 |

At the professor's request, **figure 2** (`outputs/figures/fig2_confound_body_sites.png`,
from `experiments/plot_post_meeting.py`) now shows **Bacteroidota (Bacteroidetes) instead of
Patescibacteria**. The Patescibacteria row stays in the table and in the CSV/JSON, so the
earlier numbers remain reproducible.

- Bacteroidota shows the same picture: no association with the number of body sites.
- The four zero-Firmicutes studies also have zero Bacteroidota.

What separates the extremes is *which* body site, not *how many*. Every one of the 15 most
Firmicutes-rich studies includes Gut or Urogenital: 9 are Gut-only (0.65–0.80) and the top
two are Urogenital-only (0.81–0.82, consistent with Lactobacillus, a Firmicutes genus,
dominating vaginal samples). The poor end is mostly Oral and LowerAirway (8 of the bottom 15,
with Proteobacteria up to 0.64), followed by the four zero-Firmicutes studies. The single
highest Proteobacteria share (0.91) is a Skin|Urogenital study (`PRCAU-US-2024`).

The data-derived `suspect_zero_firmicutes` flag recovered 4 of the 5 zero-Firmicutes
studies she found. The fifth, `MILKM-RU-2024`, is 100% *Breast milk* → the `Milk` category,
which has only 3 studies and is dropped by `min_projects_per_site` — a legitimate absence,
not a flag failure.

### Ablation — deleting uninterpretable features helps, but only the unassigned ones

`experiments/ablation_unassigned.py` → `outputs_ablation/`. Raw counts shown; the relative
arm reproduces the same ordering, so the conclusion does **not** depend on renormalisation.

| condition | features | LOPO | Δ | gap | Δ | study ctrl | Δ |
|---|---|---|---|---|---|---|---|
| A baseline | 134 | 0.497 | — | 0.188 | — | 0.821 | — |
| **B −unassigned** | 130 | **0.503** | **+0.006** | **0.158** | **−0.031** | **0.787** | **−0.035** |
| C −(unassigned ∪ spurious) | 121 | 0.495 | −0.002 | 0.159 | −0.029 | 0.770 | −0.051 |
| D −spurious only | 125 | 0.490 | −0.007 | 0.192 | +0.004 | 0.809 | −0.012 |

Only **B** shows the wanted pattern: LOPO up while both the gap and the study control fall.

**The two families separate cleanly.** Condition D isolates the 9 rare "spurious" taxa
(Deferribacterota, Vertebrata, Mucoromycota, Nitrospirota…) and removing them makes things
*worse* — LOPO down, gap slightly up. They are **0.16% of all counts** (0.38% with
`d__Bacteria;__`, which sits in both sets): too rare to carry a batch effect, despite topping
the importance-ratio ranking. The technical signature lives in
the **4 unassigned bins** (`d__Archaea;__`, `d__Bacteria;__`, `d__Eukaryota;__`,
`Unassigned;__`), which are **2.98% of all counts**. The same holds at order level: there the
pattern catches 96 columns, but 3.0 of their 3.4 percentage points of reads are those same
four truly unclassified bins, so it is essentially the same intervention — and the result
replicates (LOPO +0.005, gap −0.018, ctrl −0.025). At genus the pattern catches a different
family of features; see the genus ablation below.

**For the denoising decision:** the simple fix does **not** close the gap — 0.158 of 0.188
remains, i.e. it removes roughly one sixth of the study effect. That is the motivation
argument for a learned method, but it also caps the prize: feature deletion buys little, so
a generative model has to deliver substantially more to be worth its cost.

### TF-IDF vs permutation importance — agreement, and an informative disagreement

`experiments/tfidf_study_features.py` → `outputs/tfidf_study_features.csv`,
`tfidf_vs_permutation.png`, `tfidf_top_per_study.csv`

**Spearman ρ = +0.604 (p = 1.05e-14, n=134).** Her intuition holds: a closed-form statistic
recovers most of the model-based ranking.

TF-IDF independently confirms the unassigned finding without training anything:
`Unassigned;__` ranks **#2** (tfidf_max 0.212), `d__Eukaryota;__` #5, and **`p__Cnidaria`
#6** — the very taxon she spotted in `SABS-KR-2023`.

The disagreements carry the new information:

- **TF-IDF sees, the model does not:** Halobacterota, Crenarchaeota, Methylomirabilota,
  Thermotogota, Fibrobacterota — archaeal/environmental phyla in 15–27 studies at ~0
  abundance. Contaminant candidates too rare for the RF to split on.
- **The model sees, TF-IDF cannot:** **Proteobacteria** (RF rank 2, TF-IDF rank 126) and
  `d__Bacteria;__`. Both are present in **all 96 studies** → IDF ≈ 0 → TF-IDF is
  structurally blind to them.

That last point refines her amplification-bias hypothesis: the study signal in
Proteobacteria (and Firmicutes, Patescibacteria) is about **how much**, not **whether** —
consistent with differential amplification efficiency across protocols rather than
contamination. Caveat: 14 phyla are never detected in the modelled samples and tie in both
rankings (TF-IDF rank 126, permutation rank 86). Six of them fill out the "model sees, TF-IDF
cannot" top 8 behind Proteobacteria and `d__Bacteria;__` — an artifact of tied ranks, not a
finding. The "TF-IDF sees" list contains none of them.

### Does finer resolution help body site, or just help identify the study?

`experiments/rank_comparison.py` → `outputs/rank_comparison.csv`

| rank | variant | features | LOPO | ×chance | mixed | gap | study ctrl |
|---|---|---|---|---|---|---|---|
| phylum | all | 134 | 0.497 | 2.98× | 0.685 | 0.188 | 0.821 |
| phylum | −unassigned | 130 | 0.503 | 3.02× | 0.660 | **0.158** | 0.787 |
| order | all | 836 | 0.582 | 3.49× | 0.786 | 0.204 | 0.859 |
| order | −unassigned | 740 | 0.587 | 3.52× | 0.773 | 0.186 | 0.834 |
| genus | all | 4,593 | 0.623 | 3.74× | 0.807 | 0.184 | 0.896 |
| **genus** | **−unassigned** | 4,026 | **0.629** | **3.77×** | 0.796 | 0.167 | 0.870 |

**Resolution buys real biology, and the professor's call to leave phylum holds.** Going
phylum → genus lifts LOPO by +0.126 (+25% relative) while the study control rises +0.074
(+9% relative). The "~3×" only holds in relative terms, which flatters LOPO because it starts
lower: in absolute points the ratio is 1.7×, and as a share of the remaining headroom the study
control gains more (42% vs 25%). What holds is that resolution strengthens both, the LOPO gain
is real cross-study generalization, and the gap stays flat (0.188 → 0.204 → 0.184).
Per-class F1 at genus: Gut 0.95, Oral 0.86, **Urogenital 0.79** (from 0.52 at phylum),
Skin 0.77, **Nasal 0.27** (from 0.08).

**`LowerAirway` stays at F1 0.000 at every rank**, including genus with 34× the features.
Its failure is biological, not a resolution problem.

**Dropping the `;__` columns helps at all three ranks**: LOPO +0.006/+0.005/+0.006, gap
−0.031/−0.018/−0.017, study control −0.035/−0.025/−0.025 (phylum/order/genus). At phylum and
order this is the same intervention — the removed reads are almost entirely the truly
unclassified bins — so order is a genuine replication. At genus it is not: the 567 columns
are mostly taxa named down to family but not to genus (~10% of reads), so the genus effect
comes largely from removing *named* families, not unclassifiable reads.

Two caveats on picking a "best" configuration: genus−unassigned has the highest LOPO
(0.629) but **phylum−unassigned still has the smallest gap** (0.158 vs 0.167), so the
absolute study dependence is not minimised at genus. And the genus permutation-importance
budget was reduced (`n_repeats=3`, `max_perm_holdout=3000` vs 5/5000 at the lower ranks) —
that affects the importance rankings' precision, not the LOPO/gap/control numbers above.

#### Prevotella: her example, quantified

She named Prevotella specifically, and at genus the SILVA fragmentation turns out to matter
enormously. The subgroups behave in opposite ways (ranks out of 4,593, from
`outputs_genus/spurious_taxa_candidates.csv`):

| subgroup | STUDY rank | BODY-SITE rank | prevalence |
|---|---|---|---|
| `g__Prevotella` | **19** | **4471** | 46% |
| `g__Prevotella_9` | **21** | 2285 (zero) | 53% |
| `g__Prevotella_7` | 36 | **62** | 48% |
| `g__Alloprevotella` | 120 | **13** | 32% |

**Reading the body-site ranks:** only 120 of the 4,593 genera have a positive body-site
permutation importance; everything else is zero or slightly negative (noise). So body-site
ranks are only meaningful up to ~120: 2285, 4471 and Anaerostipes' 120 all mean "no measurable
importance", and the distances between them are numerical noise. (393 genera have positive
study importance, and every genus shown sits in the top 36 there.)

`g__Prevotella` and `g__Prevotella_9` are **near-pure study markers**: ranks 19 and 21 for
predicting the study (their study importances are equal; the split is floating-point noise)
while sitting at the bottom of the
body-site ranking, despite being present in
about half of all samples. `Prevotella_7` and `Alloprevotella` carry genuine body-site
signal. Collapsing these into one phylum — or even into one "Prevotella" — mixes a batch
marker with a biological one, exactly as she predicted.

#### The spurious taxa at genus are common gut genera, not rare contaminants

This inverts the phylum picture. At phylum the top spurious candidates were rare
environmental phyla (0.16% of counts, and the ablation showed removing them *hurts*). At
genus, the taxa that identify the study while being useless for body site are **abundant,
prevalent core gut genera** (study rank / body-site rank / prevalence):

`g__Campylobacter` 8/4554 (38%) · `g__Parabacteroides` 11/4541 (64%) · `g__Anaerostipes`
17/120 (64%) · `g__Prevotella` 19/4471 (46%) · `g__Fusobacterium` 25/4577 (39%) ·
`g__Fusicatenibacter` 27/4579 (61%) · `g__Blautia` 30/4554 (69%) · `g__Coprococcus` 30/4563
(58%). In total **338 genera** have an importance ratio ≥ 5.

This is much better explained by **differential amplification efficiency across protocols**
than by contamination — it is the *quantity* of common organisms that varies by study, which
is the same conclusion the TF-IDF blind spot pointed to at phylum. Caveat: most studies here
are gut studies, so residual site/study confounding cannot be fully excluded for gut genera.

> **Correction (round 4, Task 4).** "Useless for body site" is wrong for four of these:
> *Blautia*, *Coprococcus*, *Fusicatenibacter* and *Anaerostipes* are Lachnospiraceae.
> Shuffling that whole family costs 5.7 body-site accuracy points, so their individual zeros
> are **redundancy**, not irrelevance. *Prevotella* / *Prevotella_9*, *Parabacteroides*,
> *Campylobacter* and *Fusobacterium* do stay uninformative for body site, even shuffled as
> whole families. See "Task 4 — grouped importance".

#### Genus ablation — the same four conditions at genus

`experiments/ablation_unassigned.py` on the genus table → `outputs_ablation_genus/`. Raw
counts shown; the relative arm gives the same ordering. Condition A reproduces
`outputs_genus/metrics.json` exactly, and B reproduces `outputs_genus_filtered/`.

| condition | features | LOPO | Δ | gap | Δ | study ctrl | Δ |
|---|---|---|---|---|---|---|---|
| A baseline | 4,593 | 0.623 | — | 0.184 | — | 0.896 | — |
| **B −unassigned** | 4,026 | **0.629** | **+0.006** | **0.167** | **−0.017** | **0.870** | **−0.025** |
| C −(unassigned ∪ spurious) | 3,735 | 0.621 | −0.002 | 0.165 | −0.019 | 0.819 | −0.077 |
| D −spurious only | 4,302 | 0.619 | −0.004 | 0.184 | 0.000 | 0.863 | −0.033 |

**B is again the only condition with the wanted pattern** (LOPO up, gap and study control
down), as at phylum. **The gap still does not close:** the best condition takes it from
0.184 to 0.165, about 10% (5% in the relative arm) — feature deletion buys even less at
genus than at phylum.

Read C and D with two caveats about what the feature sets contain at genus:

- **The sets are far bigger than at phylum.** "Unassigned" (`;__`) is 567 columns and 14.3%
  of all counts, and at genus it mostly means *named down to family but not to genus* (352 of
  the 567 columns, ~10% of reads — e.g. Enterobacteriaceae, Lachnospiraceae); only 4 columns
  (3.0% of reads) are truly unclassified. "Spurious" (ratio ≥ 5) is 338 genera holding **65%
  of all counts**, including 35 of the 50 most abundant genera.
- **The ratio threshold degenerates at genus.** 298 of the 338 (88%) have a body-site
  permutation importance of zero or below (clipped to 0 before the ratio), so their ratio is
  just study importance ÷ 10⁻⁶. With
  4,593 correlated genera, permuting a single genus barely hurts because others carry the same
  signal — zero importance means *redundant*, not necessarily *irrelevant*.

So C cutting the study control by 7.7 points while LOPO barely moves says the body-site signal
is redundant across genera; it does not show that the 338 are artifacts. The same caveat
applies to the Prevotella and core-gut-genera readings above: a genus at the bottom of the
body-site ranking is compatible with irrelevance *and* with redundancy. Separating the two
would need grouped permutation importance (e.g. by family).

### Open items

- The genus feature sets could be redefined so the genus ablation tests the same thing as
  phylum: truly unclassified only for "unassigned", a separate condition for "not resolved to
  genus", and a spurious criterion that does not degenerate at zero importance.
- Per the plan, nothing here changes the main pipeline; dropping the unassigned bins by
  default is her call.

## Round 3 (22/09 meeting): abundance by body site, rankings, low-quality studies

Descriptive only, no retraining. Everything lands in `outputs/round3/`.

| script | output | what it answers |
|---|---|---|
| `experiments/abundance_by_body_site.py` | `fig2b_abundance_by_body_site.png`, `abundance_by_study_and_site.csv`, `abundance_by_body_site_summary.json` | fig2 redone per body site (one dot = one study within one body site), Bacteroidota replacing Patescibacteria |
| `experiments/export_round3_workbook.py` | `phyla_rankings_and_study_quality.xlsx` | top 25 phyla by TF-IDF and permutation rank, disagreements, all 134, low-quality studies |
| `experiments/plot_round3_explainers.py` | `fig_methods_validation.png`, `fig5b_scores_by_rank.png`, `fig3b_ablation_feature_sets.png` | how LOPO / mixed 5-fold / study control split the data; what the ablation sets contain |

- **Single-site hypothesis, stratified by body site:** none of the 12 within-site comparisons
  (4 body sites with ≥5 studies per group × 3 phyla) survives Bonferroni; the smallest is
  p = 0.03 (Firmicutes, oral). Study level with Bacteroidota: ρ = −0.09, p = 0.39.
- **Body site explains little of the between-study variation** (η² on per-study-per-site means,
  low-quality studies excluded): Firmicutes 0.13, Proteobacteria 0.14, Bacteroidota 0.32.
  Gut Firmicutes ranges 16–86% across studies. The residual is study-to-study variation, which
  includes real population differences, not only technical ones.
- **Low-quality studies:** 4 modelled studies have zero Firmicutes (MILKM-RU-2024, the fifth,
  is breast milk and not modelled). All 4 also have zero Bacteroidota; 3 have 64–87% unassigned
  reads, the 4th (CFNS-DE-2025) 39.6% with a median of 1,703 reads/sample. The professor's
  >40% unassigned cutoff adds CFCOP-DE-2024 (96%) and HFOR-CN-2024 (61%); the median study is
  at 0.07%. The 6 studies hold 699 of 47,382 samples. Rerunning without them: see Round 4,
  "Without the 6 low-quality studies".
- `outputs/low_quality_studies.csv`, `outputs/unassigned_by_study.csv` and
  `outputs/low_quality_reference.json` come from `experiments/low_quality_studies.py`; run it
  before `export_round3_workbook.py`, which reads the first and the last.
- The η² values and the Gut Firmicutes range are now computed by `abundance_by_body_site.py`
  itself (`eta_squared` and `gut_firmicutes_range` in `abundance_by_body_site_summary.json`;
  unweighted, one value per (study, body site) pair).

## Round 4 (06/10 meeting): sensitivity, error bars, protocol, grouped importance, deep learning

New scripts are in `experiments/`, and each writes to its own output directory; nothing in the
main pipeline changed. Order of work: Tasks 0 → 1 → 2 → 3 → 6 → 4 → 5.

### Task 0 — round 3 rerun and checked in this repository's environment

The round 3 outputs had been produced outside this repo. All four scripts were rerun here
(sklearn 1.6.0, the same PRIME cache) and compared with the files produced outside:

- Every CSV and JSON is numerically identical.
- The workbook matches cell for cell. Excel recalculated all **337 formulas with 0 errors**;
  LibreOffice is not installed here, so Excel stood in for the xlsx skill's `recalc.py`.

Every expected value reproduced:

- **Low-quality studies:** 6 studies. CFCOP 96.3%, SABS 87.1%, CHDH 81.6%, CORE 63.6% and
  HFOR 61.3% unassigned; CFNS 39.6% unassigned, zero Firmicutes, median 1,703 reads.
  - Gut in the other studies: Firmicutes 0.399, Bacteroidota 0.292, unassigned 0.0248.
  - 699 of 47,382 samples are flagged; the median study has 0.07% unassigned reads.
- **Abundance by body site:** 138 (study, body site) pairs.
  - Bacteroidota at study level: ρ = −0.09 (p = 0.39), Mann–Whitney p = 0.34.
  - The smallest of the 12 within-site p-values is 0.03 (Firmicutes, Oral).
  - η² = 0.13 / 0.14 / 0.32 (Firmicutes / Proteobacteria / Bacteroidota) with the unweighted
    definition. Weighting by sample count gives different values (0.08 / 0.06 / 0.63), so the
    definition matters.
  - Gut Firmicutes ranges 16.4–85.8% over 48 studies.
- **Workbook:**
  - Top 25: Firmicutes (ranks 1/1), Actinobacteriota (4/5), Unassigned (2/8).
  - Disagreements: Proteobacteria at TF-IDF 126 / permutation 2.
- **`fig3b`:** A 0.497 / 0.685 / 0.188 / 0.821 and B 0.503 / 0.660 / 0.158 / 0.787.
- **Genus:** 120 genera have positive body-site importance and 393 have positive study
  importance. One of the 120, *Anaerostipes* (3.7 × 10⁻¹⁷), is floating-point noise, so 119
  are actually measurable.

Two requested code changes:

- `abundance_by_body_site.py` now computes and saves η².
- `export_round3_workbook.py` reads the "gut in the other studies" reference row from
  `outputs/low_quality_reference.json`, instead of constants typed into the code. Values are
  unchanged.

**Data-cache incident.** `data/prime/silva_genus_absolute.csv` had been replaced by a 34-line
partial copy, apparently an OneDrive sync conflict. The full file had been renamed
`silva_genus_absolute-vini.csv`. Any genus run would have used 33 samples.

- It was re-downloaded from Zenodo and matches Zenodo's published MD5
  (`919fcc562acd9f1fb438d6a795077209`). The `-vini` copy has the same MD5, so every genus
  result produced before is unaffected.
- The partial copy is kept as `silva_genus_absolute.stub34.csv`.
- The new genus scripts refuse to run on fewer than 50,000 samples.
- Keeping `data/` out of OneDrive sync would prevent a repeat.

### Task 1 — without the 6 low-quality studies

`experiments/exclude_low_quality.py` → `outputs_lowq/summary.csv`, `per_class_f1.csv`,
`design_<rank>.json`.

- The 6 studies come from `outputs/low_quality_studies.csv`: 699 samples, 1.5% of the data.
- They are excluded after the eligibility filter, and `audit_design` is re-applied. No body
  site falls below 5 studies: LowerAirway 9 → 7, Nasal 11 → 10, Gut 52 → 48, Oral 35 → 33.
- Same seed (42) and hyperparameters throughout.

| rank | condition | studies | LOPO | mixed | gap | study ctrl |
|---|---|---|---|---|---|---|
| phylum | a: all studies | 96 | 0.497 | 0.685 | 0.188 | 0.821 |
| phylum | a′: train on all, score only the 86 good studies | 96 | 0.501 | — | — | — |
| phylum | b: without the 6 | 90 | 0.500 | 0.673 | 0.173 | 0.820 |
| phylum | b + B: without the 6 and without `;__` | 90 | 0.505 | 0.656 | **0.150** | 0.802 |
| phylum | reference: all studies, B (ablation) | 96 | 0.503 | 0.660 | 0.158 | 0.787 |
| genus | a: all studies | 96 | 0.623 | 0.807 | 0.184 | 0.896 |
| genus | a′: train on all, score only the 86 good | 96 | 0.628 | — | — | — |
| genus | b: without the 6 | 90 | 0.631 | 0.806 | 0.174 | 0.898 |
| genus | b + B | 90 | **0.634** | 0.803 | 0.169 | 0.892 |
| genus | reference: all studies, B | 96 | 0.629 | 0.796 | 0.167 | 0.870 |

**Why a′.** Removing the studies changes both the training set and the test set. a′ trains on
everything but scores only the 86 remaining studies: each low-quality sample gets its own
group id, so `validate.lopo` never holds it out. a′ therefore shares b's test set, and the LOPO
change splits into two parts:

| | phylum | genus |
|---|---|---|
| a → a′: just not scoring the 6 studies | +0.004 | +0.005 |
| a′ → b: not training on them | −0.001 | +0.003 |

Most of the small LOPO gain comes from no longer scoring studies the model gets wrong, not
from a cleaner model.

**Reading, with the criterion set in advance:**

- If the study fingerprint were concentrated in these studies, removing them would cut the
  gap and the study control by much more than ablation B does.
- **It does the opposite.** The study control does not move (phylum 0.821 → 0.820; genus
  0.896 → 0.898).
- The gap falls about half as much as with B (phylum −0.015 vs −0.031; genus −0.010 vs
  −0.017).

At 1.5% of the samples, these studies are too few to explain the study effect. Excluding them
is a reasonable cleaning step, but it is not a correction. Combined with B it gives the lowest
phylum gap (0.150) and the highest genus LOPO (0.634), with the effects roughly adding up.

**Caveats:**

- In the b rows the study control covers 81 studies, not 87 (the 6 removed ones had ≥40
  samples), so its chance level shifts slightly.
- Per-class F1 of the small classes moves a lot between conditions that differ little
  overall. Genus Urogenital is 0.79 (a), 0.74 (b) and 0.69 (b + B), but 0.85 in the
  reference B, and none of the 6 studies is urogenital. Read per-class shifts here as
  single-seed noise until Task 2's seeds give their spread.

### Task 2 — error bars for ablation A vs B (several seeds)

`experiments/ablation_seeds.py` → `outputs_seeds/ablation_seeds.csv` (one row per seed) and
`ablation_seeds_summary.csv`.

- Conditions A (all features) and B (no `;__` columns) are rerun with seeds 0–4.
- In LOPO the partition is fixed, so only the random-forest seed varies. In mixed 5-fold and
  in the study control, the seed sets both the forest and the fold partition.
- The same seed is used for A and B, so B − A is a paired difference.

Phylum, 5 seeds (mean ± sd):

| | A | B | B − A (paired) | seeds where B is better | paired t p |
|---|---|---|---|---|---|
| LOPO balanced acc | 0.498 ± 0.002 | 0.501 ± 0.001 | **+0.003 ± 0.002** | 4 / 5 | 0.03 |
| LOPO macro-F1 | 0.492 ± 0.002 | 0.492 ± 0.001 | +0.001 ± 0.002 | 3 / 5 | 0.67 |
| mixed 5-fold | 0.682 ± 0.001 | 0.658 ± 0.002 | −0.023 ± 0.002 | — | <0.001 |
| gap | 0.184 ± 0.002 | 0.157 ± 0.002 | **−0.027 ± 0.002** | 5 / 5 | <0.001 |
| study control | 0.821 ± 0.001 | 0.787 ± 0.001 | **−0.034 ± 0.001** | 5 / 5 | <0.001 |

Genus, 3 seeds (each run ~32 min):

| | A | B | B − A (paired) | seeds where B is better | paired t p |
|---|---|---|---|---|---|
| LOPO balanced acc | 0.626 ± 0.002 | 0.628 ± 0.001 | +0.002 ± 0.002 | 3 / 3 | 0.18 |
| LOPO macro-F1 | 0.611 ± 0.001 | 0.626 ± 0.002 | **+0.015 ± 0.001** | 3 / 3 | <0.001 |
| mixed 5-fold | 0.808 ± 0.001 | 0.795 ± 0.002 | −0.013 ± 0.002 | — | 0.008 |
| gap | 0.182 ± 0.002 | 0.167 ± 0.003 | **−0.015 ± 0.003** | 3 / 3 | 0.02 |
| study control | 0.896 ± 0.000 | 0.870 ± 0.001 | **−0.026 ± 0.001** | 3 / 3 | <0.001 |

**Conclusion.**

- **The LOPO balanced-accuracy gain from dropping the `;__` columns is about the size of the
  seed-to-seed variation at both ranks.**
  - Phylum: +0.003, against an sd of 0.002 for A; one of the 5 seeds shows no gain.
  - Genus: +0.002, against an sd of 0.0015.
  - The published +0.006 (seed 42, at both ranks) was a favourable draw.
- **The drops in the gap and the study control are several times the seed variation, and
  identical in direction for every seed.** Those are robust.
- **At genus, macro-F1 rises 1.5 points, robustly.** Balanced accuracy barely moves, so the
  gain sits mostly in precision on the small classes, consistent with Nasal F1 rising (Task 1
  table).

So condition B reliably removes study signal (study control −3.4 points at phylum, −2.6 at
genus) without costing body-site balanced accuracy, and improves genus macro-F1. "Improves
LOPO" should be stated as "does not hurt LOPO balanced accuracy". The seed spread also sets
the noise floor for Task 5: single-seed LOPO differences under ~0.004 mean nothing.

### Task 3 — are Proteobacteria / Firmicutes protocol artifacts?

`experiments/phylum_vs_protocol.py` (descriptive, no retraining). Outputs:
`outputs/phylum_by_study_protocol.csv`, `phylum_vs_protocol.csv`,
`phylum_spread_vs_importance.csv`, `phylum_spread_summary.json` and
`outputs/round3/fig_phylum_vs_region.png`.

**Abundance vs protocol, within body site.** The test is Kruskal–Wallis on per-(study, body
site) mean relative abundance. Firmicutes, Proteobacteria, Bacteroidota and Actinobacteriota
are each tested against variable region and against instrument, in Gut and in Oral (16
tests). Low-quality studies are excluded, and only levels with ≥3 studies enter. That leaves
two levels for region:

- Gut: V3-V4 (24 studies) vs V4 (14).
- Oral: V3-V4 (19) vs V4 (9).

**No test survives correction.** Two are nominally significant, both in Gut by region:

| Gut, by region | V3-V4 median | V4 median | p | BH q |
|---|---|---|---|---|
| Proteobacteria | 12.3% | 4.9% | 0.027 | 0.27 |
| Actinobacteriota | 6.6% | 3.9% | 0.034 | 0.27 |

Instrument shows nothing (all p > 0.07). Kept in, the low-quality studies still give no test
that survives correction.

**Spread vs study importance, 134 phyla.** Spread is measured across the 87 studies the study
classifier uses (range = max − min of the per-study mean).

- Range correlates strongly with study permutation importance: Spearman ρ = 0.69 overall,
  0.91 among the 40 phyla with positive importance.
- **Mean abundance does just as well** (ρ = 0.70 / 0.94). Controlling for it, the partial
  correlation of range with importance is ρ = −0.11 (p = 0.21).
- Firmicutes does have the second-widest range (0.81; Proteobacteria is first with 0.90), and
  it is permutation rank 1.

So "Firmicutes ranks highest because it has the widest range" is true descriptively, but
range adds nothing beyond abundance. The abundant phyla are both the widest-ranging and the
most study-informative, consistent with the earlier reading that the study signal is in *how
much* of the common phyla there is.

**Caveat (applies to every number here):** each study uses one variable region and one lab,
so region and lab are confounded. An association does not show that the region causes it.

### Task 4 — grouped (family-level) importance at genus: irrelevant or redundant?

`experiments/grouped_importance.py` → `outputs_genus/grouped_importance.csv`,
`grouped_importance_fit.json`.

**Method.**

- The study and body-site models are rebuilt exactly as `study_feature_importance.py` built
  them: same samples, same 75/25 split and seed, same forest, same 3,000-row permutation
  holdout.
- Each family's columns are then shuffled **together**: one row permutation applied to every
  genus of the block, 5 repeats, accuracy as the score.
- Groups: the fig8 families, a group of all numbered *Prevotella* clades, and all 351 other
  families with ≥3 genera.

**Sanity check.** Run as one-column "groups", the fig8 genera reproduce their stored
individual importances within permutation noise (e.g. *Prevotella* 0.0043 vs 0.0042 stored;
*Blautia* 0.0039 vs 0.0036). So these are the same models.

**The professor's question.** Block importance for body site, against the sum of its members'
individual importances:

| group (genera) | body-site block | sum of members | reading | study block |
|---|---|---|---|---|
| all *Prevotella* clades (10) | 0.0005 ± 0.0007 | 0.0002 | **irrelevant** | 0.010 |
| Prevotellaceae (14) | 0.0025 ± 0.0014 | 0.0022 | additive, small (mostly *Alloprevotella*) | 0.019 |
| Lachnospiraceae (93) | **0.0572 ± 0.0018** | −0.0061 | **redundant** | 0.096 |
| Tannerellaceae (7; *Parabacteroides*) | 0.000 | −0.0006 | irrelevant | 0.005 |
| Campylobacteraceae (1) | 0.000 | −0.0004 | irrelevant | 0.005 |
| Fusobacteriaceae (6) | −0.0006 | −0.0007 | irrelevant | 0.004 |

**For body site, the answer differs by family.**

- **The *Prevotella* study markers are genuinely uninformative for body site.** Shuffling all
  ten clades together costs nothing, so their zero is not redundancy.
- ***Parabacteroides*, *Campylobacter* and *Fusobacterium*** behave the same way: their whole
  families carry no body-site signal.
- **Lachnospiraceae is the opposite.** Its genera are individually zero, yet as a family it is
  the single most important body-site block: shuffling it costs 5.7 accuracy points.
  - So *Blautia*, *Coprococcus*, *Fusicatenibacter* and *Anaerostipes* (all Lachnospiraceae,
    all flagged "spurious") are **redundant, not irrelevant**.
- The same pattern, block ≫ sum of members, holds for the other gut Clostridia families with
  body-site signal: Family XI (0.013 vs 0.000), Ruminococcaceae (0.012 vs −0.002) and
  Oscillospiraceae (0.008 vs −0.001).

**For study identification, family blocks are close to the sum of their genera** (e.g.
Ruminococcaceae 0.029 vs 0.020; Enterobacteriaceae 0.014 vs 0.015). The study fingerprint is
spread over individual genera, each informative on its own. Body-site signal is shared within
families.

**Caveat.** Shuffling a family breaks its correlations with other families, but a block can
still look unimportant if *another* family carries the same information. So a zero here means
"not informative beyond what the rest of the data already holds".

### Task 5 — is deep-learning denoising viable here? (first version)

`experiments/dl_denoise_prototype.py` → `outputs_dl/` (`data_inventory.csv`,
`dl_results.csv`, `dl_training_log.csv`, and the full report in `README_dl.md`).

**Design.**

- The success criterion was written before training: the latent must lower the study control
  below raw genus (0.896) **and** keep LOPO ≥ 0.623.
- Three autoencoders on all 4,593 genera, pre-trained on all 52,826 PRIME samples without
  body-site labels; CPU only, one seed, 32-d latent.
- Each latent is evaluated with the same LOPO / mixed / study control as everything else.

| representation | LOPO | gap | study ctrl |
|---|---|---|---|
| raw genus | 0.623 | 0.184 | 0.896 |
| ablation B (no `;__`) | 0.629 | 0.167 | 0.870 |
| M0 plain autoencoder | 0.628 | 0.184 | 0.878 |
| M1 study adversary (λ = 0.3 / 1) | 0.431 / 0.429 | 0.045 / 0.051 | 0.615 / 0.617 |
| **M2 study-conditioned decoder** (scVI-style) | 0.622 | 0.166 | **0.845** |

**Reading.**

- **The adversary destroys information.** Study control and LOPO collapse together (LOPO
  0.43). This is the study ↔ body-site confound at work: 65 of the 96 studies sample one site,
  so erasing the study erases the body site.
- **The study-conditioned decoder is the one promising variant.**
  - It cuts the study control by 5.1 points, twice what deleting features does (B: 2.6).
  - LOPO is unchanged (0.622 vs 0.623), missing the pre-registered bar by 0.001, which is
    seed noise.
  - Against the 3-seed raw-genus mean from Task 2 (0.626 ± 0.0015) it is 0.004 lower. At
    worst that is a small loss, certainly not a gain.
- No variant raises LOPO beyond B.

**Feasibility.**

- About 4.5 min per model on the CPU (~9 s per epoch, ~3.4 GB peak), so compute is not the
  limit.
- Data is. PRIME has ~53 k samples, about 650× fewer than scDifformer's pre-training set, and
  only 5.4 k of them are unlabelled.

**Recommendation.** Continue only in the M2 direction:

1. seeds for error bars;
2. a count likelihood (negative binomial) instead of MSE;
3. a strict per-fold check, since the current pre-training is transductive: it sees the counts
   and study ids of the held-out studies, never their labels.

No GPU scaling before the professor reviews this.

### Task 6 — the retracted "~3×"

The figure title that carried it was already removed on 15/09; the README text was corrected
earlier. In `fig5_rank_comparison` the panel is now titled "Scores by taxonomic rank", and the
end-of-line labels show only the absolute change (+0.126 / +0.122 / +0.074 vs phylum). The
relative percentages are gone, because that framing is what produced the "~3×". No "3×"
claim remains in the scripts or the README.

### Data-source note

The PRIME API server (`primedb.sjtu.edu.cn`) went down mid-round and was still unreachable a
week later. The genus table was obtained instead from PRIME's **Zenodo archive**
([10.5281/zenodo.15711237](https://doi.org/10.5281/zenodo.15711237)), which hosts the same
`[ref]_[level]_[type].csv` files — `silva_genus_absolute.csv`, 496.4 MB, verified at
53,450 rows × 4,594 columns. Worth preferring Zenodo for bulk downloads generally: an
earlier attempt against the API produced a **truncated** file (36,383 of 53,450 rows, last
row cut mid-line) that would have silently dropped a third of the samples if it had not been
checked. `ingest_prime.py` still points at the API; the cache filenames are identical, so
dropping a Zenodo file into `data/prime/` works transparently.

### Other notes

- **The old accession proxy was leaking, and it is now proven.** `experiments/leakage_test.py`
  reruns LOPO on identical PRIME data changing only the `groups` vector: real BioProject
  gives 0.497 (reproducing the canonical run) while the old proxy gives **0.532** (+0.035;
  it was +0.056 in the earlier environment and 5-class scheme, same verdict). The proxy
  shatters 96 real studies into 217 groups — 27% of studies (26) are split, one into 100
  groups — leaving same-study siblings in training. The reverse barely happens (4 proxy groups
  span two studies), so the old LOPO was inflated; the PRIME number is the harder, honest one.
- Depth varies a lot across studies (per-study mean depth 3.3k–242k, CV 0.81), so raw
  counts carry a potential depth shortcut. The relative-abundance arm of the phylum ablation
  controls for this (condition A, same data and classes): LOPO is essentially unchanged
  (0.497 → 0.501) while the study fingerprint only drops 0.821 → 0.792. Depth is **not** the
  main driver — the study effect is compositional.
- 4,787 samples fall outside the controlled vocabulary into `Other` (excluded from
  modeling); see `outputs/other_bucket_audit.csv`. The largest group is `Non-human`
  (3,228), followed by liver/HCC tumour tissue — PRIME's 94 body sites include non-human
  samples, which is worth a filtering decision.
