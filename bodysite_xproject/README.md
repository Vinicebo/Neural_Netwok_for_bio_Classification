# Body-site classification across studies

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
(+9% relative) — body site gains roughly three times as much as the study fingerprint does.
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
