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

**Step 0, unassigned filter (optional, OFF by default; Round 5, Task 1).**
`max_unassigned_fraction` in `config.yaml` can drop whole studies whose share of unassigned
reads is above a cutoff, before the body-site filter. It is `null`, so nothing is removed. As a
test with 70%: `no_domain` (completely unassigned) removes 2 studies (111 → 109 loaded; 96 → 94
modelled, 47,382 → 47,100 samples), `no_phylum` (not assigned to a phylum) removes 3 (111 →
108; 96 → 93, 47,036 samples). See Round 5, Task 1.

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

> **Audit (08/10): the top of the TF-IDF ranking depends on the low-quality studies.**
> Firmicutes (#1), Bacteroidota (#3), Actinobacteriota (#4) and Fusobacteriota (#7) are in 92
> of 96 studies; the 4 missing are the low-quality studies with zero Firmicutes. That gives
> them a small nonzero IDF (log 96/92 = 0.043) which, times their large abundance, puts them
> on top. Without the 6 low-quality studies they are in every study, IDF = 0, and they tie at
> the bottom (rank 124.5 of 134), as Proteobacteria always did. Cnidaria falls from #6 to #41:
> 99.6% of it (sum of the per-study means) sits in five of the six low-quality studies, led by
> CHDH-CN-2024 (45%) and SABS-KR-2023 (25%). The agreement with permutation importance
> (refitted without the six, 81 studies) drops from ρ = 0.60 to **0.45**. Outputs:
> `outputs_lowq/tfidf_vs_permutation.csv` (`--exclude-low-quality --out-dir ./outputs_lowq` on
> `study_feature_importance.py`, then `tfidf_study_features.py`), and the workbook tab "Top 25
> without low-quality". The Unassigned / `d__Eukaryota;__` reading above survives: they stay
> in the top 5.

The disagreements carry the new information:

- **TF-IDF sees, the model does not:** Halobacterota, Crenarchaeota, Methylomirabilota,
  Thermotogota, Fibrobacterota — archaeal/environmental phyla in 15–27 studies at ~0
  abundance. Contaminant candidates too rare for the RF to split on.
- **The model sees, TF-IDF cannot:** **Proteobacteria** (RF rank 2, TF-IDF rank 126.5) and
  `d__Bacteria;__`. Both are present in **all 96 studies** → IDF ≈ 0 → TF-IDF is
  structurally blind to them.

That last point refines her amplification-bias hypothesis: the study signal in
Proteobacteria (and Firmicutes, Patescibacteria) is about **how much**, not **whether** —
consistent with differential amplification efficiency across protocols rather than
contamination. Caveat: 14 phyla are never detected in the modelled samples and tie in both
rankings (TF-IDF rank 126.5, permutation rank 86; ranks are average ranks, which were
truncated to 126 before the 08/10 audit). Six of them fill out the "model sees, TF-IDF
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
  is breast milk and not modelled). All 4 also have zero Bacteroidota. The same 6 studies as
  before are listed; see the corrected read-assignment numbers just below. They hold 699 of
  47,382 samples. Rerunning without them: see Round 4, "Without the 6 low-quality studies".

> **Correction (07/10): the "unassigned" percentages above were mislabelled.** The first
> version reported, as "unassigned", the four *not-assigned-to-a-phylum* bins added together
> (`Unassigned;__`, `d__Bacteria;__`, `d__Eukaryota;__`, `d__Archaea;__`) and **averaged per
> sample**. The professor pointed out, correctly, that what we want is the share of **all reads**
> of the study (reads summed over its samples), with *completely unassigned* separated from the
> partially classified groups. Example: CFCOP-DE-2024 (PRJNA1078153) has 729,981 completely
> unassigned reads out of 1,067,328 = **68.4%**, not 96.3%; another 19.6% is Eukaryota with no
> phylum and 1.2% Bacteria with no phylum. `experiments/low_quality_studies.py` now computes
> read-based shares, and the workbook has a tab with every study.

| study | total reads | completely unassigned | not assigned to a phylum | Firmicutes |
|---|---|---|---|---|
| CHDH-CN-2024 | 5,007,728 | 77.0% | 81.4% | 0 reads |
| SABS-KR-2023 | 13,780,633 | 75.1% | 85.9% | 0 reads |
| CFCOP-DE-2024 | 1,067,328 | 68.4% | 89.2% | 1.8% |
| HFOR-CN-2024 | 3,089,750 | 59.2% | 62.8% | 14.9% |
| CORE-US-2025 | 1,177,433 | 54.8% | 63.4% | 0 reads |
| CFNS-DE-2025 | 6,151,209 | 27.2% | 40.2% | 0 reads |

- Median study: 0.005% completely unassigned, 0.05% not assigned to a phylum; 73 of 96 studies
  have at least one completely unassigned read. Gut samples in the other studies (read-based):
  1.2% completely unassigned, 2.7% not assigned to a phylum, Firmicutes 40.8%, Bacteroidota
  28.5%, Proteobacteria 22.3%.
- **A possible exclusion test depends on the definition.** No filter has been decided; 70% is
  an example cutoff we suggest testing. On *completely unassigned* reads it would exclude 2
  studies (CHDH-CN-2024, SABS-KR-2023); on reads *not assigned to a phylum*, 3 (adds
  CFCOP-DE-2024). The workbook flags both under an editable test cutoff; whether to filter, and
  how, is the professor's call.
- The listed set (not assigned to a phylum > 40%, or zero Firmicutes) is the same 6 studies as
  under the old definition, so the sensitivity analyses that exclude them (Round 4) are
  unaffected.
- `outputs/read_assignment_by_study.csv`, `outputs/low_quality_studies.csv`,
  `outputs/unassigned_by_study.csv` and `outputs/low_quality_reference.json` come from
  `experiments/low_quality_studies.py`; run it before `export_round3_workbook.py`.
- The η² values and the Gut Firmicutes range are now computed by `abundance_by_body_site.py`
  itself (`eta_squared` and `gut_firmicutes_range` in `abundance_by_body_site_summary.json`;
  unweighted, one value per (study, body site) pair).

**Workbook audit (08/10).** Every value in every tab was recomputed independently from the raw
PRIME counts (and the permutation importance refitted from scratch): no arithmetic errors.
These definition and presentation problems were fixed (`export_round3_workbook.py`,
`tfidf_study_features.py`, `study_feature_importance.py`):

- **TF-IDF top driven by the low-quality studies** (see the audit note under "TF-IDF vs
  permutation importance"). New tab "Top 25 without low-quality"; a caution on the Top 25 tab
  and in Notes.
- **Ranks were truncated.** `tfidf_study_features.py` stored average ranks cast to `int`, so the
  16 phyla tied at 126.5 read 126 and 22.5 / 33.5 / 35.5 read 22 / 33 / 35. Now stored as
  average ranks. Only those 22 rows of `tfidf_vs_permutation.csv` changed; the Top 25 set is the
  same, two rows swap places.
- **Disagreements was a hand-picked list** (it had Fibrobacterota at gap 47 but not NB1-j at
  50). It is now the top 10 by rank gap, with the permutation-importance score and a reason
  written from the data. Rank 86 there is the shared rank of the 91 zero-importance phyla.
- **Two definitions of relative abundance in one file.** The ranking and variance tabs use the
  per-sample mean; the read-assignment tabs pool reads. Both are now labelled (e.g. Firmicutes
  in CFCOP-DE-2024: 0.3% per-sample mean vs 1.8% of pooled reads). The variance ranking barely
  moves between the two (top 6 identical, Spearman 0.996), so it was kept as is.
- Notes now say the permutation model is trained on the 87 studies with ≥ 40 samples, on raw
  counts, while TF-IDF uses all 96; ρ and tie counts are computed, not typed.

Run order: `low_quality_studies.py` → `study_feature_importance.py` and
`tfidf_study_features.py` (each once as is, once with `--exclude-low-quality --out-dir
./outputs_lowq`) → `export_round3_workbook.py`.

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
  *(These are the old, mislabelled per-sample values; see the 07/10 correction in Round 3.)*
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
  - Disagreements: Proteobacteria at TF-IDF 126 / permutation 2 (126.5 since the 08/10 audit,
    which stopped truncating tied ranks).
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

## Round 5 (06/10 meeting): unassigned filter test, gut studies, Patescibacteria, variance, Eukaryota, autoencoder

New scripts are in `experiments/`, each writing to its own output files; `validate.py` is
unchanged. **The pipeline default is unchanged:** the 70% unassigned filter of Task 1 is a
sensitivity test we propose; it is not decided, so `config.yaml` keeps it off
(`max_unassigned_fraction: null`). Every descriptive table below therefore uses the 96
modelled studies, and marks with `removed_filter70_no_domain` / `removed_filter70_no_phylum`
the studies the test filter would drop.

### Task 1 — test: exclude the studies with more than 70% unassigned reads

**Not decided; a sensitivity test we propose.** `config.yaml` has two new options,
`max_unassigned_fraction` (default `null` = off) and `unassigned_definition` (`no_domain` |
`no_phylum`). When the cutoff is set, `data.load_dataset` drops whole studies **before** the
body-site filter, using the share of ALL the study's reads (summed over its samples) that is
unassigned, the definition of `experiments/low_quality_studies.py`, and logs the studies it
removes; `main.py` writes the setting and the removed studies into `metrics.json`. The columns
are found by pattern, so the same rule works at every rank: `no_domain` = `Unassigned;__…`;
`no_phylum` = those plus every column whose taxonomy stops at the domain (`d__Bacteria;__…`,
`d__Eukaryota;__…`, `d__Archaea;__…`). With `null` nothing runs and the numbers are unchanged
(checked: `main.py` at phylum with `null` reproduces `outputs/metrics.json` exactly, 0.497 / 0.685
/ 0.821 with an identical confusion matrix). `experiments/unassigned_filter_test.py`
runs `main.py` (condition A) and ablation condition B (no `;__` columns, seed 42) with the
filter switched on in temporary configs, for both definitions and both ranks →
`outputs_filter70/summary.csv`, `outputs_filter70/design.json` and one `main.py` output
directory per run (`outputs_filter70/<definition>_<rank>/`). `config_genus.yaml` is the genus
copy of `config.yaml` (only `prime.rank`, `feature_level` and `out_dir` differ), so genus runs
no longer depend on a temporary config.

**Which studies leave** (as expected from `outputs/read_assignment_by_study.csv`):

| definition | removed | samples (modelled) | studies | LowerAirway studies |
|---|---|---|---|---|
| none | — | 47,382 | 96 | 9 |
| `no_domain` > 70% | CHDH-CN-2024 (77.0%), SABS-KR-2023 (75.8%) | 47,100 (−282) | 94 | 8 |
| `no_phylum` > 70% | CFCOP-DE-2024 (89.2%), SABS-KR-2023 (86.0%), CHDH-CN-2024 (81.4%) | 47,036 (−346) | 93 | 7 |

CFCOP-DE-2024 stays under `no_domain` (68.4%). SABS-KR-2023 reads 75.8% / 86.0% here and 75.1% /
85.9% in the workbook because the filter runs before the body-site filter and so also counts its
117 blood samples; the decision is the same. Gut drops from 52 to 50 studies and Oral from 35 to
34 under both definitions; no body site falls below `min_projects_per_site` (5), so all six
stay. CORE-US-2025 (54.8% / 63.4%) and CFNS-DE-2025 (27.2% / 40.2%) stay under both
definitions, although they have zero Firmicutes.

**Before × after** (seed 42; `outputs_filter70/summary.csv`):

| rank | filter | condition | studies | LOPO | mixed | gap | study control |
|---|---|---|---|---|---|---|---|
| phylum | none | A | 96 | 0.497 | 0.685 | 0.188 | 0.821 |
| phylum | `no_domain` | A | 94 | 0.501 | 0.684 | 0.183 | 0.822 |
| phylum | `no_phylum` | A | 93 | 0.500 | 0.673 | 0.174 | 0.821 |
| phylum | none | B | 96 | 0.503 | 0.660 | 0.158 | 0.787 |
| phylum | `no_domain` | B | 94 | 0.500 | 0.661 | 0.161 | 0.792 |
| phylum | `no_phylum` | B | 93 | 0.502 | 0.660 | 0.157 | 0.802 |
| genus | none | A | 96 | 0.623 | 0.807 | 0.184 | 0.896 |
| genus | `no_domain` | A | 94 | 0.627 | 0.809 | 0.182 | 0.897 |
| genus | `no_phylum` | A | 93 | 0.627 | 0.803 | 0.176 | 0.897 |
| genus | none | B | 96 | 0.629 | 0.796 | 0.167 | 0.870 |
| genus | `no_domain` | B | 94 | 0.630 | 0.796 | 0.167 | 0.878 |
| genus | `no_phylum` | B | 93 | 0.631 | 0.802 | 0.171 | 0.890 |

**Reading.**

- **The filter barely moves anything.** LOPO rises by 0.003–0.004 (phylum) and 0.004–0.005
  (genus) in condition A. That is the size of the seed-to-seed spread (Round 4, Task 2: SD 0.0017 at
  phylum, 0.0015 at genus), and the genus seed-42 baseline (0.623) was itself a low draw (seed
  mean 0.626). Part of the change is also that the removed studies are no longer scored (89–90
  held-out studies instead of 92), as Round 4's a′ condition showed for the six low-quality
  studies.
- **The study control does not change** (0.821 → 0.822 / 0.821; 0.896 → 0.897): the three
  studies are easy to identify, but removing them leaves the fingerprint of the other 93–94
  intact.
- **Filter and ablation B overlap.** With the filter on, B lowers the study control less
  (genus: −0.025 without the filter, −0.019 with `no_domain`, −0.007 with `no_phylum`): the
  unassigned columns that B deletes were largely what made these studies recognisable.
- One seed only; the differences are within noise, so the filter is neither a gain nor a loss
  for the benchmark. Its case is data quality, not accuracy.

**Questions for the professor:** whether to apply a filter at all; if so, which cutoff and which
definition (completely unassigned removes 2 studies, not assigned to a phylum removes 3); and
whether zero Firmicutes should be a criterion too (it would also remove CORE-US-2025 and
CFNS-DE-2025).

### Task 2 — studies with gut samples, and stool-only studies

`experiments/gut_studies.py` → `outputs/gut_studies.csv` (one row per study: gut samples by
PRIME's raw `Body_Site` term and by category, study classes, Firmicutes) and
`outputs/gut_studies_summary.json`.

The raw terms that `harmonize.py` maps to Gut fall into four categories: **feces** (Stool/feces
31,325 + meconium 20), **stomach** (Stomach, Cardia, gastric adenocarcinoma and adjacent tissue:
366), **intestinal tissue** (Rectum, Colon and its segments, Ileum, ileal mucosa/mesentery,
Cecum, "Intestinal tract/Gut": 415) and **other GI** (16 extrahepatic bile-duct swabs, which the
harmonizer maps to Gut; flagged here, not changed). Feces are **97.5%** of the 32,142 gut
samples.

Check against the hand count (all 96 studies, filter off): every number reproduced.

| | expected | obtained |
|---|---|---|
| studies with any Firmicutes read | 92 | 92 |
| … of which with gut samples | 48 | 48 (39 stool only, 9 with gut tissue) |
| … with stool | 40 | 40 (39 stool only + GUMU-KR-2023, stool + bile duct) |
| … with stomach (samples) | 4 (366) | 4 (366): GERD-US-2024, ZJUG-CN-2024, GCHP-BR-2024, GAAD-FR-2025 |
| feces share of gut samples | ~98% | 97.5% |

Study classes (96 studies): no gut 44, gut stool only 42, gut with other tissues 10; gut
only 29, gut + other sites 23. The 4 studies without Firmicutes are SABS-KR-2023, CHDH-CN-2024
and CFNS-DE-2025 (stool) and CORE-US-2025 (colon/rectum tissue). With the no-phylum 70% test
filter (93 studies) the counts are 91 with Firmicutes and again 48 / 40 / 4.

**"Most projects have a gut sample, which explains why Firmicutes is so prevalent."** The data
do not support the second half. **44 of the 92 studies with Firmicutes have no gut sample**
at all, and in them Firmicutes is still a major phylum: the per-study mean relative abundance
has a median of **37.4%** (range 0.3–82.3%), and 41 of the 44 are above 10%. By body site
(one value per study within the site, ≥ 5 samples): Urogenital median 48.7% (11 studies),
Nasal 43.7% (7), Skin 39.6% (10), Oral 37.0% (20), LowerAirway 27.2% (7), against a gut
median of 48.8% (`outputs/variance_by_taxon.csv`, `median_Gut`). Firmicutes is abundant at
every body site, through different genera: *Streptococcus* in the mouth (median 18.3%) and
lower airway (10.6%), *Staphylococcus* on skin (18.5%) and in the nose (9.8%), *Lactobacillus*
in the urogenital tract (12.0%) (genus rows of `outputs/variance_by_taxon.csv`). Its
prevalence does not depend on the gut samples.

### Task 3 — which studies have a lot of Patescibacteria, and from which body site

`experiments/patescibacteria_by_study.py` → `outputs/patescibacteria_by_study.csv`,
`outputs/patescibacteria_by_study_and_site.csv`, `outputs/patescibacteria_summary.json` and
`outputs/round5/fig_patescibacteria.png` (one dot per study within a body site, as in
`fig2b`).

**Patescibacteria is an oral phylum.**

- **14 of the 15 studies** with the highest mean have oral samples; the exception is
  COPDE-CN-2024 (lower airway, 1.10%). The top study-within-site values are all oral:
  SSSS-FI-2024 3.74%, SMVS-CN-2024 3.06%, NOBE-CN-2024 2.39%, OROP-CI-2024 2.38%.
- Median of the study means by body site: Oral **0.75%** (35 studies, 13 of them above 1%),
  LowerAirway 0.17%, Nasal 0.03%, Skin 0.03%, Urogenital 0.02%, Gut 0.007% (52 studies, none
  above 0.61%).
- **78.9% of all Patescibacteria reads** come from oral samples, and 78.9% of oral samples have
  at least one read (Gut 8.4%). 82 of the 96 studies have some.
- Body site explains η² = 0.41 of the variation among (study, body site) means
  (`outputs/variance_by_taxon.csv`), one of the highest values among the abundant phyla.

So a study that samples the mouth has Patescibacteria, and part of its "study signal" is body
site. Within the mouth the spread is still large (0 to 3.7% across the 35 oral studies) and the
top oral studies use different protocols (V4, V3-V4, V1-V2), so no single region explains it.
HFOR-CN-2024, a low-quality study, is 5th among the study-within-site values (2.37%, but
only 29% of its samples have any).

### Task 4 — variance of the mean relative abundance across projects

**4a. Rerun and check.** `mean_abundance_by_study.py` reproduces the existing
`outputs/mean_abundance_by_study.csv` exactly (134 × 96, maximum difference 0.0), and
`export_round3_workbook.py` rebuilds the workbook. Recalculated in Excel (a copy outside
OneDrive, closed without saving): **0 formula errors** in 2,511 formulas before 4b and in
3,047 after (the "~1,032" of the task list predates the 08/10 audit, which added the
read-assignment tabs). Every value of the expected table is reproduced, and "projects where
present" equals `n_studies_present` of `outputs/tfidf_vs_permutation.csv` for all 134 phyla:

| phylum | variance | SD | mean of project means | projects where present |
|---|---|---|---|---|
| Firmicutes | 0.0379 | 19.5% | 42.9% | 92 |
| Proteobacteria | 0.0279 | 16.7% | 19.9% | 96 |
| Unassigned | 0.0246 | 15.7% | 4.5% | 73 |
| Bacteroidota | 0.0144 | 12.0% | 15.3% | 92 |
| Actinobacteriota | 0.0084 | 9.2% | 11.3% | 92 |

The round-4 table `outputs/phylum_spread_vs_importance.csv` uses only the 87 projects with ≥ 40
samples (the study-control set), so its SDs differ slightly: Firmicutes 19.5% (96) vs 19.2%
(87), Proteobacteria 16.7% vs 16.6%, Bacteroidota 12.0% vs 12.1%, Actinobacteriota 9.2% vs
9.4% (`outputs/variance_by_taxon_summary.json`).

**4b. The tab now also has** (as formulas, so they recompute if a project column is
removed) the coefficient of variation (SD / mean), the range (max − min) and the rank of
each phylum by variance and by CV, plus two value columns with the share of the variation
explained by body site (η², with and without the low-quality studies, from 4c). A note under
the tab and a paragraph in "Notes" explain why: the variance grows with abundance, so the
abundant phyla always top it, while the CV compares phyla of different sizes. Among the 5
phyla with the largest variance, **Unassigned has by far the largest CV (3.46: mean 4.5%,
SD 15.7%; the other four 0.45–0.84)**: it is near zero in most projects and very high in a
few. Over all phyla it is not the top: rare phyla seen in few projects have larger CVs
(Vertebrata 8.6 in 14 projects, Basidiomycota 8.1 in 11), and the 22 phyla seen in a single
project all have CV = √96 ≈ 9.8 by construction.

**4c. How much of it is body site.** `experiments/variance_by_taxon.py` →
`outputs/variance_by_taxon.csv`, `outputs/variance_by_taxon_summary.json` and
`outputs/round5/fig_variance_by_taxon.png` (SD across projects against the mean, log axes,
colour = η²). η² is computed as in `abundance_by_body_site.py`: SS between body sites / SS
total over the (study, body site) means with ≥ 5 samples, every pair weighted equally. It
reproduces the round-3 values exactly (Firmicutes 0.1273, Proteobacteria 0.1400, Bacteroidota
0.3244, without the low-quality studies). Note that it decomposes the variation among
(study, body site) means, not the project means of the workbook tab, which mix body sites.

Top 10 phyla by variance:

| phylum | variance | SD | mean | CV | projects present | η² body site | η² without low-quality |
|---|---|---|---|---|---|---|---|
| Firmicutes | 0.0379 | 19.5% | 42.87% | 0.45 | 92 | 0.12 | 0.13 |
| Proteobacteria | 0.0279 | 16.7% | 19.92% | 0.84 | 96 | 0.09 | 0.14 |
| Unassigned (no domain) | 0.0246 | 15.7% | 4.53% | 3.46 | 73 | 0.08 | 0.09 |
| Bacteroidota | 0.0144 | 12.0% | 15.35% | 0.78 | 92 | 0.27 | 0.32 |
| Actinobacteriota | 0.0084 | 9.2% | 11.25% | 0.82 | 92 | 0.30 | 0.30 |
| Fusobacteriota | 0.0009 | 3.0% | 2.23% | 1.36 | 92 | 0.46 | 0.49 |
| Eukaryota, no phylum | 0.0005 | 2.3% | 0.44% | 5.23 | 41 | 0.07 | 0.07 |
| Campylobacterota | 0.0003 | 1.8% | 0.76% | 2.36 | 87 | 0.03 | 0.03 |
| Bacteria, no phylum | 0.0002 | 1.4% | 0.47% | 3.06 | 96 | 0.05 | 0.02 |
| Cyanobacteria | 0.0002 | 1.4% | 0.42% | 3.21 | 90 | 0.11 | 0.11 |

Top 10 phyla by CV, among those present in ≥ 10 projects:

| phylum | variance | SD | mean | CV | projects present | η² body site | η² without low-quality |
|---|---|---|---|---|---|---|---|
| Vertebrata | 0.0000 | 0.1% | 0.01% | 8.64 | 14 | 0.06 | 0.06 |
| Basidiomycota | 0.0000 | 0.1% | 0.01% | 8.14 | 11 | 0.05 | 0.05 |
| Dadabacteria | 0.0000 | 0.0% | 0.00% | 7.97 | 10 | 0.06 | 0.06 |
| Sva0485 | 0.0000 | 0.0% | 0.00% | 7.31 | 12 | 0.02 | 0.02 |
| MBNT15 | 0.0000 | 0.0% | 0.00% | 7.29 | 16 | 0.01 | 0.01 |
| Entotheonellaeota | 0.0000 | 0.0% | 0.00% | 6.66 | 14 | 0.02 | 0.02 |
| Bdellovibrionota | 0.0000 | 0.2% | 0.03% | 6.40 | 61 | 0.06 | 0.06 |
| Thermotogota | 0.0000 | 0.0% | 0.00% | 5.87 | 15 | 0.07 | 0.10 |
| Halobacterota | 0.0000 | 0.0% | 0.00% | 5.60 | 26 | 0.01 | 0.01 |
| Cnidaria | 0.0001 | 0.9% | 0.17% | 5.36 | 29 | 0.05 | 0.02 |

- **Actinobacteriota (her hypothesis): partly confirmed.** Body site explains η² = **0.30** of
  its variation: the highest of the five abundant phyla with every study (Bacteroidota 0.27),
  second to Bacteroidota without the low-quality studies (0.30 vs 0.32). The direction is the
  one she expected: median 24.1% in skin vs
  4.9% in gut (Urogenital 15.3%, Nasal 11.8%, Oral 9.4%, LowerAirway 6.9%). But 70% of the
  variation is between projects within the same body site, so body site is a real part of the
  answer, not the whole of it.
- Firmicutes, Proteobacteria and Unassigned vary mostly **between projects within a site**
  (η² 0.08–0.14); the phyla where body site dominates are smaller ones, Fusobacteriota
  (0.46–0.49) and Patescibacteria (0.41). The high-CV phyla are rare taxa found in a handful of
  projects, with η² ≤ 0.10: project-specific (contaminants or off-target), not body-site
  signal.
- At genus (the 50 most abundant named genera), the high-variance genera split in two:
  body-site genera (*Lactobacillus* η² 0.44, *Staphylococcus* 0.54, *Bacteroides* 0.44,
  *Streptococcus* 0.39) and two project-specific ones with η² ≈ 0.03–0.05: *Lysobacter*
  (CV 9.0, mean of project means 1.0% but up to 88.9% in one project) and the mitochondria
  column (CV 3.3; Task 8).

### Task 8 — Eukaryota and fungi: where do they come from?

`experiments/eukaryota_origin.py` → `outputs/eukaryota_origin.csv` (taxon group × all /
variable region / body site: samples, studies, prevalence, mean per-sample relative abundance,
pooled share of reads), `outputs/fungi_by_study.csv`, `outputs/eukaryota_origin_summary.json`.
Modelled samples, 96 studies.

- **Mitochondria are not Eukaryota in SILVA 138.** They have their own genus column inside
  Bacteria (`…p__Proteobacteria;c__Alphaproteobacteria;o__Rickettsiales;f__Mitochondria;
  g__Mitochondria`); chloroplasts sit inside Cyanobacteria (`…o__Chloroplast;…`). Mitochondrial
  16S therefore cannot be what is labelled `d__Eukaryota`.
- **The two follow different variable regions.** Pooled share of reads:

| region | studies | samples | all Eukaryota | Eukaryota, no phylum | mitochondria | chloroplast |
|---|---|---|---|---|---|---|
| V4 | 24 | 36,280 | 1.23% | 1.20% | 0.09% | 0.20% |
| V3-V4 | 50 | 6,402 | 0.80% | 0.47% | 1.77% | 0.23% |
| V4-V5 | 4 | 809 | 0.016% | 0.001% | 0.50% | 0.85% |
| V3-V5 | 2 | 330 | 0.05% | 0.001% | 0.01% | 0.05% |
| V1-V2 | 3 | 716 | 0.000% | 0.000% | 0.003% | 0.03% |
| unknown | 13 | 2,845 | 0.03% | 0.03% | 2.61% | 0.28% |

  Eukaryota peak in V4 and are absent in V1-V2, which fits 18S rRNA amplified off-target by the
  V4 primers (the round-2 observation). Mitochondria are highest in V3-V4 and almost absent in
  V4: the opposite pattern.
- **But they go together across studies** (Spearman ρ = 0.54 between a study's share of
  eukaryotic and of mitochondrial reads, 96 studies, p = 1 × 10⁻⁸), and both are highest in
  host-rich, low-biomass sites: lower airway (Eukaryota 1.95%, mitochondria 2.16%) and nasal
  (mitochondria 1.94%). The simplest reading: both come from **host DNA** (host 18S labelled
  Eukaryota, host mitochondrial 16S labelled Mitochondria), in proportions set by the primers.
- Overall, 1.01% of the reads are eukaryotic, and 92% of those (0.93% of all reads) have no
  phylum (`d__Eukaryota;__`). The largest assigned eukaryotic phylum is Cnidaria (0.06%; almost
  all of it in the low-quality studies, see the 08/10 TF-IDF audit note), then Basidiomycota
  (0.016%).
- **Fungi are rare:** 0.019% of all reads, in 12 of the 96 studies, mostly Basidiomycota
  (top phylum in 10 of the 12). 96.7% of the fungal reads come from the American Gut Project
  (V4). The highest shares are OVAR-SE-2024 (2.9%, 7 urogenital samples) and SHAM-DE-2023
  (0.16%, skin, 81% of samples). Skin is the site where fungi are most often detected (32% of
  skin samples; the common skin yeast *Malassezia* is a basidiomycete). With 16S primers this is
  off-target amplification, so it says little about how much fungus is really there.
- **Caveat:** region and laboratory go together (each study uses one protocol), so a region
  effect cannot be separated from a study effect; V4 is dominated by the American Gut Project
  (all V4: 30,817 of the 36,280 V4 samples) and V1-V2 has only 3 studies.

### Task 7 — autoencoder implementation

`experiments/dl_denoise_prototype.py` (round 4) and `experiments/dl_extended.py` (round 5);
schematic in `outputs/round5/fig_autoencoder_variants.png`.

**There is no diffusion model here.** The automatic meeting summary called it a "diffusion
autoencoder"; what exists are three ordinary, deterministic autoencoders (no noise schedule,
no denoising steps, no variational KL term). It is not scDifformer's method. "scVI-style"
refers only to one idea borrowed from scVI: giving the decoder the batch (here, the study).

- **Input.** All 4,593 genera of every PRIME sample with counts: 52,826 samples from 111
  studies, including body sites we do not model and `Other`, with **no body-site label**
  (`outputs_dl/data_inventory.csv`). Each sample is transformed to log1p(counts / depth ×
  10⁴).
- **Architecture** (PyTorch, CPU). Encoder 4,593 → 512 → 128 → 32 (ReLU, dropout 0.1 after
  the first layer); latent z of 32 dimensions; decoder mirrored, 32 → 128 → 512 → 4,593 (ReLU,
  linear output). About 4.85 million parameters.
- **Loss:** mean squared error between the reconstruction and the transformed input.
- **M0, plain:** only the reconstruction loss.
- **M1, study adversary (DANN-style):** a small network (32 → 128 → number of studies) tries to
  predict the study from z (cross-entropy). A gradient-reversal layer between z and the
  adversary multiplies the gradient reaching the encoder by −λ, so the encoder learns to make
  the study unpredictable. Round 4 used λ = 0.3 and 1; round 5 uses λ = 0.03 with a linear
  warm-up over the first 10 epochs, and a site-conditional version where the adversary also
  receives the body site (one-hot) and must guess the study given the site.
- **M2, study-conditioned decoder:** the study one-hot (111 studies) is concatenated to z at
  the decoder input. The decoder can then explain the study-specific part of the profile from
  the label, so z does not need to carry it. The encoder only ever sees counts, so it can embed
  a study it has never seen.
- **Training:** Adam, learning rate 10⁻³, batch 512, 30 epochs, seed 42 (round 4) or 0–4
  (round 5); about 9 s per epoch and 4.5 min per model, peak memory ~3.4 GB
  (`outputs_dl/dl_results.csv`).
- **Evaluation:** z of the 47,382 labelled samples goes into the same random forest (200 trees,
  balanced classes) and the same LOPO / mixed 5-fold / study control as every other experiment
  (`ablation_unassigned.run_condition` → `validate.py`).
- **Caveats.**
  - Pre-training is transductive: it sees the counts (and, for M1/M2, the study id) of the
    studies LOPO later holds out, never their body-site labels. The site-conditional adversary
    does see body-site labels of every sample, so its LOPO is not honest.
  - MSE on log-transformed abundances, not a count likelihood (scVI uses a negative binomial).
  - Removing study information also removes body-site information where the two are confounded
    (65 of the 96 studies sample a single body site).

### Task 5 — extended tests of the study-conditioned decoder (M2)

`experiments/dl_extended.py` → `outputs_dl/round5/` (`dl_runs.csv` one row per run,
`dl_summary.csv` mean ± SD per configuration, `dl_paired.csv` / `dl_paired_summary.csv`
differences paired by seed, `dl_training_log.csv`). The model code is the round-4 autoencoder
with its sizes as parameters; with the default sizes it builds the same layers and, for the
same seed, the same initial weights. 24 runs, about 17 min each (4.3 min of training at 30
epochs, 12–13 min of evaluation). Pipeline default data (no unassigned filter): pre-training on
52,826 samples, evaluation on the 47,382 labelled ones.

A seed sets the network (initialisation, batch order) and the evaluation (random-forest seed
and the folds of the mixed 5-fold and the study control). Raw genus (A) and ablation B were
run with the same seeds 0–4 (`experiments/ablation_seeds.py --rank genus --seeds 0 1 2 3 4
--out-dir ./outputs_seeds_round5`; seeds 0–2 reused from the round-4 checkpoint), so every
comparison below is paired by seed.

| representation | seeds | LOPO | macro-F1 | mixed | gap | study control |
|---|---|---|---|---|---|---|
| raw genus (A) | 5 | 0.626 ± 0.001 | 0.610 ± 0.002 | 0.808 ± 0.001 | 0.183 ± 0.002 | 0.896 ± 0.001 |
| ablation B (no `;__`) | 5 | 0.629 ± 0.002 | 0.627 ± 0.002 | 0.795 ± 0.002 | 0.166 ± 0.003 | 0.871 ± 0.001 |
| M0 plain, latent 32, 30 epochs | 5 | 0.624 ± 0.005 | 0.625 ± 0.006 | 0.810 ± 0.005 | 0.186 ± 0.009 | 0.878 ± 0.001 |
| **M2, latent 32, 30 epochs** | 5 | 0.623 ± 0.004 | 0.626 ± 0.004 | 0.781 ± 0.002 | 0.158 ± 0.003 | 0.847 ± 0.001 |
| M2, latent 16 | 3 | 0.638 ± 0.009 | 0.640 ± 0.010 | 0.790 ± 0.006 | 0.153 ± 0.005 | 0.843 ± 0.005 |
| M2, latent 64 | 3 | 0.614 ± 0.006 | 0.619 ± 0.007 | 0.775 ± 0.001 | 0.161 ± 0.006 | 0.837 ± 0.003 |
| M2, 60 epochs | 3 | 0.621 ± 0.005 | 0.625 ± 0.006 | 0.776 ± 0.004 | 0.155 ± 0.009 | 0.835 ± 0.002 |
| M2, 100 epochs | 3 | 0.616 ± 0.006 | 0.624 ± 0.007 | 0.769 ± 0.003 | 0.153 ± 0.009 | 0.824 ± 0.002 |
| M1, λ = 0.03 with warm-up ‡ | 1 | 0.625 | 0.613 | 0.707 | 0.083 | 0.751 |
| M1, site-conditional adversary ‡ § | 1 | 0.625 | 0.618 | 0.722 | 0.098 | 0.743 |

‡ unstable training (see below). § not an honest LOPO: the adversary saw the body site of every
sample, including those of the held-out studies.

Differences paired by seed (M2 = latent 32, 30 epochs; 5 seeds):

| comparison | metric | mean ± SD | seeds where M2 is better | paired t p |
|---|---|---|---|---|
| M2 − M0 | LOPO | −0.0009 ± 0.0069 | 2/5 | 0.79 |
| M2 − M0 | gap | −0.0277 ± 0.0095 | 5/5 | 0.003 |
| M2 − M0 | study control | −0.0312 ± 0.0013 | 5/5 | < 10⁻⁴ |
| M2 − A | LOPO | −0.0025 ± 0.0038 | 1/5 | 0.22 |
| M2 − A | macro-F1 | +0.0159 ± 0.0040 | 5/5 | 0.0008 |
| M2 − A | gap | −0.0246 ± 0.0036 | 5/5 | 0.0001 |
| M2 − A | study control | −0.0495 ± 0.0010 | 5/5 | < 10⁻⁴ |
| M2 − B | LOPO | −0.0056 ± 0.0036 | 0/5 | 0.025 |
| M2 − B | gap | −0.0079 ± 0.0035 | 5/5 | 0.008 |
| M2 − B | study control | −0.0241 ± 0.0017 | 5/5 | < 10⁻⁴ |

**The central question: is the ~5-point drop in the study control larger than the seed noise,
and does LOPO hold?** Yes on both counts.

- The drop against raw genus is **−0.050 ± 0.001**, the same in all 5 seeds; the seed SD of
  the study control is 0.001 for both, so the drop is about 50 times the noise. About 3.1
  points of it come from the study-conditioned decoder itself (M2 − M0, 5/5 seeds); the plain
  autoencoder already removes 1.8 points (M0 0.878 vs A 0.896).
- LOPO holds: −0.0025 ± 0.004 against raw genus (p = 0.22), while macro-F1 goes up by 0.016 in
  every seed. Against ablation B, M2 removes 2.4 more points of study control but is 0.006
  lower on LOPO (B better in all 5 seeds). So M2 removes more study information than deleting
  the unassigned columns, without improving the body-site score.
- **Longer training** keeps lowering the study control (0.847 → 0.835 → 0.824 at 30 / 60 /
  100 epochs), with a slight loss of LOPO (0.623 → 0.621 → 0.616).
- **A smaller latent (16) gave the best LOPO of the round, 0.638 ± 0.009**, above raw genus in
  each of its 3 seeds (+0.023, +0.008, +0.005) and above B in each (+0.022, +0.004, +0.004),
  with a study control of 0.843. This is exploratory: 3 seeds, and choosing 16 because it scored
  best on LOPO would be tuning on the test. Task 6 asks the same question without looking at
  LOPO. A larger latent (64) does worse (0.614).
- **The gentle adversary (M1, λ = 0.03 with warm-up) kept LOPO at 0.625** and cut the study
  control to 0.751, where λ = 0.3 / 1 in round 4 had collapsed LOPO to 0.43. But the training is
  **unstable**: the adversary's cross-entropy swings to 100–600 (chance is ln 111 ≈ 4.7), i.e.
  the encoder pushes the latent to values where the adversary is confidently wrong, and the
  reconstruction error stays at 0.13–0.17 against 0.03 for M0/M2 (`dl_training_log.csv`).
  One seed, an unstable optimum: a lead, not a result. A stable version would need a different
  adversarial loss (e.g. matching a uniform prediction instead of maximising the
  cross-entropy). The site-conditional adversary behaves the same (LOPO 0.625, control 0.743)
  and is not an honest LOPO.
- Same caveat as round 4: pre-training is transductive (it sees the counts and study ids of the
  held-out studies, never their body-site labels).

### Task 6 — hyperparameter search for M2 with Optuna

`experiments/optuna_m2.py` → `outputs_optuna/` (`study_split.csv`, `optuna.db`, `trials.csv`,
`pareto.csv`, `final_eval.csv`, `run_info.json`) and `outputs/round5/fig_optuna_pareto.png`.
Optuna 5.0.0.

**Design: the search never sees the LOPO it is judged on.**

1. **Split once, before the first trial** (seed 42, stratified by each study's dominant body
   site): 29 **tuning** studies (5,540 labelled samples) and 67 **evaluation** studies (41,842).
   Every body site keeps ≥ 3 tuning and ≥ 6 evaluation studies (`study_split.csv`); the American
   Gut Project fell in evaluation.
2. **Each trial** trains M2 on the 5,716 samples of the tuning studies only and scores its
   latent on the tuning studies only, with a light random forest (100 trees): body-site balanced
   accuracy by GroupKFold(5) over studies (maximise), and study-identification accuracy with
   `validate.project_control` (3-fold, studies with ≥ 40 samples; minimise).
3. **Search:** `GPSampler` (Gaussian-process Bayesian optimisation, multi-objective), 10 random
   start-up trials, seed 42, no pruning, SQLite storage. Space: latent 8–128 (log), widths
   256/512/1024 and 64/128/256, learning rate 10⁻⁴–3·10⁻³ (log), 20–100 epochs, dropout 0–0.3,
   batch 256/512/1024, input log1p(CP10k) / log1p(CP10k) standardised / relative abundance.
   **36 trials in 27 min** (median 0.6 min each; `run_info.json`); 8 on the Pareto front.
4. **Final evaluation, once:** three Pareto points (best body site, lowest study accuracy, and
   the knee, closest to the ideal after scaling both objectives to [0, 1]) retrained on every
   sample like the standard M2, then the full LOPO / mixed / study control on the evaluation
   studies only, next to the standard M2, M0 and raw genus on the same studies. Seed 42; the
   results are checkpointed, so a rerun reads them back instead of evaluating again.

**What the search found** (`trials.csv`). After the start-up trials the GP moved almost entirely
to the **relative-abundance input** (25 of the 26 guided trials), which lowers the study
accuracy on the tuning studies from 0.80–0.92 (log1p inputs) to 0.54–0.73, but never raises
body site: the best body-site trial (0.521) is a random start-up trial with the default log1p
input. 21 of the 26 guided trials sit at the top of the learning-rate range and 18 at the top
of the dropout range, so the search space was probably too narrow on those two.

**Final evaluation** (`final_eval.csv`; 67 evaluation studies, 65 of them held out by LOPO,
41,842 samples; one seed):

| model | latent | input | LOPO | macro-F1 | mixed | gap | study control |
|---|---|---|---|---|---|---|---|
| raw genus | 4,593 genera | counts | 0.599 | 0.570 | 0.814 | 0.215 | 0.913 |
| M0, standard | 32 | log1p | 0.599 | 0.596 | 0.813 | 0.215 | 0.901 |
| M2, standard | 32 | log1p | 0.584 | 0.585 | 0.794 | 0.210 | 0.877 |
| M2, Pareto: best body site (trial 0) | 22 | log1p | 0.578 | 0.585 | 0.738 | 0.160 | 0.847 |
| M2, Pareto: lowest study accuracy (trial 14) | 20 | relative | 0.563 | 0.551 | 0.679 | 0.115 | 0.811 |
| M2, Pareto: knee (trial 15) | 83 | relative | 0.554 | 0.545 | 0.673 | 0.118 | 0.806 |

**Reading.**

- The trade-off seen on the tuning studies carries over to the evaluation studies: the tuned
  configurations remove more study information (study control down to 0.806, from 0.877 for the
  standard M2 and 0.913 for raw genus), and **every step down in the study control costs LOPO**
  (−0.006 to −0.030 against the standard M2, −0.021 to −0.045 against raw genus). None
  generalises body site better. This is the study ↔ body-site confound again: on these data,
  removing more study signal also removes body-site signal.
- So the tuning confirms the hand-picked M2 rather than improving on it. Its best body-site
  point is close to the default architecture (log1p input, latent 22, 70 epochs) and scores
  slightly below the standard M2 on LOPO (0.578 vs 0.584).
- On these 67 studies, with one seed, the standard M2 is 0.015 below raw genus and M0 on LOPO.
  On all 96 studies with 5 paired seeds the same gap was −0.0025 and not significant (Task 5).
  Single-seed differences under ~0.01 are within noise here; the 0.03–0.045 drops of the two
  relative-input points are not.
- The scores are lower than on 96 studies (raw genus 0.599 vs 0.626) because LOPO trains on 66
  studies instead of 95 and is scored on a different set; compare only within this table.
- Caveats: one seed per configuration in the final evaluation; the internal objective is noisy
  (body-site accuracy 0.39–0.52 on only 29 studies); pre-training in the final evaluation is
  transductive, as for every autoencoder here.

**Second sampler (BoTorch).** The same 36-trial search with `BoTorchSampler` (optuna-integration;
qLogEHVI acquisition), on the same split and with the same 10 random start-up trials, as a
separate study in the same database (`trials.csv`, `sampler = botorch`;
`outputs/round5/fig_optuna_pareto_botorch.png`; 40 min of trials). It explored the log1p input
more (8 of its 26 guided trials vs 1 for the GP) and found a slightly better body-site point on
the tuning studies (0.532, log1p, latent 24, 70 epochs, vs 0.521), while its low-study end used
the relative input with the smallest latent (8). The two fronts cover about the same area
(hypervolume 0.047 vs 0.050 for the GP, reference point body site 0.38 / study 0.95), and both
split into the same two groups: log1p inputs with better body site and high study accuracy,
relative inputs with low study accuracy and lower body site. As planned, only the GP study went
to the final evaluation, so the evaluation studies were looked at once.

## Round 6 (27/10 meeting): the model on other databases

For the meeting before 10/11 the only request is to test the model on other databases. Task 0
(points to confirm), Tasks 1–5, 8 and 9–14 and the region in M2's decoder move to the following
meeting (`TAREFAS_rodada6.md`). What each database offers and what is missing, with the survey of
other candidates, is in `datasets_comparison.md`. Two databases were run: the Compendium (gut only,
so world region is the target) and curatedMetagenomicData (body site), read in Python without R.
This delivery tests the current model only (A, M0, M2); the scDifformer methods are in Round 7, for
the following meeting.

### The Human Microbiome Compendium

`experiments/compendium_load.py`, `experiments/compendium_model.py` →
`outputs/round6/compendium/`. Abdill et al., Cell 2025; Zenodo record 22035984, v1.1.2. It is
never merged with PRIME.

**Design.** The Compendium is gut only, so **body-site LOPO cannot be measured**. It does have the
BioProject of every sample, so the structure of the PRIME test is kept, with UN SDG world region
as the target:

| | PRIME, round 5 | Compendium, here |
|---|---|---|
| Target | body site, 6 classes | world region, 7 classes (chance 0.143) |
| Held out | one project at a time | 10 folds by project (`GroupKFold`), never in train and test together |
| Fingerprint | predict the project | predict the project, the country and the region |
| M2 decoder sees | project | project |
| Pre-training | all samples, no labels | 93,612 samples, 326 projects, no region labels |
| Scored | 47,382 samples, 96 projects | 37,492 samples, 275 projects, at most 200 per project |

The architecture and training are the round 5 defaults (`dl_extended`: latent 32, 30 epochs, MSE on
log1p(counts / depth × 10⁴)), with the same random forest and 5 paired seeds. Unknown regions and
Oceania (1 project) are not scored. Pre-training is transductive, as in round 5. The 12 projects
with fewer than 25 scored samples train but are not scored, so the LOPO metrics cover 37,378
samples and 263 projects. Country in new projects uses the 16 countries with ≥ 5 projects.

**Filters** (`filter_steps.csv`): ≥ 10,000 reads, ≤ 10% of reads with no phylum, and taxa with
≥ 1,000 reads in ≥ 100 samples, all from the paper, then ours: project `sample_type` exactly
"stool". 168,464 samples and 4,680 taxa become 93,612 and 1,466. The no-phylum filter removes
30,058 samples here against 943 in the preprint. The cause is not confirmed
(`datasets_comparison.md`).

*Note added in round 7: M0 and M2 did not reproduce on rerun. M2 − A is LOPO −0.010, not −0.015, with
the same direction. See "Round 7", Checks.*

**Results** (`model_summary.csv`, `model_paired.csv`, `model_per_region.csv`; mean of 5 seeds;
LOPO ± SD):

| representation | LOPO region | macro-F1 | mixed | gap | study control | country control | region control | LOPO country |
|---|---|---|---|---|---|---|---|---|
| A, raw genus | 0.245 ± 0.001 | 0.263 | 0.415 | 0.170 | 0.774 | 0.625 | 0.787 | 0.113 |
| M0, plain | 0.251 ± 0.009 | 0.270 | 0.392 | 0.142 | 0.565 | 0.566 | 0.777 | 0.110 |
| M2, conditioned | 0.230 ± 0.004 | 0.246 | 0.346 | 0.116 | 0.507 | 0.510 | 0.755 | 0.091 |

Levels to read these against: LOPO region 0.143 (1/7); study control 0.004; region control 0.665,
the share of the largest region; country control about 0.35, the share of the US; LOPO country
0.063 (1/16). LOPO and mixed are balanced accuracy; the three controls are plain accuracy, with
projects mixed across folds.

| paired difference | LOPO region | macro-F1 | mixed | gap | study control |
|---|---|---|---|---|---|
| M2 − A | −0.015 (p = 0.0008; 0 of 5 seeds better) | −0.018 (p = 0.002; 0 of 5) | −0.069 | −0.053 (5 of 5) | −0.267 (5 of 5) |
| M2 − M0 | −0.021 (p = 0.013; 0 of 5) | −0.025 (p = 0.016; 0 of 5) | −0.046 | −0.025 (5 of 5) | −0.058 (5 of 5) |
| M0 − A | +0.006 (p = 0.24; 4 of 5) | +0.007 (p = 0.21; 4 of 5) | −0.023 | −0.028 (5 of 5) | −0.209 (5 of 5) |

Recall per region, mean of 5 seeds:

| region (scored samples, projects) | A | M0 | M2 |
|---|---|---|---|
| Europe and Northern America (24,951, 188) | 0.994 | 0.990 | 0.991 |
| Sub-Saharan Africa (2,195, 18) | 0.374 | 0.349 | 0.292 |
| Central and Southern Asia (1,614, 11) | 0.282 | 0.319 | 0.255 |
| Eastern and South-Eastern Asia (5,981, 48) | 0.065 | 0.091 | 0.068 |
| Latin America and the Caribbean (724, 8) | 0.000 | 0.004 | 0.002 |
| Australia/New Zealand (1,194, 10) | 0.000 | 0.000 | 0.000 |
| Northern Africa and Western Asia (833, 6) | 0.000 | 0.000 | 0.000 |

**Negative control** (`negative_control.csv`). With the regions reassigned between projects, LOPO
falls to 0.141–0.142 for A and M2 (2 seeds), against chance 0.143, so the evaluation does not leak
across projects. Shuffling within a project, as first planned, would do nothing: 265 of the 275
scored projects have a single region.

**Reading.**

- **Region in a new project is predicted weakly.** LOPO is above chance and above the negative
  control, but most of the score is the largest class: Europe and Northern America has recall
  0.99, while three regions are at or near 0. Those three are the classes with the fewest samples,
  even though the forest uses balanced class weights.
- **M2 does not help here.** It is worse than raw genus and M0 on LOPO and macro-F1 in all 5 seeds.
  Its smaller gap comes from the mixed score falling more than LOPO, not from LOPO rising.
- **Most of the fall in the study fingerprint is not the conditioning.** Of the −0.267 of M2 − A,
  −0.209 is already there in M0, the plain autoencoder compressing to 32 dimensions; the
  conditioned decoder adds −0.058. In PRIME the total was −0.050 and the conditioned decoder gave
  −0.031.
- **Same direction as PRIME, with a real cost this time.** M2 lowers the fingerprint in both, and
  raises LOPO in neither. On PRIME its LOPO loss against raw genus is not significant (−0.003,
  p = 0.22) and macro-F1 rises 0.016; here LOPO falls 0.015 and macro-F1 falls 0.018. Across the
  two databases compare only the direction: the target, the classes and the fold scheme all differ.
- **This test is not a fair trial of M2 on body site.** Region is almost a property of the project,
  and M2's decoder receives the project, so removing project information may remove region by
  construction. That is our explanation, not something this test isolates. It is also why the
  result says nothing direct about body site, which varies within some projects. That question
  needs a database with several body sites (`datasets_comparison.md`).

**Caveats.**

- Region and project are confounded, so a correct region in a new project mixes biology with
  regional protocol. This test cannot separate them.
- The paired p-values use 5 seeds on fixed folds and fixed samples. They measure training noise,
  not variation between projects, so they are not evidence that the result would hold on other
  projects.
- 10 folds by project are not one project at a time, so each model trains on about 90% of the
  projects rather than all but one.
- `sample_type` is set per project, and "stool" was our choice. The sample filters are not fully
  reconciled with the paper's counts.
- The Cell Methods were not read (cell.com refused the request): the filters come from the preprint
  and the repository, so Task 7's summary of the article is not done.

### curatedMetagenomicData

`experiments/curated_load.py`, `experiments/curated_model.py` → `outputs/round6/curated/` (the
table built by the loader is in `outputs/round7/curated/`). Waldron lab; shotgun, MetaPhlAn3, all
studies reprocessed uniformly. Never merged with PRIME or the Compendium, and not comparable taxon
by taxon with 16S.

**Access.** The package serves R objects through ExperimentHub. No R was installed: the sample
metadata (`sampleMetadata.rda`, devel branch of the package repository) and the newest
relative-abundance file of each study (`.rda` matrices, 93 files, 14 MB) were read with the Python
`rdata` package. Genus rows are the MetaPhlAn clades that stop at genus.

**Design.** The same test as PRIME in round 5: body site, one study held out at a time, A, M0 and M2
with the round 5 defaults, 5 paired seeds. Differences from PRIME:

- **Input:** relative abundance in percent, not counts. A uses it directly; M0 and M2 use
  log1p(abundance / total × 10⁴), as on PRIME.
- **Few body sites:** only stool (21,026 samples, 86 studies), oral cavity (857, 9) and skin (504, 6)
  have ≥ 5 studies, so there are 3 classes (chance 0.333), against 6 on PRIME. Vagina (3 studies),
  nasal cavity (1) and milk (1) are used in pre-training only.
- **Imbalanced:** 94% of the scored samples are stool.
- **Size:** 22,584 samples and 555 genera in pre-training; 22,387 samples from 93 studies scored, 89
  of them held out (≥ 25 samples).

**Results** (`model_summary.csv`, `model_paired.csv`, `model_per_site.csv`; mean of 5 seeds; LOPO ±
SD):

| representation | LOPO body site | macro-F1 | mixed | gap | study control |
|---|---|---|---|---|---|
| A, raw genus | 0.939 ± 0.001 | 0.959 | 0.971 | 0.033 | 0.591 |
| M0, plain | 0.922 ± 0.007 | 0.951 | 0.966 | 0.043 | 0.494 |
| M2, conditioned | 0.920 ± 0.010 | 0.949 | 0.962 | 0.042 | 0.487 |

| paired | LOPO | macro-F1 | gap | study control |
|---|---|---|---|---|
| M2 − A | −0.019 (p = 0.015; 0 of 5 seeds better) | −0.010 (0 of 5) | +0.010 | −0.104 (5 of 5) |
| M2 − M0 | −0.003 (p = 0.68; 2 of 5) | −0.002 (2 of 5) | −0.001 | −0.007 (5 of 5) |
| M0 − A | −0.016 (p = 0.007; 0 of 5) | −0.008 (0 of 5) | +0.011 | −0.097 (5 of 5) |

Recall in new studies, mean of 5 seeds:

| | stool (20,966) | oral cavity (834) | skin (504) |
|---|---|---|---|
| A | 0.999 | 0.905 | 0.912 |
| M0 | 0.999 | 0.893 | 0.875 |
| M2 | 0.999 | 0.902 | 0.858 |

- **The evaluation does not leak.** With body sites reassigned between studies, LOPO is 0.332 (A)
  and 0.333 (M2), at chance (`negative_control.csv`).
- **Body site in a new study is predicted well here, by all three.** Every site is above 0.85 in
  recall. With three very different sites, this test is much easier than PRIME's six.
- **Neither autoencoder beats raw genus.** M0 and M2 lose LOPO and macro-F1 in all 5 seeds, and the
  loss is mostly on skin (M2 −0.054 against A).
- **Almost all of the fall in study control comes from compressing to 32 dimensions.** Of M2's
  −0.104 against raw genus, −0.097 is already there in M0; the conditioned decoder adds −0.007.
  On PRIME it added −0.031 and on the Compendium −0.058.

**Across the three databases** compare only directions: targets, classes and folds differ. In all
three M2 has the lowest study fingerprint and does not raise LOPO over raw genus. Its LOPO cost is
not significant on PRIME (−0.003), and is −0.015 on the Compendium (−0.010 on rerun, see Round 7)
and −0.019 here.

**Caveats.**

- Shotgun relative abundance, not 16S counts, so A here is not the same input as A on PRIME.
- Stool dominates: a model that only recognised stool would already score well on accuracy;
  balanced accuracy and per-site recall are what to read.
- Study control has no stated chance here, and its value (0.59 for raw genus against 0.90 on PRIME)
  is not comparable across databases: the number of studies per site and the sample sizes differ.
- The paired p-values measure training noise only, as on the Compendium.
- The metadata come from the package's devel branch, and the newest file of each study was used;
  the release used is in `meta.csv`.

## Round 7 (for the meeting after 10/11, not part of the round 6 delivery): methods from scDifformer

Three low-cost methods from Xiao et al., NAR 2026 (`scdifformer_notes.md`), tested on PRIME, the
Compendium and curatedMetagenomicData. Gail left these methods for the meeting after the round 6
delivery. `experiments/paper_methods.py`, `experiments/curated_load.py`,
`experiments/filter_fixed_folds.py` → `outputs/round7/<base>/`.

**In short.** None of the three helps on PRIME, the main body-site test. Rank encoding lowers LOPO on
all three databases. The outlier filter has no clear effect. Masking raises LOPO on the Compendium
and curatedMetagenomicData, but not on PRIME, and it raises study control in every arm. It is a lead
for retesting, not a method to adopt.

### Design

| condition | what changes | compared with |
|---|---|---|
| A_rank, M0_rank, M2_rank | Input is the rank of each detected taxon within its sample, scaled to (0, 1]; top = 1, zero stays zero, ties averaged | A, M0, M2 |
| A_rankmed | Ranks after dividing by depth and by the taxon's non-zero median (Geneformer's version). Median from all samples, no labels | A and A_rank |
| M0_mask, M2_mask | Each detected taxon hidden at the input with probability 0.15, per batch, during training. Loss is still the full profile. No masking when encoding | M0, M2 |
| A_filter | Samples beyond 3 SD of their project's mean depth or unassigned share removed, at evaluation only | A |

Five paired seeds (0–4). The verdict rule was fixed before running:

- **Helps:** LOPO rises in ≥ 4 of 5 seeds with mean > 0.005, or study control falls in ≥ 4 of 5 with
  mean < −0.005 and LOPO does not fall by more than 0.005.
- **Worse:** LOPO falls in ≥ 4 of 5 with mean < −0.005.
- **No clear effect:** anything else.

There are 8 comparisons per database, so one result in one database and one metric is only a lead.
The rule does not penalise study control rising when LOPO rises; the tables show it.

| | PRIME | Compendium | curatedMetagenomicData |
|---|---|---|---|
| Target | Body site, 6 classes (chance 0.167) | World region, 7 classes (chance 0.143) | Body site, 3 classes (chance 0.333) |
| Pre-training samples | 52,826, 111 projects | 93,612, 326 projects | 22,584, 93 projects |
| Scored samples | 47,382, 96 projects | 37,492, 275 projects | 22,387, 93 projects |
| Genera | 4,593 | 1,466 | 555 |
| Folds | One project at a time, 92 held out | 10 by project, at most 200 samples per project | One project at a time, 89 held out |
| Baselines | Round 5 files | A from round 6; M0 and M2 rerun (below) | Run here |
| Filter uses | Depth, unassigned share | Depth, no-phylum share | Depth only (`number_reads`) |
| Filter removes | 1,981 (4.2%), of which 1,480 from PRJEB11419 | 1,029 (2.7%) | 286 (1.3%) |

**curatedMetagenomicData** was read without R, using the Python `rdata` package (93 studies, 14 MB).
It is shotgun, MetaPhlAn3, in relative abundance rather than counts. Only stool (21,026 samples, 86
studies), oral cavity (857, 9) and skin (504, 6) have ≥ 5 studies, so it passes the design check at
the minimum of 3 sites, and 94% of the scored samples are stool. The databases are never merged.

### Results

Mean of 5 seeds; `summary.csv` in each folder. LOPO is balanced accuracy.

| | PRIME LOPO | PRIME study control | Compendium LOPO | Compendium study control | curated LOPO | curated study control |
|---|---|---|---|---|---|---|
| A | 0.626 | 0.896 | 0.245 | 0.774 | 0.939 | 0.591 |
| A_rank | 0.620 | 0.884 | 0.244 | 0.757 | 0.933 | 0.591 |
| A_rankmed | 0.619 | 0.886 | 0.246 | 0.766 | 0.937 | 0.594 |
| A_filter | 0.628 | 0.898 | 0.222 (0.242 with fixed folds) | 0.773 | 0.942 | 0.590 |
| M0 | 0.624 | 0.878 | 0.251 | 0.564 | 0.922 | 0.494 |
| M0_rank | 0.604 | 0.878 | 0.245 | 0.590 | 0.914 | 0.503 |
| M0_mask | 0.620 | 0.890 | 0.268 | 0.599 | 0.932 | 0.510 |
| M2 | 0.623 | 0.847 | 0.235 | 0.508 | 0.920 | 0.487 |
| M2_rank | 0.601 | 0.832 | 0.226 | 0.524 | 0.900 | 0.494 |
| M2_mask | 0.622 | 0.851 | 0.243 | 0.515 | 0.927 | 0.488 |

Paired differences (`paired.csv`, `verdict.csv`). In brackets: seeds with LOPO higher, and seeds with
study control lower.

| comparison | PRIME | Compendium | curatedMetagenomicData |
|---|---|---|---|
| A_rank − A | LOPO −0.0060 (0), study −0.0121 (5): **worse** | LOPO −0.0012 (1), study −0.0171 (5): **helps, study control** | LOPO −0.0058 (0), study −0.0004 (3): **worse** |
| M0_rank − M0 | −0.0197 (0), +0.0006 (1): **worse** | −0.0064 (1), +0.0252 (0): **worse** | −0.0081 (1), +0.0088 (0): **worse** |
| M2_rank − M2 | −0.0222 (0), −0.0151 (5): **worse** | −0.0088 (1), +0.0162 (0): **worse** | −0.0191 (0), +0.0063 (0): **worse** |
| A_rankmed − A | −0.0064 (0), −0.0105 (5): **worse** | +0.0006 (2), −0.0086 (5): **helps, study control** | −0.0015 (1), +0.0033 (0): no clear effect |
| A_rankmed − A_rank | −0.0004 (2), +0.0015 (0): no clear effect | +0.0018 (5), +0.0085 (0): no clear effect | +0.0043 (4), +0.0037 (0): no clear effect |
| M0_mask − M0 | −0.0040 (2), +0.0121 (0): no clear effect | +0.0169 (5), +0.0342 (0): **helps, LOPO** | +0.0093 (5), +0.0164 (0): **helps, LOPO** |
| M2_mask − M2 | −0.0016 (2), +0.0041 (0): no clear effect | +0.0075 (5), +0.0072 (1): **helps, LOPO** | +0.0075 (4), +0.0011 (1): **helps, LOPO** |
| A_filter − A | +0.0027 (5), +0.0024 (0): no clear effect | −0.0226 (0), −0.0011 (4): worse as run; **no clear effect with fixed folds** (−0.0028, 0 of 5) | +0.0030 (5), −0.0014 (3): no clear effect |

### Reading

- **Rank encoding: do not adopt.** LOPO falls in all 9 arms, and in 8 of the 9 the fall is above
  0.005 (A on the Compendium is −0.0012). The largest falls are in the autoencoders. Its only gain is a lower study control on raw genus, which on PRIME comes with a LOPO
  loss. Without a LOPO loss it appears only on the Compendium, where region and project are
  confounded. The median version is not better than plain ranks by the rule.
- **Outlier filter: no reason to add it.** The small rises on PRIME and curatedMetagenomicData are
  below the threshold, and the samples scored differ between the arms, so they mix the filter with
  the change in the test set.
- **Masking: a lead, not a recommendation.**
  - It helps LOPO on two databases and has no clear effect on PRIME, which has the most body sites
    and is the test we care about most (M0 −0.004, M2 −0.002; not distinguishable from training
    noise).
  - Study control rises in all 6 arms, by +0.001 to +0.034, so masking does not remove study signal.
    The latent keeps more information overall: the mixed score rises too.
  - The gap widens on PRIME (M0 +0.020, M2 +0.010) and the Compendium (+0.026, +0.009), and narrows
    only on curatedMetagenomicData (−0.007, −0.004).
  - On PRIME and curatedMetagenomicData the masked models are still not above raw genus (M0_mask − A:
    −0.006 and −0.007 in means). On the Compendium M0_mask is above it (+0.023), with the region
    confound.

### Checks

**Baselines (`reproduction.csv`, seed 0).** Rerun on the round 7 code against the saved runs:

| | LOPO, saved → now | study control, saved → now |
|---|---|---|
| PRIME A | 0.6257 → 0.6257 | 0.8966 → 0.8966 |
| PRIME M0 | 0.6221 → 0.6221 | 0.8796 → 0.8796 |
| PRIME M2 | 0.6199 → 0.6199 | 0.8472 → 0.8472 |
| Compendium A | 0.2464 → 0.2464 | 0.7722 → 0.7722 |
| Compendium M0 | 0.2514 → **0.2595** | 0.5701 → 0.5682 |
| Compendium M2 | 0.2314 → **0.2411** | 0.5056 → 0.5091 |

**The Compendium M0 and M2 did not reproduce**, beyond the plan's tolerance of 0.005, so they were
rerun with all 5 seeds and the methods are paired with the rerun
(`outputs/round7/compendium/reproduce/`). The comparison with the saved files is kept there as
`*_saved_baselines.csv`; it changed one verdict (M2_rank, from no clear effect to worse) and halved
M2_mask (+0.0129 to +0.0075). The probable cause is numeric: round 6 passed integer counts to the
transform and round 7 passes them in single precision, which changes 0.7% of the input values by at
most 10⁻⁶. We confirmed that difference in the inputs, but did not test that it alone explains the
change in the models.

**This changes a round 6 number.** With the rerun, M2 − A on the Compendium is LOPO **−0.010**
(0 of 5 seeds better), not −0.015; macro-F1 −0.010, not −0.018. The direction and the study control
(−0.266, against −0.267) hold. It also shows how far training numerics alone can move an autoencoder
on the Compendium (between-seed SD of M0: 0.008).

**The filter's −0.0226 on the Compendium was mostly the folds moving.** `GroupKFold` balances fold
sizes, so the filter moved 248 of 275 projects to another fold. With folds fixed from the unfiltered
samples (`filter_fixed_folds.csv`), the difference is −0.0028 ± 0.0012 on balanced accuracy and
−0.0029 on macro-F1. PRIME and curatedMetagenomicData hold out one project at a time, so this does
not apply to them.

**Negative control** (`negative_control.csv`): target reassigned between projects, seed 0.

| | PRIME (chance 0.167) | Compendium (0.143) | curated (0.333) |
|---|---|---|---|
| A_rank | 0.163 | 0.142 | 0.332 |
| M2_mask | 0.123 | 0.142 | 0.333 |

None is above chance. PRIME M2_mask is below it; we did not investigate why.

**Caveats.**

- Paired p-values use fixed folds and samples, so they measure training noise, not variation between
  projects. They are not used in the verdicts.
- The three databases have different targets, classes and folds, so only directions compare.
- curatedMetagenomicData is an easy test: three very different sites, 94% stool, and LOPO already at
  0.92–0.94. No per-site recall was saved, so we cannot say how oral and skin behave within it.
- Compendium: a correct region in a new project can reflect biology or regional protocol.
- Ranks do not address a PCR bias that changes the order of taxa.
- Not tested: rank and mask together, M0 and M2 with the filter, fine-tuning, and the diffusion stage.
- Run time on CPU: PRIME 19.9 h (partly in a slower power mode), Compendium 2.5 h, curated 1.5 h.

## Why the autoencoder latent still identifies the study (diagnosis, 02/11)

Not part of the round 6 delivery. `experiments/fingerprint_diagnosis.py` → `outputs/fingerprint/`.
PRIME, seed 0, M0 and M2 retrained with the round 5 defaults. The study control reproduces the
saved values (A 0.8966, M0 0.8796, M2 0.8472). It covers 47,156 samples from 87 studies with ≥ 40
samples, and 57 of the 87 sample a single body site.

**1. The study control does not start from zero** (`label_floors.csv`). Predicting the largest
study of each group from labels alone, with no profile, in the same 3 folds:

| labels only | accuracy | balanced accuracy | accuracy without American Gut |
|---|---|---|---|
| none (largest study) | 0.654 | 0.012 | 0.059 |
| body site | 0.665 | 0.041 | 0.156 |
| + 16S region | 0.769 | 0.208 | 0.429 |
| + instrument | 0.823 | 0.372 | 0.586 |
| + country | **0.908** | 0.659 | 0.823 |

The American Gut Project (PRJEB11419) is 65% of these samples, so any representation that keeps
body site starts at about 0.665. Body site, 16S region, instrument and country together identify the
study about as well as the full raw-genus profile (0.908 against 0.897): in PRIME a study is close
to one combination of protocol, place and site.

**2. Read without the American Gut Project and within each body site, the fingerprint is still
high** (`study_control.csv`):

| | accuracy | balanced | without AGP | balanced without AGP | within body site (mean) |
|---|---|---|---|---|---|
| A, raw genus | 0.897 | 0.644 | 0.909 | 0.891 | 0.921 |
| M0 | 0.880 | 0.602 | 0.815 | 0.764 | 0.889 |
| M2 | 0.847 | 0.491 | 0.765 | 0.703 | 0.856 |

Without the American Gut Project, M2 removes more than the usual metric shows (balanced 0.891 →
0.703), but within the same body site it still names the study in 86% of samples.

**3. M2's decoder uses the study label only a little** (`decoder_use.csv`, reconstruction MSE on
the scored samples): M0 0.0290; M2 with the true study 0.0288, with no study 0.0306, with another
study 0.0318. Conditioning improves reconstruction by under 1% over M0. Nothing in the loss
penalises the latent for carrying the study: the label makes that information unnecessary, but
the latent keeps it because reconstruction is just as good with it. This fits round 5: only the
adversary (M1) brought the control down to 0.75, unstably, and longer training lowers it slowly
(0.847 → 0.824 at 100 epochs).

**4. What the latent carries** (`latent_content.csv`, 3-fold, studies mixed):

| | M0 | M2 | chance |
|---|---|---|---|
| 16S region, balanced accuracy | 0.709 | 0.619 | 0.167 |
| instrument, balanced accuracy | 0.586 | 0.496 | 0.100 |
| country, balanced accuracy | 0.180 | 0.154 | 0.012 |
| body site, balanced accuracy | 0.799 | 0.770 | 0.167 |
| detected genera, R² | 0.690 | 0.661 | |
| unassigned share, R² | 0.597 | 0.607 | |
| log depth, R² | −0.056 | −0.091 | |

**Correction (12/12/2026).** The three R² rows above do not measure what this section says. They came
from `cv=3` without shuffling on rows grouped by study, so each fold predicted studies it never saw:
they show only that the reading does not transfer to unseen studies. The rerun with a
shuffled 3-fold ("T3 results" in the section "Code audit and test plan") gives R² 0.80 / 0.79 for
detected genera, 0.73 / 0.74 for the unassigned share and 0.64 / 0.64 for log depth (M0 / M2). The
first sentence below ("Depth is not in the latent") is therefore wrong. The balanced accuracies used
shuffled folds and stand.

Depth is not in the latent (the input is normalised per sample), but which genera are detected and
the unassigned share are, and the 16S region and the instrument are well above chance. Removing the
linear part of depth, detected genera and unassigned share from the latent barely changes the
study control (M2 0.847 → 0.842).

**A test that does not work.** Removing the 16S region from the latent by least squares on its
one-hot subtracts the mean of each region, which writes the region label into the features. The
study control within body site then rises (M2 0.856 → 0.890), so those rows of `study_control.csv`
measure leakage, not removal, and are not used.

**Reading.** The latent keeps the study for three reasons that add up:

1. **The metric:** about 0.665 of the accuracy needs only body site, because of the American Gut
   Project.
2. **The data:** the study is close to protocol × country × site, and the latent carries protocol
   traces (16S region, instrument, detected genera).
3. **The model:** M2 only makes study information unnecessary, and does not penalise it.

Part of what remains within body site is probably biology (population, cohort), which no method
should remove.

**Caveats.** One seed. The study control mixes studies across folds by design. The 16S region is
"Unknown" for 13 studies. Label floors use the largest study of each group in the training folds.

## Audit phase 0 (16/11): per-sample predictions, study-level uncertainty, screening proxy

Phase 0 of `audit_and_methods.md`. `experiments/eval_tools.py`, `experiments/phase0_eval.py` →
`outputs/phase0/`. PRIME, genus, pipeline default (raw counts). `validate.py` is unchanged:
`eval_tools.lopo_predictions` repeats `validate.lopo` step by step and also saves every prediction
(`predictions/<cond>_<eval>_s<seed>.csv.gz`), so precision, recall, micro and macro F1, per-study
scores and bootstrap intervals now come from files without a rerun.

**In short.** On the six-class metric, A (raw genus), M0 and M2 cannot be told apart, and the
uncertainty from which studies happen to be in PRIME is 10–30 times the seed noise we used so far.
On the four robust classes, M2 is below A. The 10-fold proxy passed its pre-fixed rule and is used
to screen phase 1.

### LOPO reproduces, with per-class metrics

All 15 LOPO runs (A, M0, M2 × seeds 0–4) equal the saved values exactly (`reproduction.csv`).

Mean of 5 seeds (`metrics_by_class.csv`). "4 classes" is the mean recall of Gut, Oral, Skin and
Urogenital, from the same predictions. Micro-F1 equals accuracy (one label per sample).

| | A | M0 | M2 |
|---|---|---|---|
| Balanced accuracy, 6 classes | **0.6256** | 0.6240 | 0.6231 |
| Balanced accuracy, 4 classes | **0.8903** | 0.8791 | 0.8645 |
| Macro-F1 | 0.6100 | 0.6254 | **0.6260** |
| Micro-F1 | 0.8875 | **0.8943** | 0.8914 |
| Recall: Gut / Oral / Skin / Urogenital | 0.943 / 0.899 / 0.868 / 0.851 | 0.957 / 0.898 / 0.839 / 0.822 | 0.955 / 0.895 / 0.832 / 0.777 |
| Recall: Nasal / LowerAirway | 0.192 / 0.000 | 0.227 / 0.001 | 0.280 / 0.001 |
| Precision: Urogenital | 0.725 | 0.847 | 0.816 |

The autoencoders trade errors rather than reduce them: they gain Nasal recall and Urogenital
precision (hence the higher macro-F1) and lose Skin and Urogenital recall (hence the lower 4-class
number). LowerAirway stays at zero in all three.

### Uncertainty over studies

Bootstrap of the 92 held-out studies (2,000 resamples, each averaged over the 5 seeds;
`bootstrap.csv`):

| | 6 classes [95% CI] | 4 classes [95% CI] |
|---|---|---|
| A | 0.626 [0.593, 0.650] | 0.890 [0.848, 0.914] |
| M0 | 0.624 [0.591, 0.653] | 0.879 [0.839, 0.904] |
| M2 | 0.623 [0.585, 0.651] | 0.865 [0.814, 0.895] |

The intervals are about 0.06 wide; the between-seed SD is 0.001 (A) to 0.005 (M0). The 0.005
threshold of the round 7 rule is calibrated against seed noise only.

Paired comparisons on the same 92 studies (`paired.csv`): paired bootstrap, and per-study scores
(mean recall over the study's classes, averaged over seeds) with a Wilcoxon signed-rank test.

| | 6 classes [95% CI] | 4 classes [95% CI] | studies better / worse / tied | Wilcoxon p |
|---|---|---|---|---|
| M0 − A | −0.0016 [−0.0142, 0.0136] | −0.0112 [−0.0224, 0.0008] | 34 / 38 / 20 | 0.85 |
| M2 − A | −0.0025 [−0.0203, 0.0126] | **−0.0258 [−0.0484, −0.0100]** | 30 / 39 / 23 | 0.32 |
| M2 − M0 | −0.0009 [−0.0210, 0.0111] | **−0.0146 [−0.0423, −0.0002]** | 31 / 41 / 20 | 0.15 |

No difference on six classes. On the four robust classes M2 is below A and, marginally, below M0.

### The screening proxy

`eval_tools.proxy_predictions`: `StratifiedGroupKFold`, 10 folds by study, `shuffle=True`,
`random_state=0`, one fixed assignment for every condition and seed (`proxy_folds.csv`), scored on
the same 47,330 samples from 92 projects as LOPO. It runs about 10 times faster.

Acceptance rule, fixed before running, over 13 conditions whose LOPO was saved (means over seeds
0–2): (a) Pearson r ≥ 0.8; (b) among pairs whose LOPO difference exceeds 0.005 in size, at most one
with the opposite sign in the proxy.

| | proxy | LOPO | | proxy | LOPO |
|---|---|---|---|---|---|
| A | 0.6215 | 0.6258 | M0 | 0.6198 | 0.6214 |
| B | 0.6264 | 0.6277 | M2 | 0.6213 | 0.6220 |
| A_filter | 0.6252 | 0.6275 | M0_rank | 0.6045 | 0.6048 |
| A_rank | 0.6185 | 0.6194 | M2_rank | 0.6009 | 0.6019 |
| A_rankmed | 0.6186 | 0.6188 | M0_mask | 0.6157 | 0.6171 |
| M2_z16 | 0.6376 | 0.6378 | M2_mask | 0.6204 | 0.6238 |
| M2_z64 | 0.6140 | 0.6137 | | | |

**Accepted** (`proxy_validation.json`): r = 0.9905; 6 pairs beyond 0.005, no sign disagreement. The
two disagreements (A_rankmed − A_rank, M2_mask − M2) are pairs within 0.005 in LOPO
(`proxy_validation_pairs.csv`).

**Caveat.** The proxy shrinks differences between raw genus and the autoencoders (M0 − A: LOPO
−0.0044, proxy −0.0017; M2 − A: −0.0039 against −0.0001). Within one representation it tracks LOPO
closely (M2_z16 − M2: +0.0159 against +0.0162; M2_rank − M2: −0.0201 against −0.0204). So it is
used to screen variants of the same forest; comparisons across representations stay on LOPO.

**Caveats.** The bootstrap treats the 92 studies as a sample of possible studies; they are not a
random sample. The per-study score weighs each study equally, unlike the pooled metric. The proxy
validation uses the 3 seeds both arms have; the latent-16 lead (M2_z16) still has 3 LOPO seeds.

## Audit phase 1 (16–17/11): cheap tests on the forest

Phase 1 of `audit_and_methods.md`. `experiments/phase1_forest.py` → `outputs/phase1/`. PRIME, genus,
the same forest as A. Each arm changes one thing against A (raw counts, all 4,593 genera, all
samples), and is compared with A of the same seed **on the samples both arms score**.

**In short.** Keeping only the genera seen in many studies raises LOPO by about 0.007–0.008 in all
5 seeds, and passes the pre-fixed rule, but it also raises the study control by about 0.01. The depth
floor and relative abundance give similar small gains that do not pass the rule. CLR and
presence/absence lower both body site and study.

### Design

| arm | what changes |
|---|---|
| depth1000, depth5000 | Samples with fewer than 1,000 / 5,000 reads removed from training and scoring (1,648 / 3,133 of the 47,382) |
| relative | counts / depth |
| log_cp10k | log1p(counts / depth × 10⁴) |
| clr | log(counts + 0.5) minus the sample's mean over genera |
| presence | 1 where the genus has a read |
| prev5, prev10, prev20 | Raw counts, only genera detected in ≥ 5 / 10 / 20 studies (1,164 / 751 / 435 genera). Detected in a study = a read in ≥ 5% of its samples. Counted on all 52,826 samples and 111 studies, without labels (transductive, like the autoencoder pre-training) |

Gail's 0.01% cutoff (1.4) waits for her definition.

**Screen** (`screen.csv`, `screen.json`): the phase 0 proxy, seeds 0–2; study control on seed 0
only. A in this run equals phase 0's A proxy in all 3 seeds (`reproduction.csv`). Rule fixed before
running: go to LOPO if mean Δ6 > +0.005 with 3 of 3 seeds higher, or mean Δ4 > +0.005 with 3 of 3
higher and mean Δ6 ≥ −0.005 (Δ6, Δ4: difference in 6-class and 4-class balanced accuracy).

**Confirmation** (`confirm.csv`): LOPO and study control, seeds 0–4. A's LOPO predictions are copied
from phase 0. Rule fixed before running: the round 7 rule, plus more held-out studies better than
worse for "helps".

### Screen

Proxy, mean of 3 seeds; A is 0.6215.

| arm | Δ6 (seeds higher) | 95% CI over studies | Δ4 | studies better / worse | Δ study control (seed 0) | to LOPO |
|---|---|---|---|---|---|---|
| prev20 | +0.0096 (3) | [+0.0039, +0.0167] | +0.0020 | 36 / 23 | +0.0085 | yes |
| prev10 | +0.0069 (3) | [+0.0015, +0.0143] | +0.0001 | 35 / 24 | +0.0113 | yes |
| prev5 | +0.0051 (3) | [+0.0014, +0.0095] | −0.0016 | 31 / 23 | +0.0093 | yes |
| depth1000 | +0.0062 (3) | [−0.0004, +0.0119] | +0.0025 | 30 / 22 | +0.0022 | yes |
| depth5000 | +0.0056 (3) | [−0.0069, +0.0124] | −0.0027 | 32 / 21 | +0.0021 | yes |
| relative | +0.0062 (3) | [−0.0014, +0.0125] | +0.0057 | 31 / 29 | −0.0043 | yes |
| log_cp10k | +0.0062 (3) | [−0.0015, +0.0126] | +0.0066 | 32 / 29 | −0.0016 | yes |
| presence | −0.0089 (0) | [−0.0261, +0.0015] | −0.0094 | 27 / 38 | −0.0181 | no |
| clr | −0.0189 (0) | [−0.0321, −0.0102] | −0.0290 | 18 / 48 | −0.0551 | no |

Seven arms passed. Four were confirmed with LOPO: prev20, prev10, depth1000 and relative. prev5
and depth5000 were left out as weaker versions of the same idea, and log_cp10k because it gives the
forest the same splits as relative (a monotone transform of each feature).

### LOPO confirmation

Mean of 5 seeds. Δ is paired by seed on the samples both arms score.

| arm | LOPO | Δ6 (seeds higher) | 95% CI over studies | Δ4 | studies better / worse | Wilcoxon p | study control (Δ, seeds lower) | verdict |
|---|---|---|---|---|---|---|---|---|
| A | 0.6256 | | | | | | 0.8961 | |
| **prev20** | 0.6334 | **+0.0078 (5)** | [+0.0029, +0.0138] | +0.0004 | 34 / 27 | 0.19 | 0.9060 (+0.0099, 0) | **helps** |
| **prev10** | 0.6326 | **+0.0070 (5)** | [+0.0025, +0.0134] | −0.0002 | 33 / 24 | 0.09 | 0.9076 (+0.0115, 0) | **helps** |
| depth1000 | 0.6410 | +0.0050 (5) | [+0.0003, +0.0085] | +0.0013 | 26 / 24 | 0.86 | 0.8984 (+0.0023, 0) | no clear effect |
| relative | 0.6318 | +0.0062 (5) | [−0.0015, +0.0129] | +0.0047 | 29 / 29 | 0.67 | 0.8923 (−0.0038, 5) | no clear effect |

Per-class LOPO (`runs.csv`, mean of 5 seeds; depth1000 on its own 45,683 samples):

| | A | prev20 | prev10 | depth1000 | relative |
|---|---|---|---|---|---|
| Recall Nasal | 0.192 | 0.236 | 0.234 | 0.218 | 0.211 |
| Recall Urogenital | 0.851 | 0.843 | 0.848 | 0.869 | 0.866 |
| Precision Urogenital | 0.725 | 0.858 | 0.861 | 0.858 | 0.757 |
| Recall LowerAirway | 0.000 | 0.002 | 0.000 | 0.001 | 0.000 |
| Macro-F1 | 0.610 | 0.622 | 0.622 | 0.636 | 0.621 |

### Reading

- **Selection by cross-study prevalence helps body site, but not by removing study signal.** prev20
  and prev10 raise LOPO in all 5 seeds; the interval over studies is above zero, and more studies
  gain than lose (the per-study Wilcoxon is not significant: p 0.19 and 0.09). The gain is mostly
  Nasal recall and fewer false Urogenital calls. The study control rises in all 5 seeds (+0.010,
  +0.012): dropping rare genera does not hide the study, it removes noise that hurt both tasks.
  It also makes the forest about 2.5 times faster (435 genera instead of 4,593).
- **Most of the depth floor's apparent gain is the test set.** depth1000 scores 0.641 against
  A's 0.626, but A scores about 0.636 on the same 45,683 samples; the paired gain is +0.00496, just under
  the rule's 0.005, with 26 studies better and 24 worse.
- **Relative abundance:** +0.0062 in all 5 seeds and a slightly lower study control in all 5
  (−0.0038, under the 0.005 threshold), but the studies split 29 / 29. No clear effect.
- **CLR and presence/absence** remove study signal (study control −0.055 and −0.018 at seed 0) and
  body site with it, the pattern seen before with this confound.
- LowerAirway stays at zero in every arm.

**Caveats.**

- Nine arms were screened and four confirmed; gains of 0.005–0.008 are small against a 0.06-wide
  interval for the level itself. The paired intervals are narrow because both arms share studies.
- The prevalence count uses held-out studies' profiles (no labels). A genus present only in the
  held-out study cannot be used by the forest anyway, but the threshold k counts it.
- The thresholds (5% of samples, k = 5/10/20) were fixed before running and not tuned; prev20 and
  prev10 are not distinguishable from each other.
- Not tested: combinations (e.g. depth floor with prevalence), the autoencoders on the selected
  genera, study-balanced weights, forest settings and other classifiers (1.5–1.8).

## Audit phase 2 (20/11): where the errors sit, by raw PRIME term

Phase 2 of `audit_and_methods.md`, analysis only. `experiments/phase2_labels.py` →
`outputs/phase2/`. No model is trained: the saved LOPO predictions (seeds 0–4) of A (phase 0) and
prev20 (phase 1) are joined with each sample's raw `Body_Site` term. Recalls are means over seeds.

**In short.** LowerAirway fails for every sample type, sputum and BAL included, so cleaning its
terms cannot rescue it without retraining, and probably not with it. Nasal fails mostly toward
Skin, including the samples labelled nasopharynx. Tissue samples are about 1% of the scored samples
and score far lower than swabs and stool in every class.

### LowerAirway (`by_term.csv`, `by_study.csv`)

| term | samples | studies | recall A / prev20 | predicted as (A) |
|---|---|---|---|---|
| Sputum | 286 | 5 | 0.000 / 0.000 | Oral 0.69, Gut 0.29 |
| Lung swab | 123 | 1 | 0.000 / 0.000 | Gut 0.59, Oral 0.18, Nasal 0.13 |
| BALF | 87 | 3 | 0.000 / 0.012 | Oral 0.56, Gut 0.41 |
| Exhaled breath condensate (mask surface swab) | 40 | 1 | 0.000 / 0.000 | Skin 0.65, Oral 0.36 |
| Bronchus | 39 | 1 | 0.000 / 0.000 | Gut 0.48, Oral 0.33, Nasal 0.14 |
| Lung tumour and adjacent tissue (NSCLC) | 40 | 1 | 0.000 / 0.000 | Gut 0.71 |

All 9 held-out LowerAirway studies score 0 with A; with prev20, one BALF study reaches 0.03.
Sputum going to Oral is expected (it passes through the mouth). Scoring only sputum, BAL and
bronchus leaves balanced accuracy unchanged (`rescored.csv`: A 0.6256 → 0.6256), because those
samples are also at zero. Without the LowerAirway class, the 5-class balanced accuracy would be
0.751 (A) and 0.760 (prev20), with the predictions unchanged.

### Nasal

| term | samples | studies | recall A / prev20 | predicted as (A) |
|---|---|---|---|---|
| Nasopharynx | 549 | 3 | 0.118 / 0.150 | **Skin 0.75**, Nasal 0.12, Oral 0.08 |
| Nasal cavity | 502 | 4 | 0.212 / 0.285 | **Skin 0.64**, Nasal 0.21, Oral 0.08 |
| Nasal lavage fluid | 455 | 3 | 0.299 / 0.333 | Oral 0.39, Nasal 0.30, Gut 0.18 |
| Nasopharyngeal | 178 | 1 | 0.094 / 0.110 | **Oral 0.73**, Skin 0.17 |

The idea in the audit (nasal cavity to Skin, nasopharynx to Oral) holds only in part. The nasal
cavity does go to Skin, but most "Nasopharynx" samples go to Skin too. 299 of the 549 are from the
American Gut Project (PRJEB11419), scored at 0.10 and predicted Skin in 78% (A). The American Gut
samples were self-collected swabs; whether they were nostril swabs, which would explain a skin-like
profile, has to be checked in the original AGP metadata (Qiita study 10317), which PRIME does not
carry. The one study labelled "Nasopharyngeal" behaves like the throat (Oral 0.73). Three studies
reach 0.42–0.57 recall with A and 0.51–0.67 with prev20 (nasal lavage PRJNA1006673, nasal cavity
PRJNA1269634, nasopharynx PRJNA978360); the other eight stay under 0.35.

With the predictions unchanged, dropping the nasopharynx and nasopharyngeal samples from scoring
raises Nasal recall to
0.253 (A) and 0.308 (prev20), and balanced accuracy to 0.636 and 0.645.

### Tissue samples (`tissue.csv`)

A tissue sample here is a term containing tissue, biopsy, tumour, mucosa or carcinoma: 542 scored
samples (1.1%) in 11 studies, including the 40 lung tissue samples above.

| class | tissue recall A / prev20 | other samples, recall A / prev20 |
|---|---|---|
| Gut (117 samples, 4 studies) | 0.518 / 0.631 | 0.945 / 0.955 |
| Oral (238, 4) | 0.513 / 0.503 | 0.913 / 0.905 |
| Urogenital (147, 2) | 0.645 / 0.710 | 0.863 / 0.851 |

Gastric and cervical tumour tissue score lowest (A: 0.11–0.39). Scoring without tissue raises balanced
accuracy by about 0.004 (A 0.6301, prev20 0.6371).

### What this means for the label decision

- **LowerAirway:** no term subset is predicted at all, so a narrower label (sputum and BAL only)
  would need retraining to show any effect, and sputum is close to oral by nature. The options are
  to keep the class and report it as unsolved, merge sputum into Oral, or drop the class and report
  five classes. This is Gail's decision.
- **Nasal:** the largest single question is what the American Gut "Nasopharynx" samples are.
- **Tissue:** few samples, low recall; scoring with and without them is enough.

**Caveats.** All subsets are rescored with the predictions of models trained on the current labels;
a model retrained under another scheme could differ. Several terms come from a single study, so a
term's recall is also that study's recall. The tissue pattern is a regular expression on free text.

## Audit phase 1b (20–21/11): weights, classifiers and inputs on top of prev20

The rest of phase 1 of `audit_and_methods.md` (1.5, 1.7, 1.8 and one combination), with prev20 as
the new base. `experiments/phase1b_forest.py` → `outputs/phase1b/`. Each arm changes one thing
against prev20 (raw counts of the 435 genera detected in ≥ 20 studies, same forest) and is compared
with prev20 of the same seed on the samples both arms score. Forest tuning (1.6) was skipped: tuning
on the same evaluation would bias the comparison.

**In short.** Only the default HistGradientBoosting passed the screen. It raises 6-class balanced
accuracy by about 0.02 by finding some LowerAirway and more Nasal and Urogenital samples, while
losing on Oral; the 4-class score falls slightly and more studies lose than gain. Its LOPO
confirmation gives the same picture (+0.021 in 5 of 5 seeds, but 36 studies better and 39 worse),
so the verdict is no clear effect. Study-balanced weights, the multi-rank input and the depth floor on top of
prev20 change nothing beyond the noise; logistic regression is worse and carries more study signal.

### Design

| arm | what changes against prev20 |
|---|---|
| prev20_studyw | Forest without class weights; each sample weighted 1 / (samples of its study and class × studies of its class), so every study counts equally within a class (1.5) |
| prev20_logreg | Logistic regression (C = 1, balanced class weights) on CLR of the 435 genera, standardised (1.7) |
| prev20_hgb | `HistGradientBoostingClassifier` with default settings and balanced class weights (1.7) |
| prev20_multirank | The 435 genera plus the phyla detected in ≥ 20 studies, 462 features (1.8) |
| prev20_depth1000 | Samples with fewer than 1,000 reads removed from training and scoring |

Multi-rank uses phylum only: the order-rank file is a OneDrive cloud-only placeholder that could not
be read, and class and family are not cached (nothing was downloaded). Gail's 0.01% cutoff (1.4)
still waits for her definition.

**Screen** (`screen.csv`, `screen.json`): the phase 0 proxy, seeds 0–2, same rule as phase 1. Study
control on seed 0 with the arm's own model, except for studyw (its weights are by body-site class,
which the study control does not have) and hgb (one tree per study and iteration, hours on this
machine; measured only if it is confirmed). prev20 in this run equals phase 1's prev20 proxy in all 3
seeds (`reproduction.csv`).

### Screen

Proxy, mean of 3 seeds; prev20 is 0.631, and its study control at seed 0 is 0.9051.

| arm | Δ6 (seeds higher) | 95% CI over studies | Δ4 (seeds higher) | studies better / worse | Δ study control (seed 0) | to LOPO |
|---|---|---|---|---|---|---|
| prev20_hgb | **+0.0223 (3)** | [−0.0056, +0.0450] | −0.0061 (0) | 37 / 41 | not run | **yes** |
| prev20_depth1000 | +0.0041 (3) | [−0.0003, +0.0074] | −0.0007 (0) | 29 / 24 | +0.0039 | no |
| prev20_multirank | −0.0028 (0) | [−0.0082, +0.0001] | +0.0001 (2) | 27 / 27 | +0.0042 | no |
| prev20_studyw | −0.0036 (0) | [−0.0123, +0.0024] | −0.0059 (0) | 32 / 27 | not run | no |
| prev20_logreg | −0.0188 (0) | [−0.0537, +0.0100] | −0.0919 (0) | 16 / 72 | +0.0245 | no |

Per-class proxy recall (`runs.csv`, mean of 3 seeds; depth1000 on its own 45,683 samples):

| | prev20 | hgb | logreg | depth1000 | multirank | studyw |
|---|---|---|---|---|---|---|
| Gut | 0.954 | 0.944 | 0.874 | 0.972 | 0.956 | 0.954 |
| LowerAirway | 0.002 | 0.070 | 0.154 | 0.002 | 0.002 | 0.002 |
| Nasal | 0.216 | 0.305 | 0.318 | 0.244 | 0.199 | 0.218 |
| Oral | 0.893 | 0.836 | 0.767 | 0.899 | 0.891 | 0.896 |
| Skin | 0.878 | 0.866 | 0.695 | 0.895 | 0.874 | 0.872 |
| Urogenital | 0.845 | 0.899 | 0.865 | 0.861 | 0.849 | 0.823 |

### Reading (screen only)

- **HistGradientBoosting** trades accuracy on the large classes for the small ones: LowerAirway
  recall 0.002 → 0.070, Nasal 0.22 → 0.31, Urogenital 0.85 → 0.90, but Oral 0.89 → 0.84. Since
  balanced accuracy weighs each class equally, it rises; the 4-class score falls by 0.006, the
  interval over studies includes zero, and 41 studies lose against 37 that gain. The LOPO "helps"
  rule requires more studies better than worse, so it may not confirm.
- **Logistic regression** is the only model that finds LowerAirway at all (0.15), but it loses
  heavily on Skin and Oral, and its study control is 0.025 higher.
- **Study-balanced weights** and **adding phyla** change nothing beyond the noise.
- **The depth floor on top of prev20** gives +0.004 in all 3 seeds, again just under the 0.005 bar,
  as in phase 1.

### LOPO confirmation of prev20_hgb

`--lopo prev20_hgb --no-control`, seeds 0–4 (`confirm.csv`, `runs.csv`, log
`outputs/phase1b/lopo.log`); prev20's LOPO predictions are copied from phase 1. Same rule as phase 1,
fixed before running; the study control was to be run only if the LOPO confirmed.

| | prev20 | prev20_hgb |
|---|---|---|
| LOPO, 6 classes | 0.6334 | **0.6542** |
| Δ6 (seeds higher) [95% CI over studies] | | +0.0208 (5) [−0.0038, +0.0422] |
| 4 classes (Δ4, seeds higher) | 0.8907 | 0.8838 (−0.0070, 0) |
| Studies better / worse (Wilcoxon p) | | 36 / 39 (0.34) |
| Macro-F1 / micro-F1 | 0.622 / 0.895 | 0.638 / 0.882 |
| Recall Gut / Oral / Skin | 0.954 / 0.892 / 0.874 | 0.938 / 0.832 / 0.865 |
| Recall Urogenital / Nasal / LowerAirway | 0.843 / 0.236 / 0.002 | 0.900 / 0.320 / 0.071 |
| Precision Urogenital / Nasal / LowerAirway | 0.858 / 0.325 / 0.003 | 0.833 / 0.382 / 0.034 |

**Verdict: no clear effect**, by the pre-fixed rule. LOPO rises in all 5 seeds by 0.021, but more
held-out studies lose than gain (36 / 39), the interval over studies includes zero, and the 4-class
score falls in all 5 seeds. The study control was therefore not run.

- The LOPO gain is the screen's pattern, confirmed: HGB moves predictions toward the small classes.
  Nasal and Urogenital recall rise; Oral recall falls by 0.06 and Gut by 0.016.
- The LowerAirway gain is mostly false alarms: recall 0.07, but precision 0.034, so about 29 of
  every 30 LowerAirway calls belong to another class.
- Because balanced accuracy weighs each class equally, a shift toward the rare classes raises it
  even when most studies, dominated by Gut, Oral and Skin, score lower.

**Caveats.** HistGradientBoosting ran with default settings, untuned; the proxy shrinks differences
between representations, and different classifiers may behave differently under LOPO.

## Audit phase 1: the 0.01% cutoff (21–22/11)

Gail's 03/11 note asked for the 0.01% cutoff on noisy features. It can be read two ways, so both
were added to `experiments/phase1_forest.py` and screened under the phase 1 rule (fixed before the
first screen):

- **abund_genus:** keep only genera whose mean relative abundance over all 52,826 samples is
  ≥ 0.01%. No labels are used. This keeps 339 of 4,593 genera; 296 of them are also in prev20
  (`outputs/phase1/abundance.csv`, `prevalence.csv`).
- **abund_entry:** in each sample, set entries under 0.01% of its depth to 0. All genera are kept,
  and a sample with fewer than 10,000 reads loses nothing. This zeroes 861,783 of 4,340,734 non-zero
  entries (19.9%).

Run with `--config config_lowmem.yaml`. A's proxy seeds 0–2 were reused from the checkpoint and
match phase 0 exactly (`reproduction.csv`).

**Screen** (proxy, 10 fixed folds by study, seeds 0–2, against A; `outputs/phase1/screen.csv`; prev20
from the same file for reference; study control on seed 0 only):

| arm | genera | balacc6 | Δ6 (seeds higher) | 95% interval over studies | Δ4 (seeds higher) | studies better / worse | Δ study control (s0) | to LOPO |
|---|---|---|---|---|---|---|---|---|
| abund_genus | 339 | 0.6306 | +0.0091 (3) | [+0.0025, +0.0165] | +0.0021 (3) | 39 / 22 | +0.0162 | yes |
| abund_entry | 4,593 | 0.6285 | +0.0071 (3) | [+0.0002, +0.0126] | +0.0054 (3) | 31 / 28 | −0.0065 | yes |
| prev20 (reference) | 435 | 0.6311 | +0.0096 (3) | [+0.0039, +0.0167] | +0.0020 (3) | 36 / 23 | +0.0085 | (confirmed: helps) |

**Reading.**

- **abund_genus behaves like prev20.** Both are short lists of common genera with mostly the same
  members, and both raise the study control as well as body site.
- **abund_entry is the only feature-selection arm so far whose study control falls in the screen**
  (−0.0065 on seed 0). It also gives the largest 4-class gain (+0.0054), but its 6-class gain is
  smaller and the per-study split is even (31 / 28). Zeroing entries under 0.01% acts on low-count
  noise inside a sample rather than on which genera exist.
- A one-seed study control is only a pointer; the LOPO confirmation runs it on 5 seeds.

**LOPO confirmation** (22/11): `phase1_forest.py --config config_lowmem.yaml --lopo abund_genus
abund_entry`, seeds 0–4, phase 1 LOPO rule (`outputs/phase1/confirm.csv`; per-seed values in
`checkpoint.jsonl`). The last piece, the abund_entry study control on seed 4, ran out of memory twice
inside the script. It was run alone with the same functions (`features`, `seeded`,
`project_control`) after freeing the other copies of the matrix; the same procedure reproduced the
saved seed 3 exactly (0.8886).

| arm | LOPO | Δ LOPO (seeds higher) | 95% interval over studies | Δ balacc4 (seeds higher) | studies better / worse | study control | Δ study control (seeds lower) | verdict |
|---|---|---|---|---|---|---|---|---|
| abund_genus | 0.6329 | +0.0073 (5) | [+0.0019, +0.0135] | +0.0013 (5) | 34 / 27 | 0.9134 | +0.0173 (0) | **helps** |
| abund_entry | 0.6308 | +0.0052 (5) | [−0.0017, +0.0111] | +0.0026 (5) | 27 / 31 | **0.8894** | **−0.0067 (5)** | no clear effect |
| prev20 (reference) | 0.6334 | +0.0078 (5) | [+0.0029, +0.0138] | +0.0004 (2) | 34 / 27 | 0.9060 | +0.0099 (0) | helps |

A: LOPO 0.6256, study control 0.8961.

**Reading.**

- **abund_genus is prev20 again.** It has the same LOPO gain, the same per-study split and mostly
  the same genera. It raises the study control even more (+0.017), so it removes noise without
  hiding the study.
- **abund_entry lowers the study control in all 5 seeds** (−0.0067), and LOPO rises in all 5
  (+0.0052). Both pass their thresholds, but **more held-out studies get worse than better** (27 /
  31), so the rule says no clear effect. The pooled gain comes from fewer, larger studies, and the
  interval over studies includes zero.
- For the question of which reading to use: genus-level is redundant with prev20. Entry-level is
  the only feature-selection arm that moves the study control in the right direction, but by little
  (0.0067, against 0.039 for M2 at latent 8) and without a per-study gain.

## Autoencoder latent size on the Compendium (03/11 action item)

Gail asked to repeat the round 5 latent-size experiment on the Compendium to compare trends. On
PRIME (round 5, `outputs_dl/round5/dl_runs.csv`, M2 only, 30 epochs) LOPO peaked at latent 16
(0.638, 3 seeds) and fell at 32 (0.623, 5 seeds) and 64 (0.614, 3 seeds); the study control barely
moved (0.843, 0.847, 0.837).

**Design.** `experiments/paper_methods.py --base compendium --conditions M0_z8 M0_z16 M0_z64 M2_z8
M2_z16 M2_z64 --subdir latent --no-negative` → `outputs/round7/compendium/latent/`. Same evaluation
as round 6 and 7 (world region, 10 folds by project, at most 200 samples per project); seeds 0–4.
Latent 32 is the round 7 rerun of M0 and M2 (`outputs/round7/compendium/reproduce/`), so each size
is paired by seed with it. Everything else is the round 5 default (30 epochs, log1p(CP10k) input).

**Fixed before running.** Each size against latent 32 of the same model, with the round 7 rule
(helps / worse / no clear effect). The trend is read from the means of LOPO and study control across
8, 16, 32 and 64. "Same trend as PRIME" means LOPO highest at 16 and lower at 64 than at 32 for M2.

Run on 21–22/11 with `--config config_lowmem.yaml` (6 forest workers instead of 20, for memory;
a forest with a fixed seed gives the same result for any `n_jobs`). The latent 32 baseline was run
with `config.yaml`.

**In short.** On the Compendium a smaller latent is better on both metrics: LOPO rises and the study
control falls from 64 to 32 to 16, for M0 and M2, in 5 of 5 seeds. Latent 8 ties with 16 on LOPO but
lowers the study control by another 0.10. The 64 side matches PRIME; the peak at 16 does not, since
8 is as good (PRIME never tested 8).

**Results** (mean of 5 seeds; `outputs/round7/compendium/latent/summary.csv`, `verdict.csv`,
`paired.csv`; latent 32 from `outputs/round7/compendium/reproduce/runs.csv`). Δ is paired by seed
against latent 32 of the same model.

| model | latent | LOPO | macro-F1 | study control | Δ LOPO (seeds higher) | Δ study control (seeds lower) | verdict |
|---|---|---|---|---|---|---|---|
| M0 | 8 | **0.2861** | 0.3040 | **0.4376** | +0.0349 (5) | −0.1269 (5) | helps (LOPO) |
| M0 | 16 | 0.2829 | 0.3040 | 0.5345 | +0.0317 (5) | −0.0300 (5) | helps (LOPO) |
| M0 | 32 | 0.2512 | 0.2706 | 0.5645 | — | — | baseline |
| M0 | 64 | 0.2238 | 0.2370 | 0.5763 | −0.0275 (0) | +0.0118 (0) | worse |
| M2 | 8 | **0.2502** | 0.2613 | **0.3404** | +0.0151 (5) | −0.1675 (5) | helps (LOPO) |
| M2 | 16 | 0.2497 | 0.2666 | 0.4432 | +0.0146 (5) | −0.0648 (5) | helps (LOPO) |
| M2 | 32 | 0.2351 | 0.2529 | 0.5079 | — | — | baseline |
| M2 | 64 | 0.2156 | 0.2268 | 0.5446 | −0.0195 (0) | +0.0366 (0) | worse |

Raw genus (A) for reference: LOPO 0.2450, study control 0.7742.

**8 against 16** (paired by seed, from `runs.csv`): LOPO +0.0032 for M0 and +0.0005 for M2 (3 of 5
seeds higher in each), so they cannot be told apart; study control −0.0969 for M0 and −0.1027 for M2
(5 of 5 lower).

**Reading.**

- **Against the criterion fixed before running:** for M2, LOPO is lower at 64 than at 32, as on
  PRIME, but it is not highest at 16: latent 8 is tied with it (0.2502 against 0.2497). The trend
  has the same direction as PRIME; the peak is not at 16 on the Compendium.
- **Here the study control moves with the latent size; on PRIME it did not** (0.837–0.847 across 16,
  32 and 64). At latent 8 the study control falls by 0.13 (M0) and 0.17 (M2) while LOPO rises. This
  is the pattern the project looks for: less study signal, better accuracy on unseen studies.
- **M0 at latent 8 or 16 is above raw genus on the Compendium** (0.286 and 0.283 against 0.245;
  unpaired, between-seed SD ≤ 0.008). M2 at 8 or 16 is about level with raw genus.
- **The gap does not shrink.** The mixed upper bound rises with LOPO, so the gap is unchanged at
  latent 8 (M0 +0.0001, M2 −0.0046) and larger at 16 (M0 +0.0304, M2 +0.0093).

**Caveats.**

- A smaller latent holds less of everything, not only of the study. The country fingerprint does not
  fall with it for M0 (country control +0.0175 at 8, +0.0472 at 16), so the drop is not a clean
  removal of study signal.
- World region is confounded with project on the Compendium, as in round 6.
- Six comparisons; p values in `paired.csv` measure only training noise.

### PRIME follow-up: M2 at latent 8 and 16, 5 seeds

On the Compendium latent 8 tied with 16, and PRIME never tested 8; round 5 ran latent 16 with only 3
seeds. Queued on 22/11, after the 0.01% cutoff screen.

**Design.** `experiments/paper_methods.py --base prime --config config_lowmem.yaml --conditions
M2_z8 M2_z16 --subdir latent --no-negative` → `outputs/round7/prime/latent/`. Same evaluation as
round 5 and 7 (genus, body-site LOPO, study control); seeds 0–4. Latent 32 is the saved round 5 M2
(`outputs_dl/round5/dl_runs.csv`, 5 seeds), which `paper_methods.py` reproduces exactly on PRIME
(`outputs/round7/prime/reproduction.csv`).

**Fixed before running.**

- Each size against latent 32 with the round 7 rule (helps / worse / no clear effect).
- **Reproduction check:** M2_z16 seeds 0–2 should match round 5 (LOPO 0.6488, 0.6322, 0.6325) to
  0.005. If not, the comparison with the saved latent 32 is not paired with the same code, and I
  report that first.
- **8 against 16:** latent 8 is better if the paired LOPO difference is above +0.005 with at least 4
  of 5 seeds higher, worse if below −0.005 with at most 1 of 5 higher, and tied otherwise. The study
  control is reported alongside.

Ran 22/11, 02:24–08:19.

**Results** (mean of 5 seeds; `outputs/round7/prime/latent/summary.csv`, `verdict.csv`,
`paired.csv`, `runs.csv`; latent 32 from `outputs_dl/round5/dl_runs.csv`).

| M2 latent | LOPO | macro-F1 | gap | study control | Δ LOPO vs 32 (seeds higher) | Δ study control vs 32 (seeds lower) | verdict |
|---|---|---|---|---|---|---|---|
| 8 | 0.6245 | 0.6252 | 0.1519 | **0.8077** | +0.0014 (3) | −0.0389 (5) | helps (study control) |
| 16 | **0.6312** | 0.6327 | 0.1591 | 0.8435 | +0.0081 (4) | −0.0031 (3) | helps (LOPO) |
| 32 | 0.6231 | 0.6260 | 0.1581 | 0.8466 | — | — | baseline |

Raw genus (A) for reference: LOPO 0.6256, study control 0.8961.

- **Reproduction:** M2_z16 seeds 0–2 match round 5 exactly (LOPO and study control differences
  0.0000), so the pairing with the saved latent 32 is valid.
- **8 against 16** (paired by seed): LOPO −0.0067 with 2 of 5 seeds higher (per seed −0.039,
  −0.006, +0.003, −0.001, +0.010), so **tied** under the rule; most of the mean comes from seed 0.
  Study control −0.0358, 5 of 5 lower.

**Reading.**

- **With 5 seeds the latent 16 gain is smaller than round 5 suggested:** 0.631 instead of 0.638
  (3 seeds). Seed 4 is below latent 32, and the between-seed SD of the difference is 0.015. It still
  passes the rule (4 of 5 higher, +0.008).
- **Latent 8 keeps LOPO and lowers the study control.** LOPO is at the level of latent 32 and of raw
  genus (0.6245 against 0.6231 and 0.6256), and the study control falls by 0.039 in every seed, to
  0.808 against 0.896 for raw genus. This is the pattern the project looks for, though with no
  accuracy gain.
- **Against the Compendium:** in both databases a smaller latent lowers the study control, and 8
  ties with 16 on LOPO. The drop is smaller on PRIME (−0.039 against −0.168 for M2), and on PRIME
  latent 8 does not raise LOPO above latent 32.
- **Caveat:** as on the Compendium, a smaller latent holds less of everything. The study control
  falls, but it is still far above chance, and the gap does not shrink much (−0.0062).

## Per-class metrics on the Compendium and curatedMetagenomicData (03/11 action item)

Phase 0 gave PRIME's per-class metrics (balanced accuracy, macro/micro F1, precision and recall per
class). This repeats them on the other two databases. Neither database is merged with PRIME or with
the other.

**Design.** `experiments/per_class_metrics.py` reruns A (raw input + forest), M0 and M2 (latent 32)
with the round 7 setup, seeds 0–4, and keeps every prediction. Only the held-out evaluation is
rerun; the mixed baseline and study control are already in the round 6/7 files.

- Compendium: world region, 10 GroupKFold folds by project, at most 200 samples per project, scored
  projects ≥ 25 samples (`compendium_model.leave_projects_out`).
- curatedMetagenomicData: body site, leave one project out (`eval_tools.lopo_predictions`, the same
  loop as `validate.lopo`), relative abundance input.

Outputs go to `outputs/per_class/<base>/`, with `--config config_lowmem.yaml`.

**Fixed before running.**

- **Reproduction:** balanced accuracy and macro-F1 from the saved predictions must match the round 6
  and 7 runs, within 0.0005 for A and 0.005 for M0 and M2, per seed. A mismatch is reported first.
- **Per-class differences:** a difference between two models in one class counts only if, paired by
  seed, the mean recall (or precision) difference is above 0.05 in absolute value with the same
  sign in 5 of 5 seeds. Anything else is within noise.
- **Question carried over from PRIME:** do M0 and M2 shift errors between classes rather than
  reduce them?

**Reproduction.** All 30 runs (2 databases × 3 models × 5 seeds) match the saved balanced accuracy
and macro-F1 exactly (difference 0.0000; `reproduction.csv` in each folder). Scored samples: 22,304
from 89 held-out studies on curatedMetagenomicData, and 37,378 from 263 scored projects on the
Compendium (the round 6/7 counts of 22,387 and 37,492 include the projects below 25 samples, which
are trained on but not scored).

### curatedMetagenomicData (body site, 3 classes)

Mean of 5 seeds (`per_class.csv`, `summary.csv`).

| class (samples, studies) | A precision / recall | M0 precision / recall | M2 precision / recall |
|---|---|---|---|
| stool (20,966, 83) | 0.995 / 0.999 | 0.993 / 0.999 | 0.993 / 0.999 |
| oral cavity (834, 8) | 0.984 / 0.905 | 0.983 / 0.893 | 0.979 / 0.902 |
| skin (504, 6) | 0.963 / 0.912 | 0.972 / 0.875 | 0.970 / 0.858 |
| balanced accuracy | **0.939** | 0.922 | 0.920 |
| macro-F1 | **0.959** | 0.951 | 0.949 |
| micro-F1 | 0.994 | 0.992 | 0.992 |

- **Every error goes to stool** (`confusion_A.csv`): 8.9% of oral samples and 7.9% of skin samples
  are called stool; oral and skin are almost never confused with each other (0.6% and 0.9%). Stool
  is 94% of the scored samples.
- **The autoencoders lose skin recall to stool**, not to the other small class: skin → stool goes
  from 7.9% (A) to 11.8% (M0) and 13.4% (M2) (`confusion_M0.csv`, `confusion_M2.csv`).
  - M2 − A, skin recall: −0.054, 0 of 5 seeds higher. This is the only difference that passes the
    fixed rule (`paired_class.csv`).
  - M0 − A, skin recall: −0.037 (0 of 5); skin precision rises by +0.009 (M0) and +0.007 (M2), 5 of
    5, below the 0.05 threshold.
  - Oral and stool move by less than 0.013.
- **Over studies** (`paired.csv`, 95% bootstrap interval over the 89 studies):

  | comparison | Δ balanced accuracy [95% CI] | studies better / worse / tied | Wilcoxon p |
  |---|---|---|---|
  | M0 − A | −0.016 [−0.031, +0.001] | 5 / 10 / 74 | 0.17 |
  | M2 − A | −0.019 [−0.028, −0.002] | 4 / 11 / 74 | 0.03 |
  | M2 − M0 | −0.003 [−0.009, +0.011] | 7 / 4 / 78 | 0.70 |

  Most studies are tied because they sample stool only and every model gets them right.

### Compendium (world region, 7 classes)

Mean of 5 seeds (`per_class.csv`, `summary.csv`). Chance is 0.143; always guessing Europe and
Northern America gives an accuracy of 0.665.

| region (samples, projects) | A precision / recall | M0 precision / recall | M2 precision / recall |
|---|---|---|---|
| Europe and Northern America (24,858, 178) | 0.704 / 0.994 | 0.709 / 0.990 | 0.703 / 0.991 |
| Eastern and South-Eastern Asia (5,960, 46) | 0.779 / 0.065 | 0.720 / 0.086 | 0.733 / 0.080 |
| Sub-Saharan Africa (2,195, 18) | 0.723 / 0.374 | 0.708 / 0.357 | 0.686 / 0.310 |
| Central and Southern Asia (1,614, 11) | 0.724 / 0.282 | 0.671 / 0.322 | 0.655 / 0.264 |
| Australia/New Zealand (1,194, 10) | 0 / 0 | 0 / 0 | 0 / 0 |
| Northern Africa and Western Asia (833, 6) | 0 / 0 | 0 / 0 | 0 / 0 |
| Latin America and the Caribbean (724, 8) | 0 / 0 | 0.086 / 0.003 | 0.033 / 0.001 |
| balanced accuracy | 0.245 | **0.251** | 0.235 |
| macro-F1 | 0.263 | **0.271** | 0.253 |
| micro-F1 | 0.706 | 0.707 | 0.702 |

- **Almost every error goes to Europe and Northern America** (`confusion_A.csv`): 95% of
  Australia/New Zealand, 98% of Northern Africa and Western Asia, 93% of Eastern and South-Eastern
  Asia and about 60% of Central and Southern Asia and of Sub-Saharan Africa. The one other confusion
  is Latin America → Sub-Saharan Africa (18.5%; 81% go to Europe and Northern America).
- **Three regions are at or near zero recall** under every model: Australia/New Zealand and Northern
  Africa and Western Asia (exactly 0), and Latin America (at most 0.003). Eastern and South-Eastern Asia has 46 projects but a recall of 0.065.
- **When the forest names a minority region it is usually right** (precision 0.72–0.78), but it
  rarely does. The balanced accuracy is driven by recall on three regions.
- **M0 against A trades precision for recall on the two Asian regions** (`paired_class.csv`):

  | region | Δ recall (seeds higher) | Δ precision (seeds higher) |
  |---|---|---|
  | Central and Southern Asia | +0.041 (4) | **−0.054 (0)** |
  | Eastern and South-Eastern Asia | +0.021 (4) | **−0.060 (0)** |
  | Sub-Saharan Africa | −0.017 (1) | −0.015 (1) |

  Bold passes the fixed rule. M0 also gets a Latin America precision of +0.086 (5 of 5, passes the
  rule), but from a recall of 0.003, that is about 2 correct samples per seed out of 724, so it
  means nothing.
- **M2 against A loses on Sub-Saharan Africa** (recall −0.064, F1 −0.066, 0 of 5 higher) and on
  Central and Southern Asia precision (−0.069, 0 of 5). Against M0, M2 loses Central and Southern
  Asia recall (−0.059, 0 of 5).
- **Over studies** (`paired.csv`, 263 projects):

  | comparison | Δ balanced accuracy [95% CI] | studies better / worse / tied | Wilcoxon p |
  |---|---|---|---|
  | M0 − A | +0.006 [−0.007, +0.019] | 73 / 110 / 80 | 0.88 |
  | M2 − A | −0.010 [−0.023, +0.003] | 67 / 110 / 86 | 0.18 |
  | M2 − M0 | −0.016 [−0.022, −0.010] | 75 / 101 / 87 | 0.001 |

  M0's small mean gain comes from the Asian projects: 42 of the 56 improve. Of the 110 that get worse,
  90 are European or North American projects that lose a little recall (mean −0.004). This split by
  region was computed from the saved predictions (`predictions/A_s*.csv`, `M0_s*.csv`), with each
  project assigned to its majority region.

### Reading

- **On neither database do the autoencoders reduce errors.**
  - On curatedMetagenomicData they lose recall on the smallest class (skin) to the majority class
    (stool). They do not shift errors between the small classes.
  - On the Compendium, M0 shifts errors as on PRIME: more minority-region predictions, more of them
    wrong, and some recall lost elsewhere.
  - M2 is below A or tied on every class with a real difference.
- **The weak point is the same on all three databases: the majority class absorbs the minority
  classes.** On PRIME, LowerAirway goes to Oral and Gut and Nasal to Skin. On curatedMetagenomicData,
  oral and skin go to stool. On the Compendium, every region goes to Europe and Northern America.
  On the Compendium this is also a study effect: the minority regions have 6–18 projects each,
  against 178 for Europe and Northern America.
- **The Compendium's balanced accuracy of 0.245 comes from three regions** (Central and Southern
  Asia, Sub-Saharan Africa, and a little Eastern and South-Eastern Asia). Three regions sit at zero
  under every model, so the 7-class number hides the fact that the model works for only part of the
  map.

**Caveats.**

- M0 and M2 are at latent 32, the round 7 setting. The latent section shows that latent 8 and 16 do
  better on the Compendium; their per-class metrics were not run.
- Precision on a class with very few predictions (Latin America) is unstable and is not read.
- The oral and skin classes on curatedMetagenomicData come from 8 and 6 studies. The between-seed SD
  of their recall is 0.002–0.027, but which studies are in the database matters more, as on PRIME.

### Follow-up: latent 8 on the Compendium (22/11)

The latent section found latent 8 the best size on the Compendium (M0 LOPO 0.286 against 0.251 at
32). This asks whether that gain comes from finding more of the minority regions or from trading
errors, as M0 at 32 does.

**Design.** The same script, conditions `M0_z8` and `M2_z8` (latent 8, everything else as M0/M2),
seeds 0–4, `--config config_lowmem.yaml`. The results are written to the same folder and paired with
A, M0, M2 and each other.

**Fixed before running.**

- **Reproduction:** balanced accuracy and macro-F1 within 0.005 per seed of
  `outputs/round7/compendium/latent/runs.csv`.
- **Latent 8 "reduces errors" in a region** if, against the same model at latent 32 and against A,
  recall rises by more than 0.05 in 5 of 5 seeds without precision falling by more than 0.05 in 5 of
  5. A recall gain with a precision loss that passes the rule is a trade, as before.

**Reproduction.** All 10 runs match the saved latent runs exactly (`reproduction.csv`).

**Results** (mean of 5 seeds; `per_class.csv`, `summary.csv`, `paired_class.csv`, `paired.csv`,
`confusion_M0_z8.csv`, `confusion_M2_z8.csv`).

| region (projects) | recall A / M0 / **M0_z8** | precision A / M0 / **M0_z8** | recall M2 / **M2_z8** | precision M2 / **M2_z8** |
|---|---|---|---|---|
| Europe and Northern America (178) | 0.994 / 0.990 / **0.964** | 0.704 / 0.708 / **0.738** | 0.991 / **0.967** | 0.703 / **0.718** |
| Eastern and South-Eastern Asia (46) | 0.065 / 0.086 / **0.182** | 0.779 / 0.720 / **0.542** | 0.080 / **0.103** | 0.733 / **0.471** |
| Sub-Saharan Africa (18) | 0.374 / 0.357 / **0.435** | 0.723 / 0.708 / **0.671** | 0.310 / **0.376** | 0.686 / **0.594** |
| Central and Southern Asia (11) | 0.282 / 0.322 / **0.401** | 0.724 / 0.670 / **0.533** | 0.264 / **0.299** | 0.655 / **0.470** |
| Australia/New Zealand (10) | 0 / 0 / **0.004** | 0 / 0 / **0.058** | 0 / **0.002** | 0 / **0.046** |
| Latin America and the Caribbean (8) | 0 / 0.003 / **0.015** | 0 / 0.086 / **0.068** | 0.001 / **0.004** | 0.033 / **0.023** |
| Northern Africa and Western Asia (6) | 0 / 0 / **0.002** | 0 / 0 / **0.035** | 0 / **0** | 0 / **0.028** |
| balanced accuracy | 0.245 / 0.251 / **0.286** | | 0.235 / **0.250** | |
| micro-F1 | 0.706 / 0.707 / **0.714** | | 0.702 / **0.695** | |

- **No region passes the "reduces errors" rule.** Every recall gain of more than 0.05 comes with a
  precision loss of more than 0.05 in 5 of 5 seeds against at least one of the two references:
  - M0_z8 against A: Central and Southern Asia recall +0.119 / precision −0.191; Eastern and
    South-Eastern Asia +0.117 / −0.237; Sub-Saharan Africa +0.061 / −0.051. All 5 of 5.
  - M0_z8 against M0: Eastern and South-Eastern Asia +0.096 / −0.177 (5 of 5). Sub-Saharan Africa
    +0.078 (5 of 5) with precision −0.036, which would pass against M0, but fails against A by the
    −0.051 above. Central and Southern Asia recall +0.079 is higher in 4 of 5 seeds only.
  - M2_z8 against M2: Sub-Saharan Africa +0.067 / −0.091. Against A, no recall gain passes, and
    precision falls on three regions (−0.13 to −0.31).
- **Latent 8 sends fewer samples to Europe and Northern America.** For M0, Eastern and South-Eastern
  Asia → Europe and Northern America falls from 92.7% (A) to 78.4%, and Central and Southern Asia →
  Europe and Northern America from 60.7% to 44.3%. Part of those samples go to the right region,
  part to another wrong minority region (for example, Sub-Saharan Africa → Central and Southern Asia
  rises from 1.7% to 9.9%). European samples, in turn, are called a minority region more often
  (recall 0.994 → 0.964).
- **For M0, the trade is a net gain in samples, not only in balanced accuracy.** Micro-F1 (the share
  of samples correct) rises by +0.008 against A (5 of 5 seeds), and by +0.006 against M0 (4 of 5).
  For M2 it falls (−0.011 against A, −0.007 against M2, 0 of 5).
- **Over projects** (`paired.csv`, 263 projects):

  | comparison | Δ balanced accuracy [95% CI] | projects better / worse / tied | Wilcoxon p |
  |---|---|---|---|
  | M0_z8 − A | +0.041 [+0.025, +0.060] | 80 / 159 / 24 | 0.08 |
  | M0_z8 − M0 | +0.035 [+0.023, +0.047] | 77 / 160 / 26 | 0.03 |
  | M2_z8 − A | +0.005 [−0.010, +0.021] | 61 / 177 / 25 | < 0.0001 |
  | M2_z8 − M2 | +0.015 [+0.006, +0.024] | 66 / 172 / 25 | < 0.0001 |
  | M2_z8 − M0_z8 | −0.036 [−0.043, −0.028] | 72 / 167 / 24 | < 0.0001 |

  Most projects get worse, yet the pooled balanced accuracy rises. Split by majority region (from
  the saved predictions), M0_z8 against A improves 41 of 45 Eastern and South-Eastern Asian
  projects (mean +0.12), 9 of 11 Central and Southern Asian (+0.10) and 11 of 15 Sub-Saharan
  African (+0.06), and worsens 151 of 173 European and North American projects (mean −0.030). The
  Wilcoxon test counts projects, and the European ones are the majority, so its p does not measure
  the pooled gain.

**Reading.**

- Latent 8's LOPO gain on the Compendium is a move of predictions away from the majority region.
  It finds more of the minority regions but names them with lower precision, and it costs the
  majority region a little recall.
- Against the fixed rule this is a trade, not a reduction of errors. For M0, though, more samples are
  right in total (micro-F1 +0.008), so the trade is favourable. For M2 it is not.
- Three regions (Australia/New Zealand, Northern Africa and Western Asia, Latin America) stay below
  0.02 recall at latent 8 too.
- The study control falls at latent 8 (latent section). Together with this, a smaller latent seems
  to keep less of the features that tie a sample to the large European cohorts. That is a reading,
  not a test.

## Assessment: what changed since the 03/11 meeting (24/11)

A summary for the meeting after 03/11, comparing where the methods stood on 03/11 (latent 32 and raw
genus) with the best settings found since. Every number is from
`outputs/meeting_after_03nov/latent.csv`, `paired.csv`, `latent_paired.csv`, `feature_selection.csv`
and `round7.csv`, which repeat the sources cited in the sections above; mean of 5 paired seeds.

| | on 03/11 | now | change |
|---|---|---|---|
| Compendium, best LOPO | 0.251 (M0, latent 32) | 0.286 (M0, latent 8) | +0.035, 5 of 5 seeds |
| Compendium, best LOPO against raw genus (0.245) | +0.006 [−0.007, +0.019] | +0.041 [+0.025, +0.060] | the gain over raw genus becomes clear |
| Compendium, M0 study control (raw genus 0.774) | 0.565 (−27%) | 0.438 (−43%) | −0.127, 5 of 5 |
| Compendium, M2 study control | 0.508 (−34%) | 0.340 (−56%) | −0.168, 5 of 5; LOPO 0.250, at the raw-genus level |
| PRIME, M2 LOPO (raw genus 0.626) | 0.623 (latent 32) | 0.625 (latent 8) / 0.631 (latent 16) | +0.001 (3 of 5) / +0.008 (4 of 5) |
| PRIME, M2 study control (raw genus 0.896) | 0.847 (latent 32) | 0.808 (latent 8) | −0.039, 5 of 5 (−10% against raw genus) |
| PRIME, raw genus with feature selection | 0.626 | 0.633 (genera in ≥ 20 studies) | +0.008, study control +0.010 |

Masking adds +0.017 (Compendium) and +0.009 (curatedMetagenomicData) to M0's LOPO, nothing on PRIME,
and raises the study control everywhere. The 3 SD filter has no clear effect.

**Reading.**

- **The accuracy gains are small.** On PRIME, the database with the most body sites, only
  HistGradientBoosting raises LOPO by more than 0.008 (+0.021 over the forest on prev20), and it does
  so by pushing predictions toward the small classes: 39 studies get worse and 36 better. M2 at latent 16 passes the fixed rule against latent 32 only
  narrowly (4 of 5 seeds, SD of the difference 0.015), and is +0.006 against raw genus. On the
  Compendium, +0.041 is the only clear gain, from a low base (chance 0.143), and it is a trade: 159
  of 263 projects get slightly worse, and precision on the minority regions falls.
- **What changed is the study fingerprint.** Latent 8 removes much more of it than latent 32 did,
  without lowering LOPO: 56% on the Compendium (M2) and 10% on PRIME. That is the project's
  criterion. A smaller latent holds less of everything, though, so part of the drop may be less room
  rather than the model learning to ignore the study. What supports it is that LOPO does not fall
  with it.
- **The bottleneck does not seem to be the representation.** The errors sit in the small classes
  (LowerAirway recall 0, Nasal 0.19 on PRIME), and no change to the input (latent size, masking,
  feature selection, outlier filter) moved them. Phase 2 suggests part of them are label and
  sampling questions: sputum looks oral, and most "Nasopharynx" samples look like skin. Removing the
  study fingerprint helps generalisation but does not create the signal that separates these classes.
  The label decisions on LowerAirway and Nasal may matter more than the next autoencoder change.

## Assessment: what changed since the 24/11 meeting (28/11)

The tl;dv summary of the 24/11 meeting, checked against the code and the saved CSVs. **No new run
has been made since 24/11**; the best results are those of the 03/11 assessment above. This section
maps the new action items, corrects points of the summary that do not match the code, evaluates
the paper Prof. Rosen sent (DEBIAS-M) and proposes the next tests.

### Action items

| Item | Status | Where |
|---|---|---|
| Rerun the first column (accuracy) with k-fold | **Done already for PRIME**: a 10-fold `StratifiedGroupKFold` by study exists and tracks LOPO (r = 0.9905 over 13 conditions). A stratified 5-fold that mixes studies also exists (the "mixed" upper bound) | "Audit phase 0" above; `outputs/phase0/proxy_validation.csv`; `outputs_seeds_round5/ablation_seeds.csv` |
| Test leave-one-out and compare its runtime | **Done**: LOPO is the current design; runtimes below | `outputs/phase0/runs.csv` (`train_seconds`, `eval_seconds`) |
| Include runtimes in the report | Partly: PRIME table below; Compendium and curatedMetagenomicData not yet compiled | — |
| Study the scikit-learn cross-validation and metrics resources | Student, reading | — |
| Search for alternative batch-effect methods | Started: DEBIAS-M benchmarks six (ComBat, ConQuR, percentile normalization, voom-SNM, MMUPHin, PLSDA-batch) | below |
| Gail: send k-fold resources and the batch-effect paper | Paper received (Austin et al., Nat Microbiol 2025) | — |

### Points of the summary that do not match the code

- **"Trains on about 42% of projects (39 of 93), single random split."** No current evaluation does
  this. PRIME uses leave-one-project-out: each of the 92 scored projects is held out once and the
  forest is trained on all the others (`validate.lopo`). The Compendium uses 10 folds by project
  (`GroupKFold`). The origin of "39 of 93" should be clarified at the next meeting.
- **"M0 is a variational autoencoder, M2 is semi-supervised."** M0 is a plain (deterministic)
  autoencoder. M2 receives the study one-hot at the decoder input; neither sees body-site labels, so
  both are unsupervised with respect to the target.
- **"A smaller latent lowers accuracy (60–70%)."** Not in the saved runs: PRIME M2 LOPO is 0.625 at
  latent 8 against 0.623 at latent 32, and on the Compendium latent 8 raises M0 from 0.251 to 0.286
  (`outputs/meeting_after_03nov/latent.csv`). 0.62–0.63 is PRIME's LOPO level for every model.
- **"Does the autoencoder fit parameters to the training data?"** Pre-training is transductive: it
  sees the counts and study ids of every sample, held-out studies included, never their body-site
  labels; the forest is fit on training studies only. Whether that inflates LOPO has not been
  tested (test 3 below).
- **Study control.** It is not "how each study affects predictions". It is the plain accuracy of a
  forest that predicts the project from the same features: 3-fold `StratifiedKFold` over samples of
  the 87 projects with ≥ 40 samples, accuracy = (1/N) Σᵢ 1[ŷᵢ = projectᵢ], chance 1/87
  (`validate.project_control`).

### k-fold against leave-one-out, and runtimes (PRIME, genus)

Balanced accuracy, mean of seeds 0–2 (`outputs/phase0/proxy_validation.csv`); runtime in minutes
per seed, mean over the seeds run (`outputs/phase0/runs.csv`; LOPO seeds 0–4, k-fold seeds 0–2; same
machine, CPU). The autoencoder is pre-trained once per seed in both designs.

| Model | LOPO | 10-fold by study | LOPO min/seed | 10-fold min/seed |
|---|---|---|---|---|
| A, raw genus | 0.626 | 0.622 | 54.6 | 2.7 |
| M0 | 0.621 | 0.620 | 41.3 | 8.8 |
| M2 | 0.622 | 0.621 | 35.4 | 8.5 |

The 10-fold design gives the same numbers within 0.005 and is 4–20 times faster. Its caveat (above)
is that it shrinks the differences between raw genus and the autoencoders. Mixing studies in the
folds raises A from 0.626 to 0.808 (mixed stratified 5-fold, seeds 0–4,
`outputs_seeds_round5/ablation_seeds.csv`): that 0.18 gap is what LOPO protects against.

### The paper: DEBIAS-M (Austin et al., Nat Microbiol 2025)

**What it does.** One multiplicative correction factor per taxon per study, learned together with a
linear classifier. The loss is the prediction loss on training labels plus λ times the squared
distance between the studies' mean corrected profiles. Evaluated by leave-one-study-out on 35
studies (HIV, colorectal cancer from curatedMetagenomicData, cervical neoplasia, metabolites); it
beat ComBat, ConQuR, percentile normalization, voom-SNM, MMUPHin and PLSDA-batch in every benchmark.
The "online" version learns everything on training studies and fits only the new study's factors
afterwards, with no labels: compatible with our LOPO rules. The corrected abundances can feed a
random forest (`transform`).

**Where it applies to us.**

- **Compendium: the best fit.** All samples are gut, which is the method's similarity assumption.
  It answers Prof. Rosen's question (does batch correction raise region accuracy). Risk: each
  project comes from one region, so matching project means also pulls regions together; only the
  prediction loss resists that.
- **PRIME: the assumption fails.** The paper states it would not hold for data from different body
  sites, and 57 of 87 studies sample one site: matching study means would erase body site. Matching
  only within a body site would need the held-out study's body site, which is the target.
- **curatedMetagenomicData:** mostly stool, but the skin and oral studies are single-site, the same
  problem on a smaller scale.

**Practical limits.** The package (`pip install DEBIAS-M`; torch and pytorch-lightning) documents
binary targets only; `MultitaskDebiasMClassifier` with one task per region (one-vs-rest, shared
correction factors) is the closest fit and must be confirmed. Runtime grows quickly with the number
of studies (64 studies took under 15 min in the paper); the Compendium has about 263. It corrects
abundances but cannot change which taxa are detected, which the paper links to the 16S region.

### What the results point to

Unchanged from the 03/11 assessment: the errors sit in the small classes, and no change to the
representation moved them. Latent size is what lowered the study fingerprint. A batch-correction
method is a new direction worth one clean test, on the database where its assumption holds.

### Proposed tests (not run; waiting for agreement)

| Order | Test | Question | Criterion fixed in advance | Cost (CPU) |
|---|---|---|---|---|
| 1 | Report k-fold and runtimes | Answers two action items with saved runs | — | 0 h |
| 2 | DEBIAS-M on the Compendium | Does it raise region accuracy on held-out projects or lower the study control? Online version, the same 10 folds by project; its linear model and our forest on `transform` output; seeds 0–4 | The round 7 rule against raw genus (0.245, study control 0.774), and reported next to M0 latent 8 (0.286) | Unknown: smoke test on 30, 60 and 120 projects first; stop and ask if the full run extrapolates beyond 24 h |
| 3 | Inductive autoencoder | Does transductive pre-training inflate accuracy? M0 and M2 latent 8, pre-trained per fold on training studies only, 10-fold proxy, seeds 0–2 | Transductive is kept if the inductive proxy is within 0.005 (mean of 3 seeds); otherwise the inductive numbers replace it | About 8 h |
| 4 | DEBIAS-M on PRIME | Only if test 2 helps: does it erase body site, as the paper predicts? | Same rule against raw genus | Depends on test 2 |

## DEBIAS-M on the Compendium (test 2 of the 28/11 assessment, 28–30/11)

**Design.** `experiments/debiasm_compendium.py`, run in its own environment
(`C:\Users\vinic\venvs\debiasm`, numpy 1.26). It uses the round 6 Compendium design: target world region
(7 classes), at most 200 scored samples per project, 10 `GroupKFold` folds by project, and the forest
from `config.yaml`. Seeds 0–4.

- **Condition A:** raw genus counts (1,466 taxa), rerun in the same environment.
- **Condition D:** DEBIAS-M, which learns one factor per (project, taxon) together with a softmax linear head.
  - It is fit separately in each fold on the training projects' labels.
  - The held-out projects enter only the batch-similarity term, without labels (the online setting).
  - The corrected abundances feed the same forest, scored as `lopo_foldmodel_*`.
  - DEBIAS-M's own linear head is scored as `lopo_head_*`.
- **Hyperparameters:** the package defaults (similarity strength 10⁴, learning rate 0.005, minibatch 16,
  early stopping on a 10% validation split, minimum 25 epochs).
  - 47 of the 50 folds stopped at 25–26 epochs; the other three at 28, 30 and 32 (the fold files,
    checked 12/12/2026; this line said "every fold" before).
- **Speed:** the similarity loss is vectorized (`FastDebiasM`) without changing it.
  `experiments/debiasm_loss_check.py` gives the same loss and gradients as the package's
  `PL_DEBIASM` (relative difference 1.2e-7).
- **Runtime:** training took 3.5–4.5 h per seed on CPU.

**Criteria fixed before the full run** (`outputs/debiasm/compendium/criteria.md`): DEBIAS-M helps only if
both hold.

1. The study control falls by at least 0.02 on average, and is lower in at least 4 of 5 seeds.
2. The region LOPO of the fold model falls by no more than 0.01.

**Results** (`outputs/debiasm/compendium/debiasm_paired.csv`, `debiasm_runs.csv`; 5 seeds, paired, D − A):

| Metric | A | D | D − A (mean ± SD) | Seeds D better |
|---|---|---|---|---|
| LOPO balanced accuracy (forest on corrected data, fold model) | 0.2296 | 0.1442 | −0.0854 ± 0.0017 | 0/5 |
| LOPO macro-F1 (same) | 0.2432 | 0.1179 | −0.1254 ± 0.0023 | 0/5 |
| LOPO balanced accuracy (DEBIAS-M linear head) | 0.2296 | 0.1539 | −0.0757 ± 0.0023 | 0/5 |
| Mixed 5-fold | 0.4146 | 0.3481 | −0.0665 ± 0.0009 | — |
| Study control | 0.7742 | 0.6990 | −0.0751 ± 0.0018 | 5/5 (lower) |
| Country control | 0.6249 | 0.5408 | −0.0842 ± 0.0011 | 5/5 (lower) |

Chance for 7 balanced regions is 0.143.

**Verdict:**
- Criterion 1 passes: the study control falls by 0.075 in every seed.
- Criterion 2 fails: region LOPO falls by 0.085, close to chance.
- DEBIAS-M therefore trades region accuracy for less study signal, as the autoencoders did, and it does
  so much more strongly. Its own linear head does no better (0.154).

**Reading.** This is the risk named in the 28/11 assessment. Each Compendium project comes from one
region, so pulling the projects' mean profiles together also pulls the regions together. With default
settings the prediction loss does not hold region apart.

**Caveats:**
- **Defaults only.** A weaker similarity strength may give a better trade; it was not tuned, and tuning
  needs nested folds.
- **Different baseline.** Baseline A gives LOPO 0.230 in this environment, against 0.245 in round 6
  (`outputs/round6/compendium/model_runs.csv`). The mixed baseline and the study control match round 6.
  The cause is the fold assignment under numpy 1.26 versus 2.2, confirmed 12/12/2026: the same forest
  on the two partitions gives 0.2311 and 0.2464 for seed 0 (section "Code audit and test plan").
  D − A is therefore valid only within this environment.
- **Secondary metric.** `lopo_balacc` for D in the CSV (0.205) is the forest scored on the out-of-fold
  corrected matrix with the same GroupKFold split. Each of its training rows was corrected by a fold
  model that saw the test fold's labels, so it is not the criterion metric (corrected 12/12/2026; this
  line said "a new fold split" before).
- **Not tested on PRIME.** The 28/11 assessment predicted that the similarity term would erase body site
  there, and the Compendium result makes that more likely, not less.

## Linear controls for the autoencoders: PCA and NMF (PRIME genus, 30/11–07/12)

**Question.** Is the autoencoders' effect explained by compressing to 32 dimensions alone? The design was
approved on 29/11 (`experiments/linear_controls.py`).

The arms use the same input as the autoencoders, log1p(counts / depth × 10⁴), and a 32-dimension
latent. The latent feeds the same forest, LOPO and study control as before. Seeds 0–4 are paired with
M0 and M2 from `outputs_dl/round5/dl_runs.csv` and with A from `outputs_seeds_round5/ablation_seeds.csv`.

- **P0:** PCA fit on every sample, held-out studies included, without labels. It is transductive, like the
  autoencoders.
- **P1:** PCA fit only on each fold's training samples, as `Pipeline(PCA, forest)`. It is inductive.
- **N0:** NMF fit transductively on every sample.

Before pairing, M0 seed 0 was rerun in the current environment and reproduced exactly: LOPO 0.6221 and
study control 0.8796 (`outputs/round7/prime/reproduce_m0/reproduction.csv`).

**Criteria fixed in advance** (script docstring):

1. M0 beats arm X if mean(M0 − X) LOPO > +0.005, with M0 higher in 5 of 5 seeds.
2. M2 beats X if mean(M2 − X) LOPO ≥ −0.005, and its study control is ≤ −0.02 lower, in 5 of 5 seeds.
3. The transductive fit matters if |mean(P0 − P1) LOPO| ≥ 0.005.

**Means, 5 seeds each** (`outputs/linear_controls/runs.csv`; M0, M2 and A from the files above):

| Arm | LOPO balanced accuracy | Study control |
|---|---|---|
| A, raw genus (4,593 taxa) | 0.6256 | 0.8961 |
| M0, plain autoencoder | 0.6240 | 0.8778 |
| M2, study one-hot at the decoder | 0.6231 | 0.8466 |
| P0, PCA, transductive | 0.6272 | 0.8491 |
| P1, PCA, training folds only | 0.6229 | 0.8460 |
| N0, NMF, transductive | 0.6102 | 0.8609 |

**Paired differences** (`outputs/linear_controls/paired_summary.csv`, `verdict.csv`; 5 seeds; "seeds"
counts the seeds in which the first arm is better: higher LOPO, lower control):

| Comparison | Δ LOPO (mean; seeds) | Δ study control (mean; seeds) | Verdict |
|---|---|---|---|
| M0 − P0 | −0.0032 (1/5) | +0.0287 (0/5) | not shown |
| M0 − P1 | +0.0011 (4/5) | +0.0318 (0/5) | not shown |
| M0 − N0 | +0.0138 (5/5) | +0.0168 (0/5) | M0 beats N0 on LOPO |
| M2 − P0 | −0.0041 (1/5) | −0.0025 (4/5) | not shown |
| M2 − P1 | +0.0002 (2/5) | +0.0006 (1/5) | not shown |
| M2 − N0 | +0.0129 (5/5) | −0.0143 (5/5) | not shown: control under the 0.02 threshold |
| P0 − P1 | +0.0043 (5/5) | +0.0031 (0/5) | transductive fit does not matter, by the threshold |
| P0 − A | +0.0016 (4/5) | −0.0470 (5/5) | — |

**Reading:**
- **PCA matches the autoencoders.** A PCA fit only on training folds (P1) matches M2 on both metrics,
  within 0.001. It also carries 0.03 less study signal than M0 at the same LOPO.
- **Most of the autoencoders' effect comes from compression.** The fall in study control that earlier
  rounds credited to the autoencoders is mostly the effect of compressing to 32 dimensions: PCA alone
  lowers it by 0.047 against raw genus, in every seed. A non-linear model is not needed for that.
- **NMF is the weakest compression.** It is the only linear arm that an autoencoder (M0) beats on LOPO,
  by 0.014.
- **LOPO did not move.** No representation moved it: every arm sits between 0.61 and 0.63, as in the
  rounds before.
- **The transductive fit gives a small but consistent gain.** P0 is 0.0043 above P1 in all 5 seeds. That
  is below the fixed threshold, so the transductive autoencoder numbers are kept. It should be reported as
  a small consistent gain, not as zero.

**Caveats:**
- M0 and M2 are the saved round 5 runs; only M0 seed 0 was rerun.
- P2 (per-study-centered PCA) was not run.
- The free-RAM guard was lowered from 5 to 4 GB for these runs. The results are unaffected; it only
  limits when the script will start.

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

## Code audit and test plan (12/12/2026)

Three read-only audits covered the PRIME evaluation path, the autoencoder scripts and the
Compendium/HMC scripts. Below, *verified* means rerun or checked in code here; *read* means found by
reading and not rerun. The decision log is `.audit/audit_and_tests.tsv`.

### Findings that change numbers or block tests

| # | Finding | Status |
|---|---|---|
| 1 | Compendium GroupKFold folds depend on the numpy version. sklearn sorts projects by size with an unstable sort, and 118 of 275 projects are capped at exactly 200 samples. Numpy 1.26 (DEBIAS-M env) and 2.2 (main env) put 166 of 275 projects (26,581 of 37,492 samples) in different folds. The same forest, seed 0, gives A's region LOPO 0.2311 on one partition and 0.2464 on the other. This gap (0.015) is about ten times the seed SD, and as large as the M2 − A effect of round 6. | Verified. Fixed for new arms: `experiments/compendium_folds.py` writes the DEBIAS-M partition to `outputs/round6/compendium/folds_groupkfold10.csv`. |
| 2 | `paper_methods.py --subdir reproduce` (the example command in CLAUDE.md) overwrote the saved Compendium M0/M2 baseline, then compared the run with itself. | Verified. Fixed: the script refuses that folder. The baseline file is unchanged (md5 checked). |
| 3 | The R² rows of "What the latent carries" (round 7 fingerprint) used `cv=3` without shuffling on rows grouped by study. | Verified in code. Fixed: shuffled 3-fold, `--content-only` rerun (T3). |
| 4 | `instrument_correction_hmc.py` filed Illumina MiniSeq (438 samples, 346 scored) as iSeq. | Verified. Fixed. |
| 5 | `instrument_correction_hmc.py`'s DEBIAS-M arm cannot fit 7 regions: `DebiasMClassifier` dispatches to the multiclass trainer, which raises TypeError under Lightning 1.9.5. Its "raw" arm uses all 4,680 taxa, not A's 1,466, and its project fingerprint is not `validate.project_control`. | Reproduced and fixed 14/12 ("T5: the instrument script" below). Raw and project-batch arms reproduce the saved A and D at seed 0. |
| 6 | DEBIAS-M fold files (`folds/s*_k*.npz`) hold no sample ids. A resume under another numpy would fill the wrong rows with no error, because fold sizes match. | Read. Fixed in `debiasm_prime.py` (fold files store and check sample ids), not in `debiasm_compendium.py`. Saved runs are unaffected (one environment). |
| 7 | On PRIME, the American Gut Project is 65.1% of the pooled LOPO samples (82.9% of Gut). Accuracy, weighted F1 and micro F1 therefore mostly measure that one study. | Verified on `outputs/phase0/predictions/A_lopo_s0.csv.gz`. Report the new columns with this caveat. |
| 8 | DEBIAS-M on PRIME is blocked. `compendium_model.evaluate` reads `region` and `iso`. GroupKFold(10) would put AGP alone in one fold. The estimated peak memory (8–9 GB) is above the free RAM (6–8 GB). The logistic init mis-maps classes if a fold lacks one. | Read. Addressed in `debiasm_prime.py` (own evaluation, frozen proxy folds, chunked correction, class check) and T4 ran. |
| 9 | Resume logic in `ablation_seeds`, `linear_controls`, `paper_methods` and `dl_extended` keys rows by name and seed only. A rerun after a code change replays old rows. | Read. Not fixed. Use a fresh output folder. |

Wrong statements corrected in place: the DEBIAS-M epoch counts, D's secondary `lopo_balacc` and the
fold-cause sentence ("DEBIAS-M on the Compendium"); the latent R² rows (round 7 fingerprint);
CLAUDE.md's description of the study control (a stratified 3-fold over samples, not over studies)
and of the Compendium M0/M2 baseline file.

### Tests

Criterion for every comparator arm, fixed before running (the DEBIAS-M rule of 28/11): against A,
the study control falls by ≥ 0.02 on average and is lower in ≥ 4 of 5 seeds, and LOPO balanced
accuracy falls by ≤ 0.01 on average.

| Test | Question | Cost (CPU) | Status |
|---|---|---|---|
| T1 | PCA(32) on the Compendium (A, P0 transductive, P1 per fold), paired with D on D's folds | ~1 h | Run (below) |
| T2 | The full metric set on PRIME for A, P0, P1 (accuracy, balanced accuracy, weighted/macro/micro F1, balanced study control) | ~3 h | Run (below) |
| T3 | What the M0/M2 latent holds (depth, detected genera, unassigned share), with shuffled folds | ~45 min | Run (below) |
| T4 | DEBIAS-M on PRIME (body site), same rule, beside A, P0 and P1 on the frozen 10-fold proxy by study (`outputs/phase0/proxy_folds.csv`) | about 22 h measured for D (30–40 h had been estimated) | Run 13–14/12 (below); D fails the criterion |
| T5 | Instrument correction on the Compendium, paired with A and D | Needs finding 5 fixed first | Fixed and gated 14/12; DEBIAS-M by instrument run for 5 seeds (15-16/12), criterion met in 0 of 5; the four CLR corrections run at seed 0 only (below) |
| T6 | The full metric set for M0/M2, on PRIME and the Compendium (retrained; about 27 min per seed and model on PRIME, 10 min on the Compendium, training and scoring) | about 6 h measured | Run 14/12 (below) |

### T1 results: PCA(32) on the Compendium (world region), beside A and DEBIAS-M

Same 37,492 samples, the frozen D folds, seeds 0–4 (n = 5 each); LOPO scored on 37,378 samples of
263 projects. A was rerun and matches `debiasm_runs.csv` within 0.001 in all 5 seeds (the run's gate).
Sources: `outputs/compendium_linear/summary.csv`, `paired.csv`, `verdict.csv`; D from
`outputs/debiasm/compendium/debiasm_runs.csv`, its full LOPO metrics rebuilt from the saved fold
predictions into `outputs/compendium_linear/d_full_metrics.csv` (balanced accuracy and macro F1 equal
the saved ones).

Region LOPO (mean ± SD over 5 seeds):

| Arm | Accuracy | Balanced accuracy | F1 (weighted) | Macro F1 | Micro F1 |
|---|---|---|---|---|---|
| A, raw genus | 0.699 ± 0.001 | 0.230 ± 0.002 | 0.604 ± 0.002 | 0.243 ± 0.002 | 0.699 ± 0.001 |
| P0, PCA(32) on all 93,612 samples | 0.699 ± 0.000 | 0.229 ± 0.000 | 0.614 ± 0.000 | 0.245 ± 0.001 | 0.699 ± 0.000 |
| P1, PCA(32) per fold | 0.699 ± 0.001 | 0.231 ± 0.001 | 0.615 ± 0.001 | 0.248 ± 0.001 | 0.699 ± 0.001 |
| D, DEBIAS-M + forest | 0.664 ± 0.000 | 0.144 ± 0.000 | 0.534 ± 0.000 | 0.118 ± 0.000 | 0.664 ± 0.000 |

Mixed 5-fold and study control (mean ± SD over 5 seeds):

| Arm | Mixed accuracy | Mixed balanced acc. | Mixed F1 (weighted) | Mixed macro F1 | Study control | Study control, balanced |
|---|---|---|---|---|---|---|
| A | 0.792 ± 0.000 | 0.415 ± 0.001 | 0.747 ± 0.000 | 0.477 ± 0.001 | 0.774 ± 0.001 | 0.740 ± 0.002 |
| P0 | 0.769 ± 0.000 | 0.370 ± 0.001 | 0.718 ± 0.001 | 0.428 ± 0.002 | 0.536 ± 0.002 | 0.507 ± 0.002 |
| P1 | 0.775 ± 0.001 | 0.384 ± 0.001 | 0.726 ± 0.001 | 0.444 ± 0.002 | 0.541 ± 0.001 | 0.512 ± 0.002 |
| D | n/a | 0.348 ± 0.000 | n/a | n/a | 0.699 ± 0.001 | n/a |

Micro F1 equals accuracy (one label per sample); it is shown because CLAUDE.md asks for it. D's mixed
accuracy, F1 and balanced study control are n/a: `debiasm_compendium.py` saved only the balanced mixed
score and the study control accuracy, and no mixed predictions.

Paired differences against A (n = 5; criterion fixed before the run):

| Arm | Δ LOPO balanced acc. | Δ study control | Seeds with lower control | Verdict |
|---|---|---|---|---|
| P0 | −0.001 ± 0.001 | −0.238 ± 0.002 | 5/5 | meets the criterion |
| P1 | +0.002 ± 0.001 | −0.234 ± 0.001 | 5/5 | meets the criterion |
| D | −0.085 ± 0.002 | −0.075 ± 0.002 | 5/5 | fails (LOPO falls) |

**Reading.**

- PCA(32) lowers the study control by 0.23 with no loss in region LOPO, in all 5 seeds. Fit
  transductively (P0) or inside each fold (P1), the result is the same.
- A one-seed diagnostic gives 0.772 for the study control on the same log1p(counts / depth × 10⁴)
  input without PCA, against 0.772 for A. The drop therefore comes from compressing to 32 dimensions,
  not from the depth normalisation. The script is
  `.audit/depth_diag.py` (one seed; run from `bodysite_xproject/`).
- **The caveat that limits this.** Region LOPO is close to its floor for every arm. Balanced accuracy
  is 0.23 against 1/7 = 0.143, and accuracy is 0.70 against 0.665 for always predicting Europe &
  Northern America. "LOPO did not fall" therefore says little: there was little transferable region
  signal to lose. Mixed balanced accuracy falls by 0.03–0.04 (accuracy by about 0.02), so the
  compression also drops detail that helps within studies.
- DEBIAS-M is at chance: balanced accuracy 0.144, with accuracy equal to the majority-class rate. Its
  trade is unchanged from "DEBIAS-M on the Compendium".

### T2 results: the full metric set on PRIME (body site), A, P0 and P1

Same 47,382 samples (sites in ≥ 5 studies), seeds 0–4 (n = 5 each). LOPO is scored on 47,330
samples of the 92 held-out projects; the study control uses the 87 studies with ≥ 40 samples. Each
row was checked against the saved file (`outputs_seeds_round5/ablation_seeds.csv` for A,
`outputs/linear_controls/runs.csv` for P0 and P1): LOPO balanced accuracy, mixed balanced accuracy and
study control all match within 0.001 in all 15 rows (the run's gate). LOPO predictions were read from
the saved files where they existed (A, all seeds; P0 and P1, seed 0) and recomputed for the rest.
Sources: `outputs/prime_complete_metrics/runs.csv`, `summary.csv`, `predictions/`.

Body-site LOPO (mean ± SD over 5 seeds):

| Arm | Accuracy | Balanced accuracy | F1 (weighted) | Macro F1 | Micro F1 |
|---|---|---|---|---|---|
| A, raw genus | 0.887 ± 0.001 | 0.626 ± 0.001 | 0.882 ± 0.001 | 0.610 ± 0.002 | 0.887 ± 0.001 |
| P0, PCA(32) on all samples | 0.890 ± 0.000 | 0.627 ± 0.001 | 0.888 ± 0.000 | 0.626 ± 0.001 | 0.890 ± 0.000 |
| P1, PCA(32) per fold | 0.888 ± 0.000 | 0.623 ± 0.002 | 0.885 ± 0.000 | 0.622 ± 0.001 | 0.888 ± 0.000 |

Mixed 5-fold and study control (mean ± SD over 5 seeds):

| Arm | Mixed accuracy | Mixed balanced acc. | Mixed F1 (weighted) | Mixed macro F1 | Study control | Study control, balanced |
|---|---|---|---|---|---|---|
| A | 0.951 ± 0.000 | 0.808 ± 0.001 | 0.949 ± 0.000 | 0.844 ± 0.000 | 0.896 ± 0.001 | 0.641 ± 0.003 |
| P0 | 0.945 ± 0.000 | 0.771 ± 0.002 | 0.942 ± 0.000 | 0.798 ± 0.003 | 0.849 ± 0.001 | 0.496 ± 0.002 |
| P1 | 0.946 ± 0.000 | 0.776 ± 0.001 | 0.943 ± 0.000 | 0.804 ± 0.002 | 0.846 ± 0.001 | 0.485 ± 0.002 |

Micro F1 equals accuracy (one label per sample); it is shown because CLAUDE.md asks for it. The
American Gut Project is 65.1% of the LOPO samples, so accuracy, weighted F1 and micro F1 mostly
measure that one study.

Paired differences against A (mean ± SD over 5 seeds; in brackets, the seeds in which the arm is
lower):

| Arm | Δ LOPO acc. | Δ LOPO balanced | Δ LOPO F1 (w) | Δ LOPO macro F1 | Δ mixed balanced | Δ study control | Δ control, balanced | Verdict |
|---|---|---|---|---|---|---|---|---|
| P0 | +0.003 ± 0.001 [0/5] | +0.002 ± 0.001 [1/5] | +0.005 ± 0.001 [0/5] | +0.016 ± 0.002 [0/5] | −0.037 ± 0.002 [5/5] | −0.047 ± 0.001 [5/5] | −0.145 ± 0.002 [5/5] | meets the criterion |
| P1 | +0.000 ± 0.001 [1/5] | −0.003 ± 0.001 [5/5] | +0.003 ± 0.001 [0/5] | +0.012 ± 0.001 [0/5] | −0.032 ± 0.001 [5/5] | −0.050 ± 0.000 [5/5] | −0.156 ± 0.001 [5/5] | meets the criterion |

**Reading.**

- The verdict is the one of "Linear controls for the autoencoders": both PCA arms lower the study
  control by about 0.05 in 5 of 5 seeds, and LOPO balanced accuracy moves by less than 0.003.
- The balanced study control falls three times as far (0.641 → 0.496 for P0). The plain control is
  dominated by the American Gut Project, which stays easy to name. For the smaller studies PCA removes
  much more of the study signal than the plain number shows.
- LOPO macro F1 rises by 0.012–0.016 while balanced accuracy stays flat. Per class (5-seed means from
  the saved predictions), Nasal F1 rises 0.286 → 0.337 and Lower airway 0.000 → 0.024, while
  Urogenital recall falls 0.851 → 0.775 and its precision rises 0.725 → 0.792. This is a trade between
  classes, not a gain: balanced accuracy, the mean recall, does not move.
- Mixed balanced accuracy falls by 0.03–0.04, so the compression drops detail that helps within
  studies, as on the Compendium.

### T3 results: what the M0/M2 latent holds, with shuffled folds

`fingerprint_diagnosis.py --content-only` retrained M0 and M2 (seed 0, same settings as round 7) and
reran section 4 with a shuffled 3-fold (`outputs/fingerprint/content_shuffled/latent_content.csv`).
The four balanced accuracies reproduce the round 7 file to the fourth decimal, so the retrained latents
are the same and only the R² folds changed. The regressor is a random forest (100 trees).

| | M0 | M2 | Round 7 value (invalid), M0 / M2 |
|---|---|---|---|
| detected genera, R² | 0.803 | 0.792 | 0.690 / 0.661 |
| unassigned share, R² | 0.730 | 0.735 | 0.597 / 0.607 |
| log depth, R² | 0.640 | 0.636 | −0.056 / −0.091 |

**Reading.** The round 7 sentence "Depth is not in the latent" is wrong. With shuffled folds (studies
mixed) the latent predicts 64% of the variance of log depth, in M0 and M2 alike. The unshuffled R²
near zero says this reading does not transfer to unseen studies. The input is normalised per sample, so
depth most likely enters through which genera are detected: deeper samples detect more of them
(inference, not tested). The residualisation result (removing the linear part of depth, detected
genera and unassigned share barely changes the study control, M2 0.847 → 0.842) is a separate
calculation and is not affected.

### T4 results: DEBIAS-M on PRIME (body site), beside A, P0 and P1

Same 47,382 samples as T2, seeds 0–4 (n = 5 each). **The target metric is not LOPO.** DEBIAS-M is
too slow to train once per study, so all four arms use the frozen 10-fold split by study
(`outputs/phase0/proxy_folds.csv`), scored on 47,330 samples. On that split A, P0 and P1 give
balanced accuracy 0.622, 0.625 and 0.621, against 0.626, 0.627 and 0.623 in LOPO (T2). D is DEBIAS-M
with default settings, then the same forest. Every seed stopped at the floor of 25 epochs
(`min_epochs`), so the floor set the training length, and no other setting was tried; the test fold's
labels are never used. It ran in the DEBIAS-M environment (numpy 1.26). Sources:
`outputs/debiasm/prime/runs.csv`, `summary.csv`, `paired.csv`, `verdict.csv`, `predictions/`.

Checks: A and P0 reproduce T2's mixed scores and study control exactly in all seeds. P1 differs by at
most 0.002 (balanced study control), presumably the environment (not tested). The five k-fold metrics
recomputed from the saved predictions match `runs.csv` within 0.0001.

Body-site 10-fold by study (mean ± SD over 5 seeds):

| Arm | Accuracy | Balanced accuracy | F1 (weighted) | Macro F1 | Micro F1 |
|---|---|---|---|---|---|
| A, raw genus | 0.889 ± 0.001 | 0.622 ± 0.001 | 0.883 ± 0.001 | 0.607 ± 0.003 | 0.889 ± 0.001 |
| P0, PCA(32) on all samples | 0.891 ± 0.000 | 0.625 ± 0.001 | 0.888 ± 0.000 | 0.623 ± 0.001 | 0.891 ± 0.000 |
| P1, PCA(32) per fold | 0.886 ± 0.000 | 0.621 ± 0.001 | 0.883 ± 0.000 | 0.616 ± 0.001 | 0.886 ± 0.000 |
| D, DEBIAS-M + forest | 0.873 ± 0.001 | 0.573 ± 0.001 | 0.862 ± 0.001 | 0.555 ± 0.002 | 0.873 ± 0.001 |
| D, DEBIAS-M's own classifier | 0.771 ± 0.001 | 0.433 ± 0.002 | 0.770 ± 0.001 | 0.431 ± 0.002 | 0.771 ± 0.001 |

Mixed 5-fold and study control (mean ± SD over 5 seeds):

| Arm | Mixed accuracy | Mixed balanced acc. | Mixed F1 (weighted) | Mixed macro F1 | Study control | Study control, balanced |
|---|---|---|---|---|---|---|
| A | 0.951 ± 0.000 | 0.808 ± 0.001 | 0.949 ± 0.000 | 0.844 ± 0.000 | 0.896 ± 0.001 | 0.641 ± 0.003 |
| P0 | 0.945 ± 0.000 | 0.771 ± 0.002 | 0.942 ± 0.000 | 0.798 ± 0.003 | 0.849 ± 0.001 | 0.496 ± 0.002 |
| P1 | 0.946 ± 0.000 | 0.776 ± 0.001 | 0.943 ± 0.000 | 0.804 ± 0.002 | 0.846 ± 0.001 | 0.485 ± 0.003 |
| D | 0.943 ± 0.000 | 0.773 ± 0.001 | 0.940 ± 0.000 | 0.810 ± 0.001 | 0.872 ± 0.000 | 0.557 ± 0.003 |

Micro F1 equals accuracy (one label per sample). The American Gut Project is 65% of the scored
samples.

Paired differences against A (mean ± SD over 5 seeds; in brackets, seeds in which the arm is lower):

| Arm | Δ accuracy | Δ balanced acc. | Δ F1 (w) | Δ macro F1 | Δ mixed balanced | Δ study control | Δ control, balanced | Verdict |
|---|---|---|---|---|---|---|---|---|
| P0 | +0.002 ± 0.001 [0/5] | +0.003 ± 0.002 [0/5] | +0.005 ± 0.001 [0/5] | +0.016 ± 0.004 [0/5] | −0.037 ± 0.002 [5/5] | −0.047 ± 0.001 [5/5] | −0.145 ± 0.002 [5/5] | meets the criterion |
| P1 | −0.002 ± 0.001 [5/5] | −0.001 ± 0.001 [4/5] | +0.000 ± 0.001 [1/5] | +0.010 ± 0.003 [0/5] | −0.032 ± 0.001 [5/5] | −0.050 ± 0.001 [5/5] | −0.155 ± 0.001 [5/5] | meets the criterion |
| D | −0.016 ± 0.001 [5/5] | −0.050 ± 0.002 [5/5] | −0.020 ± 0.001 [5/5] | −0.052 ± 0.004 [5/5] | −0.035 ± 0.001 [5/5] | −0.024 ± 0.001 [5/5] | −0.084 ± 0.005 [5/5] | fails (balanced accuracy falls) |

**Reading.**

- DEBIAS-M fails on PRIME: it lowers the study control by 0.024 but loses 0.050 of balanced accuracy,
  in 5 of 5 seeds. It is the same trade as on the Compendium (−0.075 control, −0.085 region LOPO).
- PCA(32) does better on both target measures: about twice the drop in study control, with no loss in
  the 10-fold score. Mixed balanced accuracy does fall (0.037 for P0, 0.032 for P1, 0.035 for D).
- D's forest reads normalised corrected abundances and A reads raw counts. Normalisation alone is
  unlikely to explain the loss: in LOPO, relative abundance moved body-site balanced accuracy by
  +0.006 (the prevalence and normalisation tests above).
- D's loss is in Nasal (recall 0.170 → 0.067), Skin (0.864 → 0.729) and Urogenital (0.856 → 0.793);
  Gut and Oral recall do not move. Over the 92 held-out studies (seed 0), D is better than A in 15,
  worse in 45 and tied in 32.
- Outside the American Gut Project, balanced accuracy (seed 0) falls from 0.619 to 0.566.
- D's mixed score and study control are computed on rows corrected by 10 different fold models, and a
  study sits in one fold. The differences between those models could make studies easier to tell
  apart, so D's control may be overstated (inference, not tested).

### T5: the instrument script, fixed (14/12/2026); seed 0 run (15/12); DEBIAS-M by instrument, 5 seeds (16/12)

`experiments/instrument_correction_hmc.py` now evaluates on the design of T1 and the DEBIAS-M test,
so every method pairs with A and D by seed: the same 37,492 drawn samples, 1,466 genera, frozen
folds, forest and study control. It adds an instrument control (the study control's forest and
splits, guessing the instrument family) and reports the five metrics. Before, the DEBIAS-M arm
raised `TypeError` with 7 regions, the raw arm used 4,680 genera, and the study control was its own.

Checks, seed 0: `raw` matches the saved A and `debiasm_project` (D, read from the saved fold fits)
matches the saved D within 0.001 on region LOPO, mixed balanced accuracy and study control. All
methods pass the `--smoke` run; `debiasm_instrument` needs the DEBIAS-M environment. A, D and DEBIAS-M by
instrument have 5 seeds (16/12, below); the four CLR corrections have seed 0 only.

**The two location/scale corrections add instrument signal (measured; method unchanged).** 96% of the
entries are zeros. Subtracting each instrument's mean moves the zeros by an amount that depends on
the instrument, so the forest can read the instrument from them. On 3 folds of projects with 20 trees
(`.audit/t5_zero_diag.py`), the balanced instrument control is 0.629 on uncorrected CLR, 0.996 after
centring with one fit on all samples, and 0.630 when the zeros keep their uncorrected value. This is
not an effect of mixing fold fits.

**Zero-preserving variants (added 15/12).** `center_nonzero_instrument` and
`combat_nonzero_instrument` take each instrument's mean (and sd) from the non-zero counts only and
move only those entries; a zero keeps its uncorrected CLR value, and a taxon with fewer than 10
non-zero counts of an instrument in training is left alone for it (fixed before any run). They are
judged by the T5 criterion below, the same as the other methods. Check on the full design
(`.audit/t5_nonzero_check.py`): no zero entry changes, the non-zero means (and, for combat, sds) of
each instrument match the global ones, and `center_instrument` and `combat_instrument` give the same
matrices as before the change. Presence or absence of a genus is not touched.

The T5 criterion is the script's own, fixed before the full run, and differs from the one of T1-T4
and T6: against `raw`, the balanced **instrument** control falls by at least 0.02 and region balanced
accuracy falls by at most 0.01, in at least 4 of 5 seeds. The study control is reported but is not
part of it. The `pca` method is PCA(32) of CLR, not T1's P1 (PCA of log1p counts per 10,000), so its
row is not P1.

#### Seed 0 of the correction methods (15/12): one seed, a preview and not a verdict

Update 16/12: DEBIAS-M by instrument has since been run for seeds 1-4, beside A and D (next
subsection). The numbers in this subsection are seed 0 only, and the CLR rows stay at seed 0.

Region LOPO on 37,378 samples of 263 projects. With one seed there is no sd over seeds, so ± is the
sd over 2,000 bootstrap draws of projects. Micro F1 equals accuracy. Mixed 5-fold and the controls
have no ±, because their per-sample predictions are not saved. P1's instrument control is n/a: T1 did
not compute it. DEBIAS-M by instrument ran in the DEBIAS-M environment, 10 folds of 46 to 82 epochs,
2.96 hours. Sources: `outputs/instrument_correction/results_per_seed.csv` and
`outputs/compendium_linear/runs.csv`; the tables are built, and checked against the saved
predictions, by `.audit/t5_seed0_table.py`.

Region, held-out projects:

| Arm | Accuracy | Balanced accuracy | F1 (weighted) | Macro F1 | Micro F1 |
|---|---|---|---|---|---|
| A, raw genus | 0.700 ± 0.028 | 0.231 ± 0.015 | 0.606 ± 0.035 | 0.245 ± 0.018 | 0.700 ± 0.028 |
| P1, PCA(32) per fold | 0.700 ± 0.027 | 0.233 ± 0.014 | 0.616 ± 0.034 | 0.250 ± 0.018 | 0.700 ± 0.027 |
| D, DEBIAS-M by project | 0.664 ± 0.031 | 0.144 ± 0.001 | 0.534 ± 0.039 | 0.118 ± 0.004 | 0.664 ± 0.031 |
| DEBIAS-M by instrument | 0.697 ± 0.028 | 0.224 ± 0.013 | 0.601 ± 0.035 | 0.235 ± 0.016 | 0.697 ± 0.028 |
| CLR, uncorrected | 0.688 ± 0.029 | 0.202 ± 0.012 | 0.582 ± 0.037 | 0.204 ± 0.014 | 0.688 ± 0.029 |
| center by instrument | 0.691 ± 0.029 | 0.215 ± 0.012 | 0.598 ± 0.037 | 0.224 ± 0.015 | 0.691 ± 0.029 |
| combat by instrument | 0.689 ± 0.029 | 0.212 ± 0.012 | 0.597 ± 0.037 | 0.220 ± 0.016 | 0.689 ± 0.029 |
| center, zeros kept | 0.688 ± 0.029 | 0.202 ± 0.011 | 0.583 ± 0.036 | 0.205 ± 0.014 | 0.688 ± 0.029 |
| combat, zeros kept | 0.688 ± 0.029 | 0.202 ± 0.012 | 0.582 ± 0.036 | 0.205 ± 0.014 | 0.688 ± 0.029 |

Mixed 5-fold:

| Arm | Accuracy | Balanced accuracy | F1 (weighted) | Macro F1 | Micro F1 |
|---|---|---|---|---|---|
| A, raw genus | 0.791 | 0.414 | 0.747 | 0.475 | 0.791 |
| P1, PCA(32) per fold | 0.775 | 0.384 | 0.727 | 0.445 | 0.775 |
| D, DEBIAS-M by project | 0.761 | 0.349 | 0.701 | 0.399 | 0.761 |
| DEBIAS-M by instrument | 0.806 | 0.470 | 0.771 | 0.562 | 0.806 |
| CLR, uncorrected | 0.762 | 0.356 | 0.704 | 0.415 | 0.762 |
| center by instrument | 0.803 | 0.454 | 0.770 | 0.533 | 0.803 |
| combat by instrument | 0.801 | 0.455 | 0.768 | 0.533 | 0.801 |
| center, zeros kept | 0.764 | 0.360 | 0.707 | 0.419 | 0.764 |
| combat, zeros kept | 0.764 | 0.359 | 0.707 | 0.418 | 0.764 |

Controls (lower is better):

| Arm | Study control | Study, balanced | Instrument control | Instrument, balanced |
|---|---|---|---|---|
| A, raw genus | 0.772 | 0.737 | 0.917 | 0.535 |
| P1, PCA(32) per fold | 0.539 | 0.511 | n/a | n/a |
| D, DEBIAS-M by project | 0.700 | 0.660 | 0.903 | 0.462 |
| DEBIAS-M by instrument | 0.853 | 0.821 | 0.959 | 0.724 |
| CLR, uncorrected | 0.674 | 0.647 | 0.903 | 0.451 |
| center by instrument | 0.786 | 0.749 | 1.000 | 0.995 |
| combat by instrument | 0.782 | 0.747 | 1.000 | 0.997 |
| center, zeros kept | 0.676 | 0.650 | 0.904 | 0.461 |
| combat, zeros kept | 0.677 | 0.651 | 0.904 | 0.464 |

Region, held-out projects, scored by DEBIAS-M's own classifier instead of the forest (no ±, its
per-sample predictions are not saved):

| Arm (DEBIAS-M's own classifier) | Accuracy | Balanced accuracy | F1 (weighted) | Macro F1 | Micro F1 |
|---|---|---|---|---|---|
| D, DEBIAS-M by project | 0.628 | 0.153 | 0.539 | 0.144 | 0.628 |
| DEBIAS-M by instrument | 0.681 | 0.287 | 0.648 | 0.292 | 0.681 |

Differences on the same project draws. CLR (uncorrected) is the baseline of the four CLR corrections
only; the two DEBIAS-M rows are shown against it for reference.

| Arm | Δ region balanced vs A | Δ instrument, balanced vs A | Δ region balanced vs CLR | Δ instrument, balanced vs CLR |
|---|---|---|---|---|
| D, DEBIAS-M by project | -0.087 ± 0.014 | -0.073 | -0.058 ± 0.012 | +0.011 |
| DEBIAS-M by instrument | -0.007 ± 0.004 | +0.189 | +0.022 ± 0.005 | +0.273 |
| center by instrument | -0.016 ± 0.009 | +0.460 | +0.013 ± 0.006 | +0.544 |
| combat by instrument | -0.019 ± 0.008 | +0.462 | +0.010 ± 0.006 | +0.546 |
| center, zeros kept | -0.029 ± 0.006 | -0.074 | -0.000 ± 0.001 | +0.010 |
| combat, zeros kept | -0.029 ± 0.006 | -0.071 | +0.001 ± 0.001 | +0.013 |

Reading (seed 0):

- Correcting only the non-zero counts removes the artefact of `center` and `combat` (instrument
  balanced 0.995 and 0.997 down to 0.461 and 0.464) and then does nothing beyond CLR itself. Against
  uncorrected CLR, region balanced accuracy moves by -0.000 and +0.001 and the instrument control
  rises by 0.010 and 0.013. The correction was applied: 540 and 560 of 37,378 predictions differ from
  CLR.
- Both variants fail the criterion against raw genus on this seed: instrument -0.074 and -0.071, but
  region -0.029 (limit 0.01). Uncorrected CLR loses the same 0.029. A's sd over seeds in T1 is 0.0015
  for region balanced accuracy, so other seeds are unlikely to change this (inference).
- DEBIAS-M by instrument keeps region almost intact (balanced -0.007 ± 0.004 against A, inside the
  0.01 limit) and fails the other half of the criterion: the instrument control rises from 0.535 to
  0.724, where it had to fall by 0.02. The miss is far larger than seed noise would explain (over 5 seeds,
  below, the instrument control is 0.734 ± 0.010 against 0.532 ± 0.007 for A).
- That rise is not an effect of mixing 10 fold models. Read inside each fold, where one model
  corrected every row, the balanced instrument control is 0.808 on raw counts,
  0.741 on D and 0.933 on DEBIAS-M by instrument
  (`.audit/t5_within_fold_diag.py`; about 3.9 instrument classes and 26 projects per fold, so these
  are not the numbers of the full controls). Why the weights make the instrument easier to read is
  not tested.
- The study control is the other way round. On the full design DEBIAS-M by instrument reads 0.853
  against 0.772 for A, but inside folds it reads 0.869 against
  0.883 for raw counts. Most of its full-design rise is then the mixing of fold models,
  a study sitting in one fold (inference from this gap). D on the Compendium has the same design, and
  inside folds its study control is 0.829 against 0.883 for raw counts, so its drop is not only that
  mixing. The T4 section raises the same worry for D on PRIME; this check does not cover PRIME.
- For the same reason, do not read the mixed scores of the DEBIAS-M by instrument row (balanced
  0.470) as a gain. The same holds for `center` and `combat`, which raise mixed balanced accuracy from
  0.356 to 0.454 and 0.455 while their matrices give away the instrument almost perfectly and their
  study control rises to 0.79 (that the mixed score comes from this leak is an inference, not tested).
- DEBIAS-M's own classifier scores 0.287 balanced on the held-out projects, above A's forest (0.231).
  It is a different classifier and no raw-genus linear model was run, so this is not a paired
  comparison with the forest rows.
- A lower control does not show that the signal is gone. Presence/absence alone gives an instrument
  control of 0.546 balanced (`.audit/t5_presence_diag.py`, seed 0), above raw counts (0.535). CLR
  keeps presence/absence exactly, since a zero is the smallest value of its row, yet reads 0.451: this
  forest reads it less well from CLR. The same may hold for CLR's drop in study control (not tested).
  DEBIAS-M multiplies the counts, so its zeros stay zeros too.
- Cost per seed: each CLR method took 47 to 51 minutes, raw counts 5 minutes, DEBIAS-M by instrument
  3.0 hours (D by project took 3.5 to 4.5 hours of training).

#### Five seeds of DEBIAS-M by instrument, beside A, P1 and D (16/12)

Seeds 1-4 of DEBIAS-M by instrument ran on 15-16/12 in the DEBIAS-M environment. `raw` (A) and
`debiasm_project` (D) ran for the same seeds in the main environment, so every seed pairs with its
own A and D. At each seed A and D match the saved runs in `outputs/debiasm/compendium/debiasm_runs.csv`
within 0.001 on region LOPO and study control. ± is the sd (n - 1) over seeds 0-4, n = 5, on the
same frozen folds. P1 is read from `outputs/compendium_linear/runs.csv`; its instrument control is n/a
because T1 did not compute it. Micro F1 equals accuracy. The four CLR corrections were not run for
seeds 1-4, so they keep their seed 0 rows above. The tables come from
`outputs/instrument_correction/results_per_seed.csv`. `.audit/t5_5seed_table.py` builds them, and it
recomputes the region metrics of all 15 runs of A, D and DEBIAS-M by instrument from the saved
per-sample predictions, which match the CSV to its four decimals.

Region, held-out projects (263 projects, 37,378 samples):

| Arm | Accuracy | Balanced accuracy | F1 (weighted) | Macro F1 | Micro F1 |
|---|---|---|---|---|---|
| A, raw genus | 0.699 ± 0.001 | 0.230 ± 0.002 | 0.604 ± 0.002 | 0.243 ± 0.002 | 0.699 ± 0.001 |
| P1, PCA(32) per fold | 0.699 ± 0.001 | 0.231 ± 0.001 | 0.615 ± 0.001 | 0.248 ± 0.001 | 0.699 ± 0.001 |
| D, DEBIAS-M by project | 0.664 ± 0.000 | 0.144 ± 0.000 | 0.534 ± 0.000 | 0.118 ± 0.000 | 0.664 ± 0.000 |
| DEBIAS-M by instrument | 0.697 ± 0.000 | 0.223 ± 0.001 | 0.602 ± 0.001 | 0.235 ± 0.001 | 0.697 ± 0.000 |

Mixed 5-fold:

| Arm | Accuracy | Balanced accuracy | F1 (weighted) | Macro F1 | Micro F1 |
|---|---|---|---|---|---|
| A, raw genus | 0.792 ± 0.000 | 0.415 ± 0.001 | 0.747 ± 0.000 | 0.477 ± 0.001 | 0.792 ± 0.000 |
| P1, PCA(32) per fold | 0.775 ± 0.001 | 0.384 ± 0.001 | 0.726 ± 0.001 | 0.444 ± 0.002 | 0.775 ± 0.001 |
| D, DEBIAS-M by project | 0.761 ± 0.000 | 0.348 ± 0.000 | 0.701 ± 0.000 | 0.398 ± 0.001 | 0.761 ± 0.000 |
| DEBIAS-M by instrument | 0.805 ± 0.001 | 0.469 ± 0.002 | 0.771 ± 0.001 | 0.562 ± 0.002 | 0.805 ± 0.001 |

Controls (lower is better):

| Arm | Study control | Study, balanced | Instrument control | Instrument, balanced |
|---|---|---|---|---|
| A, raw genus | 0.774 ± 0.001 | 0.740 ± 0.002 | 0.917 ± 0.001 | 0.532 ± 0.007 |
| P1, PCA(32) per fold | 0.541 ± 0.001 | 0.512 ± 0.002 | n/a | n/a |
| D, DEBIAS-M by project | 0.699 ± 0.001 | 0.659 ± 0.001 | 0.903 ± 0.000 | 0.466 ± 0.002 |
| DEBIAS-M by instrument | 0.850 ± 0.002 | 0.819 ± 0.001 | 0.960 ± 0.001 | 0.734 ± 0.010 |

Region, held-out projects, scored by DEBIAS-M's own classifier instead of the forest:

| Arm (DEBIAS-M's own classifier) | Accuracy | Balanced accuracy | F1 (weighted) | Macro F1 | Micro F1 |
|---|---|---|---|---|---|
| D, DEBIAS-M by project | 0.628 ± 0.000 | 0.154 ± 0.001 | 0.539 ± 0.001 | 0.146 ± 0.001 | 0.628 ± 0.000 |
| DEBIAS-M by instrument | 0.685 ± 0.003 | 0.292 ± 0.003 | 0.654 ± 0.003 | 0.296 ± 0.003 | 0.685 ± 0.003 |

Each seed, balanced accuracy of the region (higher is better) and of the instrument control (lower
is better):

| Seed | A region | D region | DEBIAS-M inst. region | A instrument | D instrument | DEBIAS-M inst. instrument | meets criterion vs A |
|---|---|---|---|---|---|---|---|
| 0 | 0.2311 | 0.1441 | 0.2236 | 0.5349 | 0.4623 | 0.7240 | no |
| 1 | 0.2305 | 0.1443 | 0.2229 | 0.5258 | 0.4666 | 0.7481 | no |
| 2 | 0.2306 | 0.1439 | 0.2246 | 0.5270 | 0.4688 | 0.7262 | no |
| 3 | 0.2279 | 0.1445 | 0.2221 | 0.5323 | 0.4668 | 0.7377 | no |
| 4 | 0.2281 | 0.1443 | 0.2226 | 0.5422 | 0.4675 | 0.7336 | no |

Paired differences by seed (mean ± sd over the 5 seeds, and the number of seeds where the metric is
lower):

| Arm | Δ region balanced | Δ study control | Δ instrument, balanced | meets the T5 criterion |
|---|---|---|---|---|
| D, DEBIAS-M by project vs A | -0.085 ± 0.002 (lower in 5/5) | -0.075 ± 0.002 (lower in 5/5) | -0.066 ± 0.008 (lower in 5/5) | 0/5 seeds |
| DEBIAS-M by instrument vs A | -0.006 ± 0.001 (lower in 5/5) | +0.076 ± 0.003 (lower in 0/5) | +0.201 ± 0.013 (lower in 0/5) | 0/5 seeds |
| DEBIAS-M by instrument vs D | +0.079 ± 0.001 (lower in 0/5) | +0.151 ± 0.002 (lower in 0/5) | +0.268 ± 0.009 (lower in 0/5) | not a criterion arm |
| DEBIAS-M by instrument vs P1 | -0.008 ± 0.001 (lower in 5/5) | +0.310 ± 0.003 (lower in 0/5) | n/a | not a criterion arm |

Reading (five seeds):

- **The criterion fails in 0 of 5 seeds**, and it needed 4. Region is not the cause. Balanced
  accuracy is 0.223 ± 0.001 for DEBIAS-M by instrument against 0.230 ± 0.002 for A, a paired
  difference of -0.006 ± 0.001 (range -0.008 to -0.006), inside the 0.01 limit in every seed. The
  instrument control is the failure: 0.734 ± 0.010 against 0.532 ± 0.007, paired +0.201 ± 0.013
  (range +0.189 to +0.222). It had to fall by 0.02, and in no seed does it fall.
- The seed 0 preview held. Its values (region -0.007, instrument +0.189) sit inside the five-seed
  ranges, and the sd over seeds that seed 0 could not give is 0.007 for A and 0.010 for DEBIAS-M by
  instrument, far below the +0.201 gap.
- Both controls rise, not only the one in the criterion. The study control is 0.850 ± 0.002 against
  0.774 ± 0.001 for A, paired +0.076 ± 0.003 (range +0.074 to +0.081), higher in all 5 seeds. The
  within-fold check of seed 0 (above, not repeated for seeds 1-4) found that most of the study
  rise comes from mixing 10 fold models, while the instrument rise stayed inside folds (0.933
  against 0.808 on raw counts). So the instrument result is the firmer of the two (inference from
  one seed).
- D by project is the opposite trade. Against A it lowers every control and loses region: region
  -0.085 ± 0.002, study control -0.075 ± 0.002, instrument control -0.066 ± 0.008, each lower in 5/5.
  It meets the instrument half of the criterion and fails the region half. DEBIAS-M by instrument
  keeps region and raises both controls. Against D it has region +0.079 ± 0.001, study control
  +0.151 ± 0.002 and instrument control +0.268 ± 0.009. Neither DEBIAS-M arm gives a lower
  fingerprint with region intact.
- P1 (PCA(32) per fold, from T1) is the one arm of these tables that lowers a control and keeps
  region: region 0.231 ± 0.001 against 0.230 ± 0.002 for A, study control 0.541 ± 0.001 against
  0.774 ± 0.001. Its instrument control was never computed, so the T5 criterion cannot be applied
  to it, and this is not a claim that P1 meets it. Against P1, DEBIAS-M by instrument has region
  -0.008 ± 0.001 and study control +0.310 ± 0.003.
- Do not read the mixed 5-fold gain of DEBIAS-M by instrument (balanced 0.469 ± 0.002 against
  0.415 ± 0.001 for A) as a gain, for the reason given for seed 0: its mixed predictions come from
  10 different fold models.
- DEBIAS-M's own classifier scores 0.292 ± 0.003 balanced on the held-out projects after the
  instrument correction and 0.154 ± 0.001 after the project correction, against 0.230 ± 0.002 for A's
  forest. It is a different classifier and no raw-genus linear model was run, so these are not
  paired comparisons with the forest rows.
- What this answers for the email on correcting by instrument: no tested correction by instrument
  meets the criterion on this design. DEBIAS-M by instrument fails on the instrument control at 5
  seeds. The four CLR corrections fail at seed 0. The two that keep zeros lose 0.029 of region,
  which uncorrected CLR alone also loses, and the two that move zeros raise the instrument control
  to 0.995 and 0.997 balanced. Correcting by project (D) also fails, on region, so this does not
  show that the instrument is a worse variable than the project. D lowers the fingerprint at a cost
  in region, and DEBIAS-M by instrument does not lower it.
- Cost: DEBIAS-M by instrument took 9,984 to 10,658 seconds per seed (14.3 hours for the five), A 272
  to 287 seconds and D 206 to 227 seconds.
- Not done: the four CLR corrections for seeds 1-4 (about 16 hours at the seed 0 timings, inferred),
  and the within-fold controls for seeds 1-4.

### T6 results: the full metric set for M0 and M2, beside A, PCA(32) and DEBIAS-M

M0 (plain autoencoder) and M2 (study one-hot at the decoder) were retrained with the round 7
settings, seeds 0-4 (n = 5 each), on the samples, seeds and folds of T2 (PRIME) and T1
(Compendium). Sources: `outputs/autoencoder_metrics/{prime,compendium}/` (`runs.csv`, `summary.csv`,
`paired.csv`, `verdict.csv`, `predictions/`, `latents/`); script
`experiments/autoencoder_metrics.py`. A, P0 and P1 are copied from the T1 and T2 tables.

Checks: every run was compared with the saved value and matched it exactly. On PRIME that is LOPO and
mixed balanced accuracy and study control against `outputs_dl/round5/dl_runs.csv`. On the Compendium
it is mixed balanced accuracy and study control against `outputs/round7/compendium/reproduce/runs.csv`.
Compendium region LOPO cannot be compared that way: here it uses the frozen D folds, and it is about
0.011 lower than on the round 7 folds (M0 0.240 against 0.251, M2 0.224 against 0.235).

**PRIME (body site).** LOPO on 47,330 samples of 92 projects. The American Gut Project is 65% of
them, so accuracy, weighted F1 and micro F1 mostly measure that study.

| Arm | Accuracy | Balanced accuracy | F1 (weighted) | Macro F1 | Micro F1 |
|---|---|---|---|---|---|
| A, raw genus | 0.887 ± 0.001 | 0.626 ± 0.001 | 0.882 ± 0.001 | 0.610 ± 0.002 | 0.887 ± 0.001 |
| P0, PCA(32) on all samples | 0.890 ± 0.000 | 0.627 ± 0.001 | 0.888 ± 0.000 | 0.626 ± 0.001 | 0.890 ± 0.000 |
| P1, PCA(32) per fold | 0.888 ± 0.000 | 0.623 ± 0.002 | 0.885 ± 0.000 | 0.622 ± 0.001 | 0.888 ± 0.000 |
| M0 | 0.894 ± 0.001 | 0.624 ± 0.005 | 0.890 ± 0.002 | 0.625 ± 0.006 | 0.894 ± 0.001 |
| M2 | 0.891 ± 0.001 | 0.623 ± 0.004 | 0.888 ± 0.001 | 0.626 ± 0.004 | 0.891 ± 0.001 |
| D, DEBIAS-M | n/a | n/a | n/a | n/a | n/a |

D's LOPO cells are n/a because DEBIAS-M on PRIME was run on the 10-fold proxy by study, not LOPO
(T4). On that split it loses 0.050 of balanced accuracy against A.

| Arm | Mixed accuracy | Mixed balanced acc. | Mixed F1 (weighted) | Mixed macro F1 | Mixed micro F1 | Study control | Study control, balanced |
|---|---|---|---|---|---|---|---|
| A | 0.951 ± 0.000 | 0.808 ± 0.001 | 0.949 ± 0.000 | 0.844 ± 0.000 | 0.951 ± 0.000 | 0.896 ± 0.001 | 0.641 ± 0.003 |
| P0 | 0.945 ± 0.000 | 0.771 ± 0.002 | 0.942 ± 0.000 | 0.798 ± 0.003 | 0.945 ± 0.000 | 0.849 ± 0.001 | 0.496 ± 0.002 |
| P1 | 0.946 ± 0.000 | 0.776 ± 0.001 | 0.943 ± 0.000 | 0.804 ± 0.002 | 0.946 ± 0.000 | 0.846 ± 0.001 | 0.485 ± 0.002 |
| M0 | 0.954 ± 0.001 | 0.810 ± 0.005 | 0.952 ± 0.001 | 0.841 ± 0.005 | 0.954 ± 0.001 | 0.878 ± 0.001 | 0.585 ± 0.010 |
| M2 | 0.947 ± 0.000 | 0.781 ± 0.001 | 0.944 ± 0.000 | 0.811 ± 0.002 | 0.947 ± 0.000 | 0.847 ± 0.001 | 0.491 ± 0.007 |
| D (T4) | 0.943 ± 0.000 | 0.773 ± 0.001 | 0.940 ± 0.000 | 0.810 ± 0.001 | 0.943 ± 0.000 | 0.872 ± 0.000 | 0.557 ± 0.003 |

D's mixed score and study control are computed on rows corrected by 10 fold models, which may
overstate its control (T4).

The American Gut Project dominates the plain control, so the same control predictions are read on the
16,339 rows outside it (the forest was still fit with AGP present; D saved no control predictions):

| Arm | Study control outside AGP | Balanced, outside AGP | Δ against A | Δ balanced against A |
|---|---|---|---|---|
| A | 0.701 ± 0.002 | 0.637 ± 0.003 | - | - |
| P0 | 0.573 ± 0.002 | 0.490 ± 0.002 | -0.129 ± 0.002 [5/5] | -0.147 ± 0.002 [5/5] |
| P1 | 0.563 ± 0.002 | 0.479 ± 0.002 | -0.138 ± 0.001 [5/5] | -0.158 ± 0.001 [5/5] |
| M0 | 0.654 ± 0.005 | 0.580 ± 0.011 | -0.047 ± 0.005 [5/5] | -0.056 ± 0.009 [5/5] |
| M2 | 0.565 ± 0.004 | 0.485 ± 0.007 | -0.137 ± 0.003 [5/5] | -0.151 ± 0.006 [5/5] |
| D | n/a | n/a | n/a | n/a |

Refitting the control without AGP is a different measure. `fingerprint_diagnosis.py` did that for
seed 0: A 0.909, M0 0.815, M2 0.765 (`outputs/fingerprint/study_control.csv`).

**Compendium (world region).** LOPO on 37,378 samples of 263 projects, frozen D folds.

| Arm | Accuracy | Balanced accuracy | F1 (weighted) | Macro F1 | Micro F1 |
|---|---|---|---|---|---|
| A, raw genus | 0.699 ± 0.001 | 0.230 ± 0.002 | 0.604 ± 0.002 | 0.243 ± 0.002 | 0.699 ± 0.001 |
| P0 | 0.699 ± 0.000 | 0.229 ± 0.000 | 0.614 ± 0.000 | 0.245 ± 0.001 | 0.699 ± 0.000 |
| P1 | 0.699 ± 0.001 | 0.231 ± 0.001 | 0.615 ± 0.001 | 0.248 ± 0.001 | 0.699 ± 0.001 |
| M0 | 0.703 ± 0.003 | 0.240 ± 0.007 | 0.615 ± 0.005 | 0.256 ± 0.007 | 0.703 ± 0.003 |
| M2 | 0.697 ± 0.003 | 0.224 ± 0.005 | 0.605 ± 0.005 | 0.238 ± 0.006 | 0.697 ± 0.003 |
| D, DEBIAS-M | 0.664 ± 0.000 | 0.144 ± 0.000 | 0.534 ± 0.000 | 0.118 ± 0.000 | 0.664 ± 0.000 |

| Arm | Mixed accuracy | Mixed balanced acc. | Mixed F1 (weighted) | Mixed macro F1 | Mixed micro F1 | Study control | Study control, balanced |
|---|---|---|---|---|---|---|---|
| A | 0.792 ± 0.000 | 0.415 ± 0.001 | 0.747 ± 0.000 | 0.477 ± 0.001 | 0.792 ± 0.000 | 0.774 ± 0.001 | 0.740 ± 0.002 |
| P0 | 0.769 ± 0.000 | 0.370 ± 0.001 | 0.718 ± 0.001 | 0.428 ± 0.002 | 0.769 ± 0.000 | 0.536 ± 0.002 | 0.507 ± 0.002 |
| P1 | 0.775 ± 0.001 | 0.384 ± 0.001 | 0.726 ± 0.001 | 0.444 ± 0.002 | 0.775 ± 0.001 | 0.541 ± 0.001 | 0.512 ± 0.002 |
| M0 | 0.781 ± 0.002 | 0.394 ± 0.006 | 0.733 ± 0.003 | 0.451 ± 0.008 | 0.781 ± 0.002 | 0.564 ± 0.003 | 0.532 ± 0.003 |
| M2 | 0.761 ± 0.002 | 0.350 ± 0.005 | 0.705 ± 0.003 | 0.402 ± 0.006 | 0.761 ± 0.002 | 0.508 ± 0.005 | 0.480 ± 0.005 |
| D | n/a | 0.348 ± 0.000 | n/a | n/a | n/a | 0.699 ± 0.001 | n/a |

D's n/a cells: `debiasm_compendium.py` saved no mixed predictions and no balanced study control.
In all tables micro F1 equals accuracy (one label per sample). The SD is over seeds only: it covers
the forest and the autoencoder, not the choice of projects, and the Compendium folds are fixed.

Paired differences against A (mean ± SD over 5 seeds; in brackets, seeds in which the arm is lower;
criterion fixed before the run):

| Base | Arm | Δ LOPO balanced acc. | Δ study control | Δ control, balanced | Δ mixed balanced acc. | Verdict against A |
|---|---|---|---|---|---|---|
| PRIME | M0 | -0.002 ± 0.005 [4/5] | -0.018 ± 0.001 [5/5] | -0.056 ± 0.009 [5/5] | +0.002 ± 0.005 [1/5] | fails (control falls less than 0.02) |
| PRIME | M2 | -0.002 ± 0.004 [4/5] | -0.049 ± 0.001 [5/5] | -0.150 ± 0.006 [5/5] | -0.027 ± 0.002 [5/5] | meets |
| Compendium | M0 | +0.010 ± 0.007 [1/5] | -0.210 ± 0.004 [5/5] | -0.208 ± 0.005 [5/5] | -0.020 ± 0.006 [5/5] | meets |
| Compendium | M2 | -0.005 ± 0.004 [5/5] | -0.266 ± 0.005 [5/5] | -0.259 ± 0.005 [5/5] | -0.065 ± 0.006 [5/5] | meets |

The same seeds against PCA(32). This comparison was not fixed before the run; it is descriptive.

| Base | Difference | Δ LOPO balanced acc. | Δ study control | Δ mixed balanced acc. |
|---|---|---|---|---|
| PRIME | M0 - P0 | -0.003 ± 0.005 [4/5] | +0.029 ± 0.002 [0/5] | +0.039 ± 0.006 [0/5] |
| PRIME | M0 - P1 | +0.001 ± 0.006 [1/5] | +0.032 ± 0.002 [0/5] | +0.034 ± 0.006 [0/5] |
| PRIME | M2 - P0 | -0.004 ± 0.004 [4/5] | -0.002 ± 0.002 [4/5] | +0.010 ± 0.003 [0/5] |
| PRIME | M2 - P1 | +0.000 ± 0.003 [3/5] | +0.001 ± 0.001 [1/5] | +0.005 ± 0.002 [0/5] |
| Compendium | M0 - P0 | +0.011 ± 0.007 [1/5] | +0.029 ± 0.003 [0/5] | +0.024 ± 0.006 [0/5] |
| Compendium | M0 - P1 | +0.009 ± 0.007 [1/5] | +0.024 ± 0.004 [0/5] | +0.011 ± 0.005 [0/5] |
| Compendium | M2 - P0 | -0.005 ± 0.005 [4/5] | -0.028 ± 0.006 [5/5] | -0.020 ± 0.006 [5/5] |
| Compendium | M2 - P1 | -0.007 ± 0.004 [5/5] | -0.033 ± 0.006 [5/5] | -0.033 ± 0.005 [5/5] |

**Reading.**

- Meeting the criterion against A is not specific to the autoencoder: PCA(32) meets it on both bases
  (T1, T2). On the Compendium every 32-dimensional representation here lowers the study control by
  0.21 to 0.27. On PRIME the size alone does not explain the drop: M0, also 32-dimensional, lowers it
  by 0.018 against 0.047 to 0.050 for PCA.
- On PRIME, M2 adds nothing over PCA(32): it is level on the study control and on LOPO. M0 keeps more
  of the study signal than PCA (about 0.03) and more within-study detail (mixed balanced accuracy
  +0.03 to +0.04), with no difference in LOPO. Outside the American Gut Project M0 lowers the control
  by 0.047, against 0.13 to 0.14 for PCA and M2. The verdict stays on the plain control, as fixed
  before the run, where M0 fails.
- On the Compendium, M2 lowers the study control about 0.03 further than PCA, and pays 0.005 to 0.007
  of region LOPO and 0.020 to 0.033 of mixed balanced accuracy. It is a trade, not a gain. M0's region
  LOPO is about 0.01 above A and PCA, in 4 of 5 seeds. That is small beside a score of 0.23 to 0.24
  (chance 0.143), and the seed SD does not say whether it would hold on other projects.
- On PRIME, M0 and M2 raise accuracy (+0.004 to +0.007) and LOPO macro F1 (+0.015 to +0.016) while balanced
  accuracy stays flat. Per body site (5-seed means), Nasal F1 rises (0.286 in A, 0.322 in M0, 0.367
  in M2), M0's Urogenital precision rises (0.725 to 0.847), and Skin recall (0.868 to 0.839, 0.832)
  and Urogenital recall (0.851 to 0.822, 0.777) fall. It is a trade between classes.

## MicrobeAtlas as a candidate database: metadata check (Prof. Rosen's email; 16–17/12/2026)

Prof. Rosen pointed to MicrobeAtlas (`microbeatlas.org/download`) as a much larger database. Its
filtered OTU table keeps the non-transcriptomic microbiome samples with at least 1,000 mapped SSU
reads and at least 20 OTUs. This section records a check of the sample metadata only. **No OTU table
was downloaded and no model was run.**

**What the site lists** (read from its pages on 16/12). The landing page reports 2,056,412 analysed
samples, 51,772 projects and 480,990 taxa. The metadata files below list 2,254,619 samples and 51,183
BioProjects; the two sets of totals are not reconciled here. The counts are of OTUs at 97% identity
(levels 90 to 99 are offered) with their taxonomy in `otus.info.tsv` (935 MB), so there are no genus
columns and a genus table would have to be built by summing OTUs. The filtered table is
`samples-otus.97.metag.minfilter.biom.gz`, 3.3 GB (5.0 GB in the legacy text format). The page does
not say how many samples it holds.

**Downloaded on 16/12, with the user's approval** (sizes equal the server's `Content-Length`), into
`data/microbeatlas/metadata_2026-12-17/` (gitignored):

| File | Bytes | Holds |
|---|---|---|
| `samples.env.info.tsv` | 315,406,438 | Environment terms, the site term in a third column of short terms (header `_`), technology, a free-text `Keywords` column (fifth), SRA study id, per run |
| `samples.info.latlon.parsed.tsv` | 190,644,832 | Parsed latitude and longitude, per sample |
| `runs.info.tsv.gz` | 60,783,995 | SRA run table: instrument, BioProject, strategy |

Script and output: `.audit/microbeatlas_metadata_check.py` and `.audit/microbeatlas_metadata_check.out.txt`
(the counts in the tables below are read from that output, and the percentages are computed from them). Free disk on C: was 6.2 GB after the download.

**Criteria, fixed before the download.** A project id for at least 90% of the samples; at least 5 of
the 6 PRIME body sites, each with at least 5 projects (the PRIME rule); the instrument per run. A run
is labelled with a body site when its environment terms include `animal;human`, the third column of
`samples.env.info.tsv` (header `_`, short terms; not the free-text `Keywords` column) holds exactly one of
the terms gut, oral, skin, urogenital, nose, lung (or gastric, which is not a PRIME site), and it is not
RNA-seq. Reading nose as Nasal and lung as LowerAirway is an assumption.

| Criterion | Result |
|---|---|
| Project id | 99.4% hold a BioProject accession (2,674,471 of 2,690,734 rows of `runs.info.tsv.gz`); the other 16,263 (0.6%) hold the placeholder `-`. It passes the 90% bar. The first version of this row said 100% (corrected 18/12, see the stage 1 section) |
| Body sites with at least 5 projects | All 6 pass (table below) |
| Instrument | 100% of runs have the instrument model |

Human runs: 473,574. Of these, 40,320 carry no site term (they are not counted as any site), and
433,254 carry exactly one; 1,400 of those are RNA-seq and are dropped, leaving 431,854. Labelled runs per site:

| Site (MicrobeAtlas term) | Runs | Samples | Projects | Projects with at least 40 labelled runs |
|---|---|---|---|---|
| Gut (gut) | 255,638 | 202,367 | 1,224 | 763 |
| Oral (oral) | 60,876 | 48,622 | 334 | 207 |
| Skin (skin) | 44,164 | 37,915 | 154 | 107 |
| Urogenital (urogenital) | 42,064 | 34,831 | 125 | 84 |
| LowerAirway (lung) | 19,895 | 19,436 | 116 | 83 |
| Nasal (nose) | 6,212 | 4,344 | 30 | 27 |
| Stomach, not a PRIME site (gastric) | 3,005 | 2,067 | 35 | 21 |

**Body site and project are confounded, more than in PRIME.** Of 1,849 projects with a labelled run,
1,758 (95.1%) have a single site, and 77.8% of the labelled runs sit in them. Keeping the projects
with at least 40 labelled runs (the size PRIME's study control uses), 1,076 of 1,150 (93.6%) have a
single site, holding 77.4% of the runs. In PRIME, 57 of 87 studies (66%) sample one site. Two
caveats: a project with a few runs is more likely to show one site, and a run with no site term
cannot add a second site. The uncertainty coefficient and majority-site accuracy of
`experiments/project_region_analysis.py` on these labels are in the stage 1 section below (18/12): U 0.843,
accuracy 0.920 (every run, no cap; see "Like for like" there).

**Instruments.** The family is the model name matched by substring (the rules are in the script), so it
is not the Compendium audit's rule. Among the 431,854 labelled runs: MiSeq 190,190 (44.0%), HiSeq
114,991 (26.6%), 454 69,588 (16.1%), Ion Torrent 17,105 (4.0%), and 39,980 (9.3%) spread over
Unspecified, NextSeq, Genome Analyzer, NovaSeq, MiniSeq, PacBio, Nanopore and Other. In the
Compendium MiSeq holds 84.9% of the samples. Each site mixes families (Nasal: HiSeq 2,504, MiSeq
1,592, 454 1,521 runs).

**Location.** Latitude and longitude parse for 1,456,718 of the 2,254,618 samples in that file (64.6%), and for 58.9%
of the labelled human samples.

**Overlap with the databases we use, by run id.** PRIME's cached table has 52,826 runs in 111
BioProjects. Three of those projects have runs in MicrobeAtlas: PRJEB11419, the American Gut Project
(25,497 of its 34,177 runs), PRJNA398089 (176 of 176) and PRJEB29237 (41 of 41). That is 25,714 shared
runs, 48.7% of PRIME's runs and 99.2% of them American Gut. The other 108 PRIME projects have no
run in MicrobeAtlas. The Compendium's 37,492 drawn runs overlap in 72.1% of runs and 74.5% of its 275
projects. For every shared run, MicrobeAtlas gives the same BioProject as PRIME or the Compendium.

**Label agreement on the 25,714 runs shared with PRIME** (PRIME's `Body_Site` against the label rule
above):

| PRIME `Body_Site` | Runs | MicrobeAtlas label |
|---|---|---|
| Stool/feces | 19,971 | Gut 19,365 (97.0%); not human 606 |
| Oral cavity | 1,432 | Oral 1,432 |
| Skin | 1,338 | Skin 1,255 (93.8%); no or ambiguous term 83 |
| Vagina | 49 | Urogenital 49 |
| Nasopharynx | 268 | Skin 61; no or ambiguous term 207; Nasal 0 |
| Non-human | 2,351 | not human 2,351 |

The check is mostly the American Gut Project (99.2% of the shared runs), so it says little about the
other projects. No shared run carries the term nose, so the Nasal rule is not validated.

**Reading.**

- The three criteria pass, on all 2,690,735 runs. The filtered table is a subset of these, of unknown
  size, so the counts above are upper bounds for it.
- A model on MicrobeAtlas would sit closer to the Compendium than to PRIME. Body site is nearly
  nested in the project, as region is in the Compendium (uncertainty coefficient 0.983), so removing
  project signal would be expected to remove site signal too (inference when written; measured on 18/12 in
  the stage 1 section below, where U is 0.843, below the Compendium's 0.983; corrected on 19/12: at the same
  cap of 200 per project U is 0.950 against 0.983, see "Like for like" there).
- It is independent of PRIME apart from the American Gut Project, so it could serve as a new test set
  for body site. It is not independent of the Compendium (inference from the overlap above).
- Its instruments are far more varied than the Compendium's, so the instrument correction asked for in
  the second email would have more to act on.
- Scale (inference): 431,854 labelled runs against PRIME's 47,382 samples, and a 3.3 GB table plus a
  935 MB taxonomy file against free disk of 6.2 GB. Training on all of it is not feasible on this
  machine, so projects would have to be subsampled. Reading the BIOM format needs an HDF5 reader; I
  have not checked whether it is installed, and installing a package needs approval.

**Status of the three steps proposed on 17/12.** (1) Read the keyword text of the 30 Nasal projects and of
the nasopharynx runs: done for the Nasal projects (stage 1 section below), not done for the nasopharynx
runs. (2) Compute the uncertainty coefficient and majority-site accuracy on the labelled runs: done (stage 1
section below). (3) Decide on the OTU table, and subsample projects before any model: open.

## MicrobeAtlas stage 1: project × body site and instrument (run 18/12/2026)

Prof. Rosen's two emails (08/12) asked how much the project tells about the label, and whether the
instrument does. Both were run on the Compendium (section "Project × region and instrument confounding
on the Compendium"). This section runs the same tests on the MicrobeAtlas metadata with body site as the
label. **Metadata only: no OTU table was downloaded, no model was trained, and no seeds are involved.**
**Correction of 19/12/2026:** the comparison with the Compendium in the first version of this section was not
like for like, because the Compendium scored set is capped at 200 samples per project and this section was not.
See "Like for like" below. The tables of the first run are unchanged. Their reading is not.
The design, the comparator rule and three expectations were written before any number was computed:
`.audit/microbeatlas_stage1_design.md`.

**Data.** The 431,854 labelled human runs of the section above (same rule), project = the BioProject of
`runs.info.tsv.gz`, instrument = its `Instrument` field. Four variants of the same procedure:

| Variant | Runs | Projects | Labels | What it drops from main |
|---|---|---|---|---|
| main | 431,854 | 1,849 | 7 | nothing |
| no_placeholder | 427,906 | 1,848 | 7 | the 3,948 runs whose project is the placeholder `-` (see Corrections) |
| no_prime_overlap | 405,891 | 1,846 | 7 | PRJEB11419, PRJNA398089 and PRJEB29237, the 3 projects PRIME also holds (25,963 labelled runs) |
| six_sites | 428,849 | 1,824 | 6 | Stomach, so the labels are PRIME's 6 sites |

`no_placeholder` was added after the first run found the placeholder; it is in the design addendum, not in
the design. Script: `experiments/project_region_analysis.py --region-col site`, seed 0, 10,000
permutations, a bootstrap over projects with 10,000 draws. Outputs per variant in
`resultados_microbeatlas_projeto_sitio/<variant>/` (`contingency_table.csv`, `summary.json`, `summary.md`,
`project_summary.csv`, `region_summary.csv`, heatmaps, `permutation_null.png`); the instrument audit is in
`resultados_microbeatlas_projeto_sitio/instrument/`. `.audit/microbeatlas_stage1_report.py` recomputes
every number below from the contingency tables and asserts that it equals `summary.json` (point values to
1e-12, bootstrap SDs to 0.001); its output is `.audit/microbeatlas_stage1_report.out.txt`. The export of
the labelled runs is `.audit/microbeatlas_stage1_export.py`.

### Project × site

Step 3, the project's majority site as the prediction. It is one computation without seeds, so ± is the SD
of a bootstrap over projects (10,000 draws). It uses the projects that exist and holds none out:

| Variant | Accuracy | Balanced accuracy | F1 (weighted) | Macro F1 | Micro F1 |
|---|---|---|---|---|---|
| main | 0.920 ± 0.019 | 0.820 ± 0.032 | 0.919 ± 0.019 | 0.832 ± 0.032 | 0.920 ± 0.019 |
| no_placeholder | 0.926 ± 0.019 | 0.826 ± 0.032 | 0.925 ± 0.019 | 0.844 ± 0.030 | 0.926 ± 0.019 |
| no_prime_overlap | 0.922 ± 0.020 | 0.827 ± 0.033 | 0.922 ± 0.020 | 0.836 ± 0.032 | 0.922 ± 0.020 |
| six_sites | 0.920 ± 0.019 | 0.810 ± 0.035 | 0.920 ± 0.019 | 0.816 ± 0.035 | 0.920 ± 0.019 |
| Compendium, for comparison (scored set, cap 200) | 0.992 ± 0.003 | 0.978 ± 0.017 | 0.992 ± 0.003 | 0.981 ± 0.015 | 0.992 ± 0.003 |

Micro F1 equals accuracy (one label per sample). The report recomputes the SDs; a few differ from
`summary.json` by 0.001 (main: balanced accuracy 0.033 there, 0.032 here; U 0.039 there, 0.038 here). The
Compendium row is its scored set, capped at 200 samples per project, and the MicrobeAtlas rows use every run.
That is not like for like (see "Like for like").

Steps 2, 4 and 5 (single-site projects, uncertainty coefficient U(site given project) = I(P;S) / H(S), and
10,000 shuffles of site among runs with projects fixed):

| Variant | Single-site projects | Runs in them | Mixed projects (runs) | Constant guess (accuracy, Gut) / chance (balanced) | H(S) bits | I bits | U (SD) | U 95% interval | Null U mean / max | p |
|---|---|---|---|---|---|---|---|---|---|---|
| main | 1,758 of 1,849 (95.1%) | 77.8% | 91 (95,755) | 0.592 / 0.143 | 1.852 | 1.562 | 0.843 (0.038) | 0.766 to 0.917 | 0.010 / 0.010 | 0.0001 |
| no_placeholder | 1,758 of 1,848 (95.1%) | 78.5% | 90 (91,807) | 0.595 / 0.143 | 1.843 | 1.568 | 0.851 (0.039) | 0.773 to 0.924 | 0.010 / 0.010 | 0.0001 |
| no_prime_overlap | 1,756 of 1,846 (95.1%) | 82.2% | 90 (72,094) | 0.573 / 0.143 | 1.905 | 1.635 | 0.858 (0.037) | 0.783 to 0.927 | 0.010 / 0.010 | 0.0001 |
| six_sites | 1,738 of 1,824 (95.3%) | 78.3% | 86 (92,941) | 0.596 / 0.167 | 1.805 | 1.516 | 0.840 (0.040) | 0.759 to 0.916 | 0.008 / 0.009 | 0.0001 |
| Compendium (scored set, cap 200) | 253 of 263 (96.2%) | 95.9% | 10 (1,539) | 0.665 / 0.143 | 1.641 | 1.614 | 0.983 (0.006) | 0.968 to 0.994 | 0.020 / 0.023 | 0.0001 |

p = 0.0001 is the smallest possible with 10,000 shuffles. Under the null the majority-site accuracy and
balanced accuracy equal the constant guess and chance (0.592 and 0.143 on main). Among the projects with at
least 40 labelled runs (the size of PRIME's study control), 1,076 of 1,150 (93.6%) have one site. Per site
on main (the project's majority site as the prediction):

| Site | Runs | Projects | Projects where it is the majority | Recall | Precision | F1 |
|---|---|---|---|---|---|---|
| Gut | 255,638 | 1,224 | 1,186 | 0.966 | 0.979 | 0.973 |
| Oral | 60,876 | 334 | 287 | 0.867 | 0.798 | 0.831 |
| Skin | 44,164 | 154 | 122 | 0.804 | 0.784 | 0.794 |
| Urogenital | 42,064 | 125 | 104 | 0.891 | 0.966 | 0.927 |
| LowerAirway | 19,895 | 116 | 111 | 0.994 | 0.834 | 0.907 |
| Nasal | 6,212 | 30 | 13 | 0.337 | 0.722 | 0.460 |
| Stomach (extra) | 3,005 | 35 | 26 | 0.881 | 0.989 | 0.932 |

Where the errors sit (`.audit/microbeatlas_stage1_errors.py`, main). All 34,526 runs off their project's
majority site are in the 91 mixed projects, which hold 95,755 runs (22.2%). Five projects hold 57.7% of them:
PRJEB36857 (5,917 runs off its majority, Skin), PRJNA48479 (4,792, Oral), PRJNA48333 (3,430, Oral),
PRJEB11419, the American Gut Project (2,898, Gut), and the placeholder `-` (2,897, LowerAirway). Of these,
only PRJEB11419 is in PRIME.

### Instrument

The audit is `audit()` of `experiments/instrument_correction_hmc.py` (the Compendium's definitions, 1,000
permutations) on the 431,854 runs of main (`.audit/microbeatlas_stage1_instrument.py`, output
`.audit/microbeatlas_stage1_instrument.out.txt`; it keeps the placeholder as one project). One computation,
so no SD. 13 families: MiSeq 190,190 runs (44.0%), HiSeq 114,991 (26.6%), 454 69,588 (16.1%), Ion Torrent
18,539 (4.3%), Unspecified 10,259 (2.4%), NextSeq 9,645 (2.2%), Genome Analyzer 7,779 (1.8%), NovaSeq 4,926
(1.1%), Other 4,075 (0.9%), MiniSeq 1,108, PacBio 557, iSeq 121 and BGI/MGI 76. The Compendium has 7
families and MiSeq holds 84.9% of its samples. This rule puts 1,434 more runs in Ion Torrent than the
substring rule of the previous section (17,105); I did not trace the difference model by model.

| Factor | Levels | Majority-site accuracy | Majority-site balanced accuracy | U(site given factor) | I (bits) | p |
|---|---|---|---|---|---|---|
| Project | 1,849 | 0.920 | 0.820 | 0.843 | 1.562 | 0.001 |
| Instrument family | 13 | 0.592 | 0.143 | 0.075 | 0.140 | 0.001 |
| Instrument model | 42 | 0.597 | 0.152 | 0.108 | 0.201 | 0.001 |
| Compendium (scored set, cap 200): instrument family | 7 | 0.674 | 0.153 | 0.055 | 0.090 | 0.001 |

p = 0.001 is the smallest possible with 1,000 shuffles. U(family given project) = 0.930 (Compendium 0.984).
1,719 of 1,849 projects (93.0%) use one family, and they hold 74.1% of the runs (Compendium: 258 of 263
projects). 130 projects mix families. These rows use every run; the same rows with the cap are in
"Like for like".

### The Nasal label

Nasal comes from the single token `nose`, so it was read (`.audit/microbeatlas_stage1_export.out.txt`; no
threshold, and Nasal stays as labelled in every variant above). Of the 6,212 Nasal runs in 30 projects,
40.9% carry a nasal word (nare, nasal, nasopharyn, nostril) in the free-text `Keywords` column besides the
token, and 1.2% also name another body site. Four projects whose keywords say anterior nare hold 2,363 runs
(38.0%): PRJNA48479 (1,400), PRJNA48333 (473), PRJNA50563 (340) and PRJNA48477 (150); three of them name
the Human Microbiome Project or its HMP-DACC protocol in their description. Other Nasal runs come from multi-site studies
(PRJEB36857 927, PRJEB6292 315, PRJEB25617 264, PRJEB22642 179, PRJEB28088 107) and from farm and airborne
swabs (PRJEB21578 255, PRJEB26792 238). Nasal is the majority site in 13 of its 30 projects, and 2,096 of its
6,212 runs (33.7%) sit in those, which is the recall of 0.337 above. So the Nasal label is weak.

### Expectations, written before the run

| # | Expectation (a guess) | Result | Met |
|---|---|---|---|
| 1 | U(site given project) at least 0.90 and majority-site accuracy at least 0.95 | U 0.843, 0.851, 0.858, 0.840 and accuracy 0.920, 0.926, 0.922, 0.920 (main, no_placeholder, no_prime_overlap, six_sites). With a cap of 200 runs per
project (post hoc, see "Like for like"): U 0.950, accuracy 0.972 | No, in all four variants as run. Yes with the cap |
| 2 | U(site given family) at most 0.15 | 0.075 by family, 0.108 by model | Yes |
| 3 | At least 90% of projects use one family | 1,719 of 1,849 (93.0%) of projects, but 74.1% of runs (90.3% with the cap) | Yes by projects. By runs, no as run and yes with the cap |

The comparator rule, fixed in the design: "comparable" to the Compendium means U within 0.03 and accuracy
within 0.02 of 0.983 and 0.992. It is not comparable (U 0.840 to 0.858, accuracy 0.920 to 0.926). With the cap on MicrobeAtlas the
gaps are 0.033 in U and 0.0203 in accuracy, both just over the limits, so it is still not comparable by the rule as written.

### Like for like: the cap of 200 per project (added 19/12/2026, post hoc)

The final audit (`.audit/final_audit_20261219.md`, finding 1) found that the tables above compare unlike things.
The Compendium rows are its scored set, which keeps at most 200 samples per project (a fixed draw, seed 42;
118 of its 263 projects sit at exactly 200). This section used every labelled MicrobeAtlas run, up to 23,661
per project. A cap dilutes the large mixed projects, so it raises U and the share of runs in single-label
projects by itself. This check was not in the design. It was run after the gap was seen, and its numbers are
descriptive. It caps MicrobeAtlas the same way (at most 200 random runs per project, projects with fewer runs
keep all, 5 draws with seeds 0 to 4) and removes the cap from the Compendium (the 78,279 samples of the 7 scored
regions in the 93,612-sample pool, 275 projects). Scripts and outputs: `.audit/final_audit_cap_check.py` (point
values, `.out.txt`, `_main.csv`, `_instrument.csv`) and `.audit/final_audit_cap_bootstrap.py` (the SDs,
`.out.txt`, `.csv`).

Majority-site (majority-region) prediction by project, as in "Project × site". ± is the SD of a bootstrap over
projects (10,000 draws, the same resampling as `project_bootstrap`). The capped MicrobeAtlas row is the mean of
its 5 draws, with the mean of their 5 bootstrap SDs. Across the 5 draws, accuracy, weighted F1 and U vary by at
most 0.0003, macro F1 by 0.002, the shares of runs and projects by at most 0.004, and balanced accuracy by 0.006
(range 0.918 to 0.923). Micro F1 equals accuracy (one label per sample). The SDs of the uncapped MicrobeAtlas row
can differ by 0.001 from the tables above (different bootstrap draws), and the Compendium U SD is 0.007 here and
0.006 above for the same reason.

| Row | Runs | Projects | Accuracy | Balanced accuracy | F1 (weighted) | Macro F1 | Micro F1 | U | Single-label projects | Runs in them | Mixed projects (share of runs) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Compendium, scored set (cap 200, as in the tables above) | 37,378 | 263 | 0.992 ± 0.003 | 0.978 ± 0.017 | 0.992 ± 0.003 | 0.981 ± 0.015 | 0.992 ± 0.003 | 0.983 ± 0.007 | 253 of 263 (96.2%) | 95.9% | 10 (4.1%) |
| MicrobeAtlas, cap 200 (mean of 5 draws) | 162,035 | 1,849 | 0.972 ± 0.004 | 0.919 ± 0.017 | 0.972 ± 0.004 | 0.932 ± 0.013 | 0.972 ± 0.004 | 0.950 ± 0.007 | 1,760 of 1,849 (95.2%) | 92.7% | 89 (7.3%) |
| MicrobeAtlas, every labelled run (main, as above) | 431,854 | 1,849 | 0.920 ± 0.019 | 0.820 ± 0.033 | 0.919 ± 0.019 | 0.832 ± 0.032 | 0.920 ± 0.019 | 0.843 ± 0.038 | 1,758 of 1,849 (95.1%) | 77.8% | 91 (22.2%) |
| Compendium, no cap (7 scored regions of the pool) | 78,279 | 275 | 0.978 ± 0.016 | 0.952 ± 0.030 | 0.979 ± 0.015 | 0.949 ± 0.030 | 0.978 ± 0.016 | 0.942 ± 0.034 | 265 of 275 (96.4%) | 88.0% | 10 (12.0%) |

Gap in U between the databases. The SD of a gap is the square root of the sum of the two variances (the two
databases are independent):

| Comparison (Compendium minus MicrobeAtlas) | Gap in U | SD of the gap | Gap in SDs |
|---|---|---|---|
| Compendium capped, MicrobeAtlas every run (the first reading) | 0.140 | 0.039 | 3.6 |
| Both capped at 200 per project | 0.033 | 0.009 | 3.6 |
| Neither capped | 0.099 | 0.051 | 1.9 |
| Compendium uncapped, MicrobeAtlas capped | -0.008 | 0.034 | -0.2 |

The instrument rows on the same footing. The capped row is the mean of 5 draws, and its SD over the draws is at
most 0.0011 in every column. The Compendium without the cap has no instrument row because the instrument audit
covers only the 37,378 scored samples.

| Row | Families | MiSeq share | U(site given family) | U(family given project) | Projects with one family | Runs in them |
|---|---|---|---|---|---|---|
| Compendium, scored set (cap 200, as above) | 7 | 84.9% | 0.055 | 0.984 | 98.1% | 97.3% |
| MicrobeAtlas, every labelled run (as above) | 13 | 44.0% | 0.075 | 0.930 | 93.0% | 74.1% |
| MicrobeAtlas, cap 200 (mean of 5 draws) | 13 | 53.4% | 0.036 | 0.966 | 93.0% | 90.3% |
| Compendium, no cap | not computed | not computed | not computed | not computed | not computed | not computed |

What this changes (measured, apart from the last point):

- The 0.140 gap in U quoted first came from capping one side only. With both capped it is 0.033, about a
  quarter, and with neither capped it is 0.099. The Compendium's own U falls by 0.041 when its cap is removed
  (0.983 to 0.942), and its runs in single-region projects fall from 95.9% to 88.0%.
- MicrobeAtlas is still less nested in the project than the Compendium at the same cap (3.6 SDs of the gap).
  Without any cap the gap is 1.9 SDs of the gap, which is at the edge of what noise explains. Capped
  MicrobeAtlas and uncapped Compendium do not differ (0.950 and 0.942).
- Expectation 1 (U at least 0.90, accuracy at least 0.95) is met with the cap (0.950, 0.972) and not met
  without it (0.843, 0.920).
- The instrument rows move too. With the cap MiSeq holds 53.4% of the runs (44.0% without), U(site given
  family) is 0.036 (0.075), U(family given project) is 0.966 (0.930), and 90.3% of the runs sit in one-family
  projects (74.1%). "The family tells little about the site" holds in every version.
- Inference: U depends on how heavily the largest projects are sampled, which belongs to the sample and not only
  to the database. A comparison of U across databases needs the same cap per project, stated.

### Reading

The first version of these bullets compared MicrobeAtlas with every run against the capped Compendium. They are
reworded with the cap in mind (see "Like for like").

- **The project predicts the site less than it predicts the region in the Compendium, and how much depends on
  the cap.** U is 0.843 against 0.983 as first run (Compendium capped, MicrobeAtlas not), 0.950 against 0.983
  with both capped at 200 per project (a gap of 0.033, 3.6 SDs of the gap), and 0.843 against 0.942 with neither
  capped (0.099, 1.9 SDs). Neither the placeholder (U 0.851 without it) nor the three projects shared with PRIME
  (U 0.858 without them) explains the uncapped gap. Those two U values are uncapped.
- **The gap is in the runs, not in the project count, and the cap moves it.** The share of single-site projects
  is almost the same (95.1% against 96.2%, and 95.2% with the cap). The runs in them are not: 77.8% as run and
  92.7% with the cap, against 95.9% (88.0% for the Compendium without its cap). The 91 mixed projects hold
  22.2% of the runs, or 7.3% with the cap. The Compendium's 10 hold 4.1%, or 12.0% without its cap.
- **This is association inside the existing projects.** As in the Compendium section, it does not test
  generalisation to unseen projects. No model was run, so there is no LOPO or study control yet.
- **The instrument tells little about the site, as in the Compendium.** U is 0.075 by family and 0.036 with the
  cap, and the balanced accuracy of guessing the site from the family (0.143 as run) equals chance. There are 13
  families against 7, and MiSeq holds 44.0% of the runs (53.4% with the cap) against 84.9%, so an instrument
  correction would have more to act on than in the Compendium (inference, not tested). Whether the instrument is
  less nested in the project than there depends on the cap. U(family given project) is 0.930 as run and 0.966
  with the cap, against 0.984, and the runs in one-family projects are 74.1% and 90.3%, against 97.3%.
- **A smaller confound is a possible gain, not a measured one.** Because 22.2% of the runs (7.3% with the cap)
  sit in projects that mix sites, removing project signal should cost the site signal somewhat less than in the
  Compendium (inference). With the cap the difference is small. Of the eight projects with the most
  off-majority runs, only PRJEB11419 is in PRIME, so this is not a restatement of PRIME's own confound.

### Corrections (18/12/2026 to the section "MicrobeAtlas as a candidate database"; 19/12/2026 to this section)

1. **The BioProject is not present for all runs.** 16,263 of the 2,690,734 rows of `runs.info.tsv.gz`
   (0.6%) hold the placeholder `-`, and 2,674,471 (99.4%) hold an accession; 3,948 of the 431,854 labelled
   runs (0.9%) hold it (LowerAirway 1,051, Urogenital 1,029, Gut 970, Oral 880, Stomach 18; 454 2,550,
   MiSeq 1,022, HiSeq 369, Genome Analyzer 7). The earlier check counted a non-empty string as present, so it read 100%
   (`.audit/microbeatlas_placeholder_count.py` and its output). The 90% criterion still passes. The
   environment file lists 2,690,735 runs and the run table 2,690,734 rows; I did not trace the one-row
   difference.
2. **The label column was misnamed.** The site term is in the third column of `samples.env.info.tsv`
   (header `_`, short terms such as gut, skin, nose, disease). The README called it the keyword column,
   but the file's `Keywords` column is the fifth and holds free text. The labels and counts are unchanged;
   only the name was wrong. The rows and wording in the section above and in `datasets_comparison.md` were
   edited.
3. **The comparison with the Compendium was not like for like (final audit, 19/12/2026).** The first reading
   put MicrobeAtlas with every run (U 0.843) beside the Compendium scored set, which is capped at 200 samples
   per project (U 0.983), and read the 0.140 gap as a property of the database. With the same cap the gap is
   0.033, and with no cap it is 0.099 ("Like for like"). The Reading, the expectations table and the
   comparator sentence were reworded, and the Compendium rows were labelled. The tables of the first run are
   unchanged. I had also written that the project-by-site gap was "in the runs, not in the project count",
   which holds, but its size was overstated for the same reason.

### Not done

- Stage 2, the models on MicrobeAtlas (A raw genus, PCA(32), DEBIAS-M, LOPO and the study control), is not
  started. It needs the 3.3 GB BIOM table and the 935 MB `otus.info.tsv`, and a way to read the BIOM format.
  `h5py` and `biom-format` are not installed (checked 18/12), and installing them needs approval. Free disk
  on C: was 72.8 GB on 18/12, after unrelated files were deleted at the user's request (`.audit/audit_and_tests.tsv`). Its success criteria are not set. Its comparison with the Compendium has to use the same cap per project
  ("Like for like"). Any stage 2 report should also be given without the 3 projects
  shared with PRIME and without the runs shared with the Compendium (72.1% of the Compendium's drawn runs).
- The nasopharynx runs of PRIME (268, mapped to Skin or to no term here) were not read.
