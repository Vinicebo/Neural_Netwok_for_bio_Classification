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

| metric | value |
|---|---|
| **LOPO balanced acc (honest)** | **0.523** (3.14× chance) |
| LOPO macro-F1 | 0.490 |
| Mixed k-fold baseline | 0.746 |
| gap (baseline − LOPO) | 0.223 |
| study-fingerprint control | 0.733 (chance 0.011) |

Per-class LOPO F1: Gut 0.92, Oral 0.77, Skin 0.61, Urogenital 0.54,
**Nasal 0.11, LowerAirway 0.001**.

### The airway does not separate — and that is biological

The old single `Airway` class scored F1 0.12, so it was split into Nasal / Throat /
LowerAirway against PRIME's real vocabulary. Splitting **did not** rescue it:

- **Throat** on its own scored F1 0.008, with **82% of its samples predicted Oral**. It is
  now folded into Oral (decided by the data), which lifts Oral F1 from 0.70 to 0.77.
- **Nasal** stays at F1 0.11, with **48% of its samples predicted Skin**. The nose↔skin
  confusion is real, not a labelling artifact.
- **LowerAirway** (sputum/BALF/bronchus) is at F1 ~0.00 and scatters across Oral/Gut/Skin —
  expected, since sputum transits the mouth. It clears the `min_projects_per_site` bar
  (9 studies) but carries no usable cross-study signal.

`experiments/site_scheme_test.py` compares three labelling schemes head-to-head, and the
headline is that **how you carve the classes barely changes the signal** — all three sit at
essentially the same multiple of chance:

| scheme | classes | LOPO balacc | ×chance | macro-F1 | worst class |
|---|---|---|---|---|---|
| Nasal/Throat/LowerAirway split | 7 | 0.442 | 3.09× | 0.412 | LowerAirway 0.004 |
| **Throat→Oral (current)** | **6** | **0.523** | **3.14×** | **0.490** | LowerAirway 0.001 |
| Throat→Oral, Nasal→Skin, Lower→Oral | 4 | 0.753 | 3.01× | 0.716 | Urogenital 0.540 |

Recarving classes redistributes the same ~3× chance rather than creating signal. The
4-class scheme is the only one with **no degenerate class** (every F1 ≥ 0.54); adopting it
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

Note the study model here scores 0.824 holdout accuracy vs the 0.733 reported by
`project_control`; same sampling, different protocol (one 75/25 split with more training
data, vs 3-fold CV). Ranking is unaffected.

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

### Other notes

- **The old accession proxy was leaking, and it is now proven.** `experiments/leakage_test.py`
  reruns LOPO on identical PRIME data changing only the `groups` vector: real BioProject
  gives 0.630 while the old proxy gives **0.685** (+0.056). The proxy shatters 94 real
  studies into 214 groups — 27% of studies are split, one into 100 groups — leaving
  same-study siblings in training. The reverse barely happens (4 proxy groups span two
  studies), so the old LOPO was inflated; the PRIME number is the harder, honest one.
- Depth varies a lot across studies (per-study mean depth 3.3k–242k, CV 0.81), so raw
  counts carry a potential depth shortcut. A `relative` ablation controls for this: LOPO was
  essentially unchanged (0.630 → 0.634 on the 5-class scheme) while the study fingerprint
  only dropped 0.736 → 0.677. Depth is **not** the main driver — the study effect is
  compositional.
- 4,787 samples fall outside the controlled vocabulary into `Other` (excluded from
  modeling); see `outputs/other_bucket_audit.csv`. The largest group is `Non-human`
  (3,228), followed by liver/HCC tumour tissue — PRIME's 94 body sites include non-human
  samples, which is worth a filtering decision.
