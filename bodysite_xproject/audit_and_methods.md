# Audit of the body-site work, and methods to raise body-site accuracy (15/11)

Goal: higher body-site balanced accuracy on studies never seen in training (LOPO), with the study
control read alongside it. This note audits what has been done (code, data, evaluation), lists what
holds and what does not, and proposes tests ranked by expected value and cost. Nothing here has been
run yet beyond the read-only checks in "Sources".

## 1. What holds

- **No label leakage in LOPO.** `validate.lopo` fits the forest only on the other studies. The
  autoencoders are pre-trained transductively (they see the counts and study ids of held-out studies,
  never their body-site labels). The negative controls (target shuffled across projects) score at
  chance on all three databases (round 7).
- **The body-site map is correct term by term.** All 94 PRIME `Body_Site` terms were checked against
  `harmonize.py`. None is misassigned (the substring rules for nose, throat and squamous behave as
  their comments say).
- **No duplicated runs.** `sample_metadata.csv` has 52,826 rows and 52,826 unique `Run`s.
- **Reproduction checks are in place** (PRIME reproduces exactly; Compendium to the int/float caveat).
- The known caveats are already documented: American Gut is 65% of the study-control samples, study
  and body site are confounded (57 of 87 studies sample one site), metrics move with library versions.

## 2. What the audit found

### 2.1 Balanced accuracy is held down by two classes

Genus, raw counts, seed 42 (`outputs_genus/metrics.json`, pooled LOPO confusion matrix):

| class | studies | scored samples | recall | precision |
|---|---|---|---|---|
| Gut | 52 | 32,137 | 0.943 | 0.962 |
| Oral | 35 | 7,173 | 0.899 | 0.822 |
| Skin | 14 | 3,131 | 0.868 | 0.696 |
| Urogenital | 17 | 2,590 | 0.844 | 0.738 |
| Nasal | 11 | 1,684 | **0.183** | 0.538 |
| LowerAirway | 9 | 615 | **0.000** | **0.000** |

Balanced accuracy (0.623) is the mean of the six recalls. The other four classes average 0.889.
Almost all room to improve the headline metric is in Nasal and LowerAirway:

- **LowerAirway is never predicted correctly.** Its samples go to Oral (301, 49%) and Gut (235,
  38%). The 571 samples predicted LowerAirway are all wrong, 525 of them Gut. All five LowerAirway
  studies that sample only that site score 0 when held out (`outputs_genus/lopo_per_project.csv`).
- **Nasal goes mostly to Skin** (790 of 1,684, 47%), then Oral (400).

### 2.2 These two classes mix different sample types

| class | raw terms (samples) |
|---|---|
| LowerAirway | Sputum 286, lung swab 123, BALF 87, **exhaled breath condensate from a mask surface swab** 40, bronchus 39, **lung tumour and adjacent tissue** 40 |
| Nasal | Nasopharynx 549, nasal cavity 502, nasal lavage 455, nasopharyngeal 178 |

- Lung tissue and BALF are low-biomass samples, where contamination from kits and reagents can
  dominate the profile. That signal is specific to each study, so it cannot transfer. A mask surface
  swab is not a lower-airway sample in the anatomical sense.
- The nasal cavity and anterior nares are skin-like; the nasopharynx is closer to the throat. The 47%
  of Nasal predicted Skin may be partly the anatomy, not a model failure.
- Tissue biopsies (tumour and adjacent tissue) also sit inside Gut, Oral and Urogenital. Sample type
  (stool, swab, fluid, tissue) is a second axis confounded with study.

### 2.3 Low-depth samples are scored

Of the 47,382 scored samples, 1,648 (3.5%) have fewer than 1,000 reads and **669 (1.4%) fewer than
10**. A profile of a few reads carries no body-site information, and it is used both to train and
to score. The Compendium already removes samples under 10,000 reads; PRIME has no depth floor. Near-
empty profiles also explain the identical-profile groups: 491 groups (1,532 samples) share an exact
profile, and 18 groups (148 samples) span more than one study, mostly with 1 or 2 reads.

### 2.4 The uncertainty reported covers training noise only

- The 5 seeds change only the forest and the network. The LOPO SD of A is 0.001, but which 92
  studies happen to be in PRIME matters far more, and is not measured. The 0.005 threshold of the
  verdict rule is calibrated against seed noise only.
- The pooled metric weighs studies by size. Within a class, a few large studies set the recall (e.g.
  American Gut has 299 of the 1,684 Nasal samples, scored at 0.93 when held out).
- **No per-sample predictions are saved.** Precision, recall, micro-F1, per-study metrics and
  bootstrap intervals all need a rerun today. Only curatedMetagenomicData saved per-site recall.

### 2.5 The model choices were never tested for cross-study transfer

- **Input.** The forest gets raw counts (the professor's decision). Depth differs between studies
  (`outputs/depth_by_project.csv`) and is a study fingerprint. Relative abundance, CLR, log-CPM or
  presence/absence have not been compared at genus with the current 6-class scheme (the old
  `outputs_relative_ablation/` uses the 5-class scheme and is not comparable).
- **Forest settings.** 200 trees, defaults otherwise (`min_samples_leaf = 1`, `max_features =
  sqrt`). Never tuned, and never against a split by study. Deep trees on 4,593 genera can split on
  study-specific genera.
- **Weights.** `class_weight = balanced` balances classes, not studies. American Gut dominates the
  training of every fold in which it is not held out. Balanced class weights also push the forest to
  predict rare classes, which fits the 525 Gut samples predicted LowerAirway.
- **Classifier.** Only random forests have been scored. Linear models on log-ratio inputs often
  transfer better across studies, and they are in scikit-learn (no install).

### 2.6 Why the autoencoders do not remove study signal

From the diagnosis of 02/11 (README):

- M2's decoder barely uses the study it is given (reconstruction error with the true study 0.0288,
  with no study 0.0306). Nothing forces the encoder to drop study information: the model has no KL
  term, no bottleneck pressure, and no adversary. In scVI, which inspired M2, the KL prior is what
  pushes study information onto the decoder covariate.
- Reconstruction is not aligned with body site. Masking with the loss on the full profile (round 7)
  lets the network copy the 85% visible entries; study control rose in all 6 arms.
- The latent encodes the 16S region and instrument. Those are properties of the study.

## 3. Proposed tests

Everything stays out of `validate.py`. The verdict rule is the round 7 rule, plus one per-study
check (below). Costs are CPU time from earlier runs: about 34 min per LOPO seed for raw genus and
17 min for an autoencoder on PRIME.

### Phase 0: evaluation infrastructure (coding, about 2 h; short runs)

1. **Save per-sample predictions** (`sample_id`, project, true, predicted) in every new run, through
   a helper in `experiments/` that reproduces `validate.lopo` exactly. Every metric Gail asked for
   (precision, recall, micro and macro F1) then comes from the file without a rerun. Micro-F1 equals
   accuracy here (one label per sample).
2. **Study-level uncertainty.** A bootstrap over held-out studies for the confidence interval, and a
   paired per-study comparison (Wilcoxon on per-study recall, 92 studies) for differences. Adds to
   the rule: "helps" also requires the per-study comparison to favour the method.
3. **Fast screening proxy.** GroupKFold with 10 folds by study instead of 92 LOPO folds: about 9 times
   faster. It is used only to screen, and only after checking it ranks the existing conditions
   (A, B, M0, M2 and the round 7 arms) the same way LOPO did. Anything kept is confirmed with LOPO
   and 5 seeds.
4. **Report two numbers:** 6-class balanced accuracy, and balanced accuracy over the four robust
   classes, with Nasal and LowerAirway recall shown apart.

### Phase 1: cheap tests on the forest (screen with the proxy, confirm with LOPO)

| # | test | why | label-free |
|---|---|---|---|
| 1.1 | Depth floor: ≥ 1,000 reads (and 5,000 as a check), in training and scoring; compare on the samples common to both arms | 2.3 | yes |
| 1.2 | Input: relative abundance, log1p(CPM), CLR with pseudocount, presence/absence | 2.5, depth as fingerprint | yes |
| 1.3 | Feature selection by cross-study prevalence: keep genera detected in ≥ k studies | targets study-specific genera directly; Gail's request | yes |
| 1.4 | Feature selection by abundance: Gail's 0.01% cutoff (definition to confirm) | Gail's request | yes |
| 1.5 | Study-balanced sample weights (each study weighs the same within its class) | 2.5, American Gut | uses training labels only |
| 1.6 | Forest settings: `min_samples_leaf` 5–50, `max_features`, tuned with the proxy inside the training studies | 2.5 | — |
| 1.7 | Other classifiers: logistic regression on CLR, `HistGradientBoostingClassifier` | 2.5 | — |
| 1.8 | Multi-rank input: phylum to genus concatenated | coarse ranks are less sensitive to the 16S region | yes |

Expected cost: each arm about 4 min on the proxy; 3 h for 5 LOPO seeds of each arm kept.

### Phase 2: labels (decision for Gail; analysis is cheap)

- **LowerAirway:** score sputum and BALF only; drop the mask swab and lung tissue, or report them
  apart. Check whether recall leaves zero.
- **Nasal:** report the nasal cavity / lavage and the nasopharynx apart, or move the nasal cavity to
  Skin and the nasopharynx to Oral, as in the 4-class scheme already tested at phylum (README,
  "The airway does not separate").
- **Tissue samples:** score with and without biopsies.

These change the task, not the model, so they are reported separately and never mixed into a model
comparison.

### Phase 3: autoencoders (after Phase 1, with its best input)

| # | test | why |
|---|---|---|
| 3.1 | Masking with the loss on the masked entries only (rates 0.15 and 0.30); M0, M1, M2 | 2.6: forces the network to predict hidden genera from the others |
| 3.2 | VAE with the study as decoder covariate (scVI-like) | 2.6: the KL term gives the encoder a reason to drop study |
| 3.3 | M1 with 5 seeds; failed runs reported, not dropped | never run with more than one seed |
| 3.4 | Encoder fine-tuned on body site inside each training split (proxy folds) | reconstruction is not aligned with body site |

About 3 h per arm on PRIME (M0 and M2, 5 seeds) and 2 h on the Compendium.

### Not recommended

- **Per-study centring, ComBat or percentile normalisation.** With 57 of 87 studies sampling one
  site, removing each study's mean removes the body site too, and a held-out study's site is unknown.
- **More latent sizes on PRIME before Phase 1.** The latent-16 lead (0.638, 3 seeds) is worth
  confirming with 5 seeds, but the large losses are in two classes that no latent size addressed.

## 4. Decisions needed

1. Order: Phase 0 → 1 → 3 is proposed, with Phase 2 analysed in parallel and shown to Gail.
2. May the forest be tested on inputs other than raw counts (1.2)? It is a test, not a change of
   the default.
3. The meaning of Gail's 0.01% cutoff: drop the genus column whose mean relative abundance is under
   0.01%, or zero each sample's entries under 0.01%.
4. Whether Gail agrees to report the four robust classes beside the six-class number.

## Sources

`outputs_genus/metrics.json` (confusion matrix, seed 42), `outputs_genus/lopo_per_project.csv`,
`data/prime/sample_metadata.csv` and `data/prime/silva_genus_absolute.csv` (term map, depth,
duplicates; read-only checks on 15/11), `validate.py`, `harmonize.py`, `experiments/dl_extended.py`,
README rounds 1–7 and the diagnosis of 02/11.
