# Neural Network for Bio Classification

Machine learning for human microbiome data across studies, developed with Prof. Gail Rosen's
EESI Lab (Drexel University).

## Research goal

Public microbiome databases such as [PRIME](https://primedb.sjtu.edu.cn) combine dozens of
studies, but each study leaves a technical fingerprint in its data: the extraction kit, the
16S variable region that was sequenced, the bioinformatic processing. That fingerprint is
strong enough that a classifier can tell which study a sample came from with about 90%
accuracy at genus level, against roughly 1% by chance. A model trained on combined studies
therefore learns, in part, to recognize the study rather than the biology, and generalizes
poorly to studies it has never seen.

**The goal of this project is a general method that removes this inter-study noise**, so that
models trained on many studies generalize to new ones, and so that the same method can later be
applied to disease classification. A method that makes it possible to integrate studies is also
the intended publication angle.

### Why body site is the test case

Body site (gut, oral, skin, urogenital, nasal, lower airway) is used as a proxy target because
it is labelled uniformly for every sample in the database, and because it varies *within*
studies, so it is not just another name for the study. That gives an honest test for any
denoising method:

- **LOPO (leave-one-project-out)** body-site accuracy, measured on studies the model never saw,
  must **not drop**: the biology has to survive.
- **Study control**, the accuracy of a model that tries to guess the study of origin, must
  **drop**: the technical fingerprint has to go.

A method that lowers the study control by also lowering LOPO has only destroyed information.

### Approach

1. **Understand the confounders by hand before automating.** This is the current phase:
   leakage from grouping by accession instead of by real study, low-quality studies (mostly
   unassigned reads), which taxa carry the study signal and why, and how strongly study and body
   site are tangled (two thirds of the studies sampled a single body site).
2. **Learn to remove the noise.** An autoencoder that compresses each sample and gives the study
   label to its decoder (scVI-style), so the compressed representation does not need to encode
   study-specific differences. Hyperparameters are tuned with Optuna on a separate set of
   studies, so LOPO stays an honest test.
3. **Next step:** apply the method to disease variables that appear in several studies, and test
   whether it removes differences in computational preprocessing between datasets.

## Repository layout

| folder | what it is |
|---|---|
| [`bodysite_xproject/`](bodysite_xproject/) | **Current work.** Cross-study body-site classification on PRIME: honest validation (LOPO), study-effect diagnostics, ablations, feature importance and the denoising autoencoders. Full results and protocol in [bodysite_xproject/README.md](bodysite_xproject/README.md). |
| [`bootstrap_ssl/`](bootstrap_ssl/) | **Phase 1, closed.** Seasonal-allergy classification with self-training; see below for why it was set aside. |

## Phase 1: seasonal allergies (why the project changed direction)

The project started as a classifier for seasonal allergies vs. unlabeled/healthy samples. The
dataset is **Positive-Unlabeled (PU)**, not a balanced binary problem:

- `label = 1`: **named/labeled** samples (5,144), all confirmed `Phenotype = Seasonal allergies`.
  These are the positives.
- `label = 0`: **unlabeled pool** (8,487), defaulted to `Healthy` but not a confirmed diagnosis.

The approach was a staged self-training (pseudo-labeling) pipeline, with a Random Forest /
one-class teacher as a lightweight CPU baseline:

1. **Stage 1:** train a one-class model (Isolation Forest) on the labeled (`label=1`) samples only.
2. **Stage 2:** compare the model's confidence on held-out labeled samples vs. the unlabeled pool.
3. **Stage 3:** if the separation holds, bring the unlabeled samples in through PU learning with
   assumed negatives and an iterative pseudo-labeling loop.

**What changed the direction:** the classifier reached about 96% accuracy, but the allergy label
turned out to coincide with the sequencing archive. Within stool samples, every labeled sample
was an ERR accession while the unlabeled ones were mostly SRR, and no study contained both
labels. The model was recognizing
where the samples came from, not the allergy. With no study that has both labels, an honest test
of the allergy signal was not possible, which led to the cross-study design and the body-site
test case above.

Implementation: [`bootstrap_ssl/`](bootstrap_ssl/) (data loading and cleaning, one-class and PU
Random Forest teachers, weak augmentation, the self-training loop, confidence evaluation, and a
`main.py` CLI); see [bootstrap_ssl/README.md](bootstrap_ssl/README.md). Full spec (in Portuguese):
[plano_bootstrap_selftraining.md](plano_bootstrap_selftraining.md).

## References

- "Simplified Testing" diagram (Prof. Gail Rosen, EESI Lab) and Phan, Brouard & Mourad (2024),
  *Briefings in Bioinformatics*: self-supervised learning via pseudo-labeling with assumed
  negatives sampled from the unlabeled pool (Phase 1).
- PRIME database, *Nucleic Acids Research* (2026).
- scDifformer (Guo et al., *Nucleic Acids Research*, 2026): denoising of study effects in
  large-scale single-cell data, the inspiration for the learned approach.
