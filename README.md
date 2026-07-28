# Neural Network for Bio Classification

Machine learning pipeline for classifying microbiome samples (seasonal allergies vs. unlabeled/healthy) from taxonomic abundance data, developed with Prof. Gail Rosen's EESI Lab.

## Background

The dataset is **Positive-Unlabeled (PU)**, not a balanced binary classification problem:

- `label = 1` — **named/labeled** samples (5,144), all confirmed `Phenotype = Seasonal allergies`. These are the positives.
- `label = 0` — **unlabeled pool** (8,487), defaulted to `Healthy` but not a confirmed diagnosis.

## Approach: Bootstrap Self-Training

A staged self-training (pseudo-labeling) pipeline using a Random Forest / one-class teacher as a lightweight CPU baseline before moving to CNN/contrastive approaches:

1. **Stage 1** — train a one-class model (Isolation Forest) using only the labeled (`label=1`) samples.
2. **Stage 2** — evaluate the model's confidence on a held-out set of labeled samples vs. the unlabeled pool.
3. **Stage 3** — if the confidence separation holds up, bring the unlabeled samples into training via PU learning with assumed negatives and an iterative pseudo-labeling loop.

Feature granularity: **phylum** level (with genus-level features available for a finer-grained follow-up).

See [plano_bootstrap_selftraining.md](plano_bootstrap_selftraining.md) for the full implementation spec (in Portuguese), including module breakdown, config schema, and validation criteria.

## Implementation

[`bootstrap_ssl/`](bootstrap_ssl/) implements the pipeline: data loading/cleaning, teacher models (one-class and PU Random Forest), weak augmentation, the iterative self-training loop, confidence evaluation/plots, and a `main.py` CLI. See [bootstrap_ssl/README.md](bootstrap_ssl/README.md) for setup and usage.

## Reference

"Simplified Testing" diagram (Prof. Gail Rosen, EESI Lab) and Phan, Brouard & Mourad (2024), *Briefings in Bioinformatics* — self-supervised learning via pseudo-labeling with assumed negatives sampled from the unlabeled pool (Noisy Student variant with confidence weighting). A Random Forest teacher replaces a CNN/LLM for a fast CPU baseline.
