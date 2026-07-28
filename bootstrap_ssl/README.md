# Bootstrap Self-Training (Simplified Testing)

Implementation of the "Simplified Testing" pipeline (Prof. Gail Rosen, EESI Lab): an
iterative self-training / pseudo-labeling loop with a Random Forest teacher, used as a
lightweight CPU baseline for classifying microbiome samples (seasonal allergies vs.
unlabeled). See [../plano_bootstrap_selftraining.md](../plano_bootstrap_selftraining.md)
for the full spec this code implements.

## Setup

```bash
pip install -r requirements.txt
```

Place the three dataset CSVs under `./data/` (see `config.yaml` for the expected
filenames):

- `allergies_features_phylum_counts.csv`
- `allergies_features_genus_counts.csv`
- `allergies_labels_counts.csv`

## Usage

```bash
python main.py --config config.yaml
```

`config.yaml` controls two modes:

- **`mode: confidence_test`** (default) -- trains a teacher (`teacher: one_class` or
  `pu_negatives`) once and reports whether its confidence separates named (labeled)
  samples from the unnamed (unlabeled) pool. This is the Stage 1/2 deliverable: a
  histogram, a `Body_Site` confounding audit, and `separation_auroc`.
- **`mode: self_training`** -- runs the full "Simplified Testing" loop (`selftrain.py`):
  train teacher -> evaluate on a fixed test set -> weakly augment a random batch of the
  unlabeled pool -> keep predictions with `max_prob >= threshold` -> assign pseudo-labels
  via argmax -> merge them into the training set -> repeat. Requires
  `teacher: pu_negatives`.

Outputs are written to `output_dir` (default `./outputs/`): `metrics.json`, PNG plots,
and (in `self_training` mode) `history.csv` with one row per iteration.

## Stage 2 -- honest within-site confidence test

`main.py`'s `confidence_test` mode measures separation across all `Body_Site`s at once,
which is confounded by site composition (named samples are dominated by `Stool/feces`).
`etapa2_confidence_test.py` re-runs the one-class confidence test **within a single body
site**, with a permutation test (1000 shuffles) and an effect size, to check whether any
signal survives once the site confound is controlled for:

```bash
# Recommended: restrict both training and evaluation to Stool/feces
python etapa2_confidence_test.py --data-dir ./data --restrict-site "Stool/feces" --out-dir ./outputs_etapa2_stool

# Across-sites run, for comparison against the honest within-stool number
python etapa2_confidence_test.py --data-dir ./data --out-dir ./outputs_etapa2_all
```

Writes `etapa2_metrics.json` (AUROC, permutation p-value, effect size, verdict, and a
caveat about possible study/batch effects) and a confidence histogram + threshold
pass-rate PNG to `--out-dir`.

## Modules

| File | Responsibility |
|---|---|
| `data.py` | Load/merge the 3 CSVs, clean zero-sum samples, normalize, build named/unnamed/holdout pools |
| `augment.py` | Weak, shape-preserving augmentation of count matrices (multinomial, dirichlet, clr_noise, dropout) |
| `model.py` | Teacher models: `PUTeacher` (RF + assumed negatives) and `OneClassTeacher` (Isolation Forest / One-Class SVM) |
| `evaluate.py` | Confidence reporting, plots, and supervised metrics (AUROC/AUPR/accuracy) |
| `selftrain.py` | The iterative pseudo-labeling loop (`mode: self_training`) |
| `main.py` | CLI entry point orchestrating the above per `config.yaml` |
