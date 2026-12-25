# <id> - <short name>

- **Status:** draft | frozen
- **Opened:** YYYY-MM-DD
- **Frozen:** YYYY-MM-DD
- **Round / meeting:** rodada N, for the DD/MM meeting

## Question

One sentence. What would we know after this run that we do not know now?

## Hypothesis

What we expect and why. Cite the README section or the paper that motivates it.

## Method

The arm, in enough detail to rerun it: script, config, rank, representation, what is fitted where.
State explicitly whether the arm is transductive (sees held-out counts and study ids, never
held-out body-site labels) or inductive (fits inside the fold).

## Data and folds

- Base: PRIME (body site) | Compendium (world region) | curatedMetagenomicData
- Samples and studies after `audit_design`:
- Fold partition: LOPO | frozen `outputs/round6/compendium/folds_groupkfold10.csv` | other
- Environment: main (numpy 2.2) | DEBIAS-M venv (numpy 1.26)

## Baselines on the same samples, folds and seeds

- [ ] raw genus (A)
- [ ] PCA(32)
- [ ] DEBIAS-M
- [ ] other:

## Primary metric

Exactly one, on a named target.

## Decision rule (fixed before running)

A number. Paired over seeds 0-4. State the study-control bound too, since study and body site are
confounded and a gain in one usually costs the other.

## Negative controls planned

- [ ] permuted labels -> balanced accuracy must fall to about 1 / (number of classes)
- [ ] study control of the representation against raw genus (also balanced, and without PRJEB11419)
- [ ] random features of the same dimension
- [ ] smoke or single-seed reproduction against the saved CSV

## Cost

CPU hours, and whether the run needs the background.

The result, the verdict and what it does not show go in `<id>.result.md`, so this card stays
unchanged and `reprodutor` can read it without seeing any number.
