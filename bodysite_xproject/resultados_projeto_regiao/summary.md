# Project x region analysis

Data: 37,378 samples, 263 projects, 7 regions (file `meta.csv`, columns `project` and `region`).

## 2. Projects from a single region
- 253 of 263 projects (96.2%) have samples from one region only.
- They hold 95.9% of the samples.
- Median project purity (share of the majority region): 1.000.

## 3. Predicting region from the project's majority region
- Accuracy: 0.992 (SD 0.003 over projects). Majority-class baseline (Europe and Northern America): 0.665.
- Balanced accuracy: 0.978 (SD 0.017 over projects). Chance: 0.143.
- Macro F1: 0.981 (SD 0.014 over projects); weighted F1: 0.992.
- This measures association inside the existing projects, not generalisation to unseen projects.

## 4. Uncertainty coefficient I(P;R)/H(R)
- H(R) = 1.641 bits, I(P;R) = 1.614 bits, U = 0.983 (SD 0.007 over projects).
- Permutation test (10,000 shuffles of region among samples, projects fixed): null mean U = 0.0196, max 0.0228; p = 0.0001 (smallest possible: 0.0001).
- Under the same null, majority-region accuracy averages 0.665 and balanced accuracy 0.143, the same as the majority-class baseline and chance: the projects are large enough that a shuffled project's majority is almost always Europe and Northern America, so without a real association the project labels add nothing to the plain baselines.

## Per region

| Region | Samples | Projects | Projects where it is the majority | Recall | Precision |
|---|---:|---:|---:|---:|---:|
| Europe and Northern America | 24,858 | 178 | 173 | 0.996 | 0.996 |
| Eastern and South-Eastern Asia | 5,960 | 46 | 45 | 0.998 | 1.000 |
| Sub-Saharan Africa | 2,195 | 18 | 15 | 0.960 | 0.980 |
| Central and Southern Asia | 1,614 | 11 | 11 | 1.000 | 0.925 |
| Australia/New Zealand | 1,194 | 10 | 8 | 0.945 | 1.000 |
| Northern Africa and Western Asia | 833 | 6 | 5 | 0.962 | 0.988 |
| Latin America and the Caribbean | 724 | 8 | 6 | 0.988 | 1.000 |
