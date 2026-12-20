# Project x region analysis

Data: 427,906 samples, 1,848 projects, 7 regions (file `labelled_no_placeholder.csv.gz`, columns `project` and `site`).

## 2. Projects from a single region
- 1,758 of 1,848 projects (95.1%) have samples from one region only.
- They hold 78.5% of the samples.
- Median project purity (share of the majority region): 1.000.
- 132 projects have a single sample and are single-region trivially; among projects with 2+ samples the share is 94.8%.

## 3. Predicting region from the project's majority region
- Accuracy: 0.926 (SD 0.019 over projects). Majority-class baseline (Gut): 0.595.
- Balanced accuracy: 0.826 (SD 0.032 over projects). Chance: 0.143.
- Macro F1: 0.844 (SD 0.030 over projects); weighted F1: 0.925.
- This measures association inside the existing projects, not generalisation to unseen projects.

## 4. Uncertainty coefficient I(P;R)/H(R)
- H(R) = 1.843 bits, I(P;R) = 1.568 bits, U = 0.851 (SD 0.039 over projects).
- Permutation test (10,000 shuffles of region among samples, projects fixed): null mean U = 0.0097, max 0.0102; p = 0.0001 (smallest possible: 0.0001).
- Under the same null, majority-region accuracy averages 0.595 and balanced accuracy 0.143, the same as the majority-class baseline and chance: the projects are large enough that a shuffled project's majority is almost always Gut, so without a real association the project labels add nothing to the plain baselines.

## Per region

| Region | Samples | Projects | Projects where it is the majority | Recall | Precision |
|---|---:|---:|---:|---:|---:|
| Gut | 254,668 | 1223 | 1186 | 0.970 | 0.979 |
| Oral | 59,996 | 333 | 287 | 0.880 | 0.798 |
| Skin | 44,164 | 154 | 122 | 0.804 | 0.784 |
| Urogenital | 41,035 | 124 | 104 | 0.913 | 0.966 |
| LowerAirway | 18,844 | 115 | 110 | 0.994 | 0.948 |
| Nasal | 6,212 | 30 | 13 | 0.337 | 0.722 |
| Stomach (extra) | 2,987 | 34 | 26 | 0.886 | 0.989 |
