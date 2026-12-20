# Project x region analysis

Data: 431,854 samples, 1,849 projects, 7 regions (file `labelled_main.csv.gz`, columns `project` and `site`).

## 2. Projects from a single region
- 1,758 of 1,849 projects (95.1%) have samples from one region only.
- They hold 77.8% of the samples.
- Median project purity (share of the majority region): 1.000.
- 132 projects have a single sample and are single-region trivially; among projects with 2+ samples the share is 94.7%.

## 3. Predicting region from the project's majority region
- Accuracy: 0.920 (SD 0.019 over projects). Majority-class baseline (Gut): 0.592.
- Balanced accuracy: 0.820 (SD 0.033 over projects). Chance: 0.143.
- Macro F1: 0.832 (SD 0.032 over projects); weighted F1: 0.919.
- This measures association inside the existing projects, not generalisation to unseen projects.

## 4. Uncertainty coefficient I(P;R)/H(R)
- H(R) = 1.852 bits, I(P;R) = 1.562 bits, U = 0.843 (SD 0.039 over projects).
- Permutation test (10,000 shuffles of region among samples, projects fixed): null mean U = 0.0096, max 0.0101; p = 0.0001 (smallest possible: 0.0001).
- Under the same null, majority-region accuracy averages 0.592 and balanced accuracy 0.143, the same as the majority-class baseline and chance: the projects are large enough that a shuffled project's majority is almost always Gut, so without a real association the project labels add nothing to the plain baselines.

## Per region

| Region | Samples | Projects | Projects where it is the majority | Recall | Precision |
|---|---:|---:|---:|---:|---:|
| Gut | 255,638 | 1224 | 1186 | 0.966 | 0.979 |
| Oral | 60,876 | 334 | 287 | 0.867 | 0.798 |
| Skin | 44,164 | 154 | 122 | 0.804 | 0.784 |
| Urogenital | 42,064 | 125 | 104 | 0.891 | 0.966 |
| LowerAirway | 19,895 | 116 | 111 | 0.994 | 0.834 |
| Nasal | 6,212 | 30 | 13 | 0.337 | 0.722 |
| Stomach (extra) | 3,005 | 35 | 26 | 0.881 | 0.989 |
