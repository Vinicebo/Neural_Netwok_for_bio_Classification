# Project x region analysis

Data: 428,849 samples, 1,824 projects, 6 regions (file `labelled_six_sites.csv.gz`, columns `project` and `site`).

## 2. Projects from a single region
- 1,738 of 1,824 projects (95.3%) have samples from one region only.
- They hold 78.3% of the samples.
- Median project purity (share of the majority region): 1.000.
- 131 projects have a single sample and are single-region trivially; among projects with 2+ samples the share is 94.9%.

## 3. Predicting region from the project's majority region
- Accuracy: 0.920 (SD 0.020 over projects). Majority-class baseline (Gut): 0.596.
- Balanced accuracy: 0.810 (SD 0.035 over projects). Chance: 0.167.
- Macro F1: 0.816 (SD 0.036 over projects); weighted F1: 0.920.
- This measures association inside the existing projects, not generalisation to unseen projects.

## 4. Uncertainty coefficient I(P;R)/H(R)
- H(R) = 1.805 bits, I(P;R) = 1.516 bits, U = 0.840 (SD 0.040 over projects).
- Permutation test (10,000 shuffles of region among samples, projects fixed): null mean U = 0.0084, max 0.0089; p = 0.0001 (smallest possible: 0.0001).
- Under the same null, majority-region accuracy averages 0.596 and balanced accuracy 0.167, the same as the majority-class baseline and chance: the projects are large enough that a shuffled project's majority is almost always Gut, so without a real association the project labels add nothing to the plain baselines.

## Per region

| Region | Samples | Projects | Projects where it is the majority | Recall | Precision |
|---|---:|---:|---:|---:|---:|
| Gut | 255,638 | 1224 | 1187 | 0.967 | 0.979 |
| Oral | 60,876 | 334 | 287 | 0.867 | 0.798 |
| Skin | 44,164 | 154 | 122 | 0.804 | 0.785 |
| Urogenital | 42,064 | 125 | 104 | 0.891 | 0.966 |
| LowerAirway | 19,895 | 116 | 111 | 0.994 | 0.846 |
| Nasal | 6,212 | 30 | 13 | 0.337 | 0.722 |
