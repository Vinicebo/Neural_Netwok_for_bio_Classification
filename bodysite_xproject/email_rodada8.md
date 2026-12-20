**Subject:** Round 8: project and region, instrument correction, DEBIAS-M and PCA, MicrobeAtlas

**Attachment:** `heatmap_all_projects.png` (the heatmap of all 263 projects)

**Figures (embedded in `email_rodada8_gmail.html`):** `resultados_email_rodada8/fig_prime_confusion.png` and `fig_compendium_confusion.png`

---

Hi Professor Rosen,

Thank you for your emails. Short answers first, then the numbers, then three questions.

**In short**
- **The project almost determines the region** on the Compendium (uncertainty coefficient U = 0.983; 253 of 263 projects hold one region).
- **The instrument tells much less** (U 0.055), but no correction by instrument that I tried met my criterion.
- **DEBIAS-M lowers the study fingerprint but loses accuracy on new projects**, on both databases (balanced accuracy −0.050 for body site on PRIME, −0.085 for region on the Compendium).
- **PCA(32) lowers the fingerprint and keeps accuracy on new projects**, but loses accuracy when studies are mixed. No method raised accuracy on new projects.

## 1. Project and region (your email of 08/12)

I used the 37,378 samples of 263 projects that the DEBIAS-M runs score, with 7 regions and at most 200 samples per project. Without that cap, U is 0.942 and 265 of 275 projects hold one region.

| Check | Result |
|---|---|
| Projects with one region only | 253 of 263 (96.2%), holding 95.9% of the samples |
| Predict each sample's region from its project's majority region | accuracy 0.992 ± 0.003, balanced accuracy 0.978 ± 0.017 |
| Uncertainty coefficient U(region given project) | 0.983, 95% interval 0.968 to 0.994; permutation p = 0.0001 (10,000 shuffles) |
| Always guess the largest region (Europe and Northern America) | accuracy 0.665, balanced accuracy 0.143 |

This is one computation without seeds, so ± is the SD of a bootstrap over projects. The attached heatmap shows every project; 10 of them mix regions.

- **This is association inside the projects that exist.** It does not test unseen projects. The confounding is near perfect, not perfect, and with these data I cannot tell which differences between projects are technical and which are geographic.
- **DEBIAS-M by project lowers the fingerprint (0.774 to 0.699) but region balanced accuracy falls from 0.230 to 0.144.** PCA lowers the fingerprint more (0.541) and keeps the region (0.231). This suggests the loss is not forced by the confounding alone, but it is a weak test: region balanced accuracy is close to chance (0.143).

## 2. Correcting by instrument (your second email)

| Factor | Levels | U(region given factor) |
|---|---|---|
| Project | 263 | 0.983 |
| Instrument family | 7 (one is "unspecified") | 0.055 |
| Instrument model | 11 | 0.065 |

The family is far less tied to the region, but it is nearly nested in the project: 258 of 263 projects use one family, and MiSeq holds 84.9% of the samples.

The criterion, fixed before the run: against raw genus, the instrument fingerprint (the balanced accuracy of a forest that guesses the instrument) must fall by at least 0.02, while region balanced accuracy falls by at most 0.01, in at least 4 of 5 seeds.

| Arm (5 seeds, mean ± SD) | Region balanced accuracy | Project fingerprint | Instrument fingerprint, balanced | Meets the criterion |
|---|---|---|---|---|
| Raw genus | 0.230 ± 0.002 | 0.774 ± 0.001 | 0.532 ± 0.007 | |
| DEBIAS-M by project | 0.144 ± 0.000 | 0.699 ± 0.001 | 0.466 ± 0.002 | 0 of 5 seeds |
| DEBIAS-M by instrument | 0.223 ± 0.001 | 0.850 ± 0.002 | 0.734 ± 0.010 | 0 of 5 seeds |

- **DEBIAS-M by instrument keeps the region** (−0.006 ± 0.001 against raw genus) **but raises the instrument fingerprint** by +0.201 ± 0.013, in all 5 seeds.
- **Four corrections on CLR data** ran on one seed only, and none meets the criterion there.

## 3. Raw genus, PCA(32) and DEBIAS-M on both databases

Same samples, folds and seeds for the three arms (mean ± SD over seeds 0 to 4). PCA(32) keeps 32 components and is fit inside each training fold. The study fingerprint is the accuracy of a forest that guesses the study or project (lower is better). Micro F1 equals accuracy, because each sample has one label.

**PRIME, body site** (10 folds by study)

| Arm | Accuracy | Balanced accuracy | F1 (weighted) | Macro F1 | Micro F1 | Study fingerprint | Fingerprint, balanced |
|---|---|---|---|---|---|---|---|
| Raw genus | 0.889 ± 0.001 | 0.622 ± 0.001 | 0.883 ± 0.001 | 0.607 ± 0.003 | 0.889 ± 0.001 | 0.896 ± 0.001 | 0.641 ± 0.003 |
| PCA(32) | 0.886 ± 0.000 | 0.621 ± 0.001 | 0.883 ± 0.000 | 0.616 ± 0.001 | 0.886 ± 0.000 | 0.846 ± 0.001 | 0.485 ± 0.003 |
| DEBIAS-M | 0.873 ± 0.001 | 0.573 ± 0.001 | 0.862 ± 0.001 | 0.555 ± 0.002 | 0.873 ± 0.001 | 0.872 ± 0.000 | 0.557 ± 0.003 |

**Compendium, world region** (10 folds by project, so each model is scored on projects it did not train on)

| Arm | Accuracy | Balanced accuracy | F1 (weighted) | Macro F1 | Micro F1 | Project fingerprint | Fingerprint, balanced |
|---|---|---|---|---|---|---|---|
| Raw genus | 0.699 ± 0.001 | 0.230 ± 0.002 | 0.604 ± 0.002 | 0.243 ± 0.002 | 0.699 ± 0.001 | 0.774 ± 0.001 | 0.740 ± 0.002 |
| PCA(32) | 0.699 ± 0.001 | 0.231 ± 0.001 | 0.615 ± 0.001 | 0.248 ± 0.001 | 0.699 ± 0.001 | 0.541 ± 0.001 | 0.512 ± 0.002 |
| DEBIAS-M | 0.664 ± 0.000 | 0.144 ± 0.000 | 0.534 ± 0.000 | 0.118 ± 0.000 | 0.664 ± 0.000 | 0.699 ± 0.001 | 0.659 ± 0.001 |

![PRIME confusion matrices: raw genus, PCA(32) and DEBIAS-M](resultados_email_rodada8/fig_prime_confusion.png)

![Compendium confusion matrices: raw genus, PCA(32) and DEBIAS-M](resultados_email_rodada8/fig_compendium_confusion.png)

The matrices are from seed 0: each row is a true class, and each cell is the share of its samples predicted as the column class. The balanced accuracy in the panel titles is for seed 0, so it can differ by up to 0.002 from the 5-seed tables.

- **PRIME:** all three arms find gut (recall about 95%) and oral (88 to 90%). DEBIAS-M loses most in skin (recall 73% against 87% for raw genus) and nasal (6% against 17%). PCA loses urogenital (77% against 86%).
- **Compendium:** Europe and Northern America holds 66.5% of the samples, and every arm finds it 98 to 100% of the time. DEBIAS-M sends 99 to 100% of the samples of every other region there, and predicts another region for only 219 of 37,378 samples.

**How I read it** (differences against raw genus, paired by seed)
- **PCA keeps the accuracy on new projects** (balanced accuracy −0.001 ± 0.001 on PRIME, +0.002 ± 0.001 on the Compendium) **and lowers the fingerprint** by 0.050 ± 0.001 and 0.234 ± 0.001, in all 5 seeds. When studies are mixed in the folds it does lose accuracy (balanced accuracy 0.808 to 0.776 on PRIME, 0.415 to 0.384 on the Compendium).
- **DEBIAS-M lowers the fingerprint and loses accuracy on both:** balanced accuracy −0.050 ± 0.002 on PRIME and −0.085 ± 0.002 on the Compendium; fingerprint −0.024 ± 0.001 and −0.075 ± 0.002. I used its default settings and did not tune it. It sees the counts, never the labels, of the held-out projects.
- **The PRIME numbers use 10 folds by study,** because DEBIAS-M is too slow to train once per study. On the same folds, raw genus and PCA have balanced accuracy 0.622 and 0.621, against 0.626 and 0.623 in leave-one-study-out. DEBIAS-M's fingerprint on PRIME may be overstated, so its drop of 0.024 may be understated. I have not tested this.

## 4. MicrobeAtlas (metadata only)

I only checked the metadata: no OTU table downloaded and no model trained. With body site as the label and at most 200 runs per project in both databases, U(site given project) is 0.950 against 0.983 for region in the Compendium. Using every run it is 0.843 against 0.942. So the project predicts the site a little less, and how much depends on sampling. Only 3 of PRIME's 111 projects appear there, but their 25,714 runs are 48.7% of PRIME's runs (mostly American Gut), so a test set on MicrobeAtlas would have to leave them out. Also, 72.1% of the Compendium runs I drew are in MicrobeAtlas. The Nasal label is weak: it is the majority label in only 13 of the 30 projects that have it.

## Questions

(a) Every correction by instrument that I tried fails the criterion: DEBIAS-M with 5 seeds, and four CLR variants with seed 0 only. Should I try ConQuR or MMUPHin by instrument (both need R), or stop the instrument line here?

(b) Is it acceptable to compare DEBIAS-M on PRIME with 10 folds by study, or would you prefer a smaller subset of studies with the full leave-one-out?

(c) May I download the MicrobeAtlas OTU table (3.3 GB) and taxonomy (935 MB), about 4.2 GB, and install two packages to read it (h5py and biom-format)? I would then run raw genus, PCA(32) and DEBIAS-M with the same metrics.

Best,
Vinícius
