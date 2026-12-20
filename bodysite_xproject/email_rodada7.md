**Subject:** Round 7: DEBIAS-M on the Compendium, and PCA as a control for the autoencoders

**Figures (embedded in `email_rodada7_gmail.html`; also in `outputs/meeting_after_24nov/figures/`):**
`fig2_confusion_compendium.png`, `fig4_metrics_compendium.png`, `fig1_confusion_prime.png`, `fig3_metrics_prime.png`

---

Hi Professor Rosen,

Ahead of our meeting, here are two results: DEBIAS-M, the batch-correction method from our last meeting, tested on the Compendium, and a test of whether a simple method (PCA) does what our autoencoders do.

For each test I fixed the success criteria before running. I used 5 paired seeds and compared against the raw data run in the same environment.

## 1. DEBIAS-M on the Compendium

**Design**
- **Data:** the Compendium is gut only, so the target is world region (7 regions; chance is 0.143).
- **Folds:** the same 10 folds by project as before.
- **Setup:** I used the package's default settings and the version that does not see the test projects' labels.
- **Success criterion:** the project fingerprint should drop by at least 0.02 while region accuracy drops by no more than 0.01.

| Metric | Raw genus | DEBIAS-M | Difference |
|---|---|---|---|
| Region accuracy on new projects (higher is better) | 0.2296 ± 0.0015 | 0.1442 ± 0.0002 | −0.0854 ± 0.0017, worse in all 5 seeds |
| Project fingerprint (lower is better) | 0.7742 ± 0.0012 | 0.6990 ± 0.0011 | −0.0751 ± 0.0018, lower in all 5 seeds |

Values are the mean ± standard deviation over 5 seeds. The difference is paired by seed. The project fingerprint is the accuracy of a forest that guesses the project.

![Confusion matrices, Compendium: raw genus and DEBIAS-M](outputs/meeting_after_24nov/figures/fig2_confusion_compendium.png)

**How to read the matrices:** true region is in the rows and predicted region in the columns. Each cell is the share of that row, green where the prediction is correct and red where it is wrong. The figures show seed 0.

- **Raw genus:** most samples already go to Europe & Northern America, which has 24,858 of the 37,378 samples. Only Sub-Saharan Africa (36%) and Central & Southern Asia (20%) are partly recognised.
- **DEBIAS-M:** 99–100% of every region goes to Europe & Northern America.

![Accuracy, precision, recall and project fingerprint, Compendium](outputs/meeting_after_24nov/figures/fig4_metrics_compendium.png)

Plain accuracy barely moves (0.70 to 0.66), because the large class stays correct. The per-class averages show the loss:
- precision falls from 0.39 to 0.24;
- recall falls from 0.23 to 0.14, which is chance.

These per-class numbers and the matrices come from seed 0; the bars on the right of the figure show the mean ± standard deviation over 5 seeds.

DEBIAS-M's own linear classifier is also near chance (0.1539 ± 0.0009).

**My reading**
- **It is a trade, and a worse one than our autoencoders.** DEBIAS-M removes project signal, but it takes almost all region signal with it.
- **Likely reason:** in the Compendium each project comes from a single region, so making the projects look alike also makes the regions look alike.
- **Limit:** I only tried the default settings. A weaker correction might trade better, but tuning it fairly needs nested folds.
- **PRIME:** I did not run it there.

## 2. PCA and NMF as a control for the autoencoders (PRIME, genus, body site)

**The question:** is the effect of our autoencoders just the result of compressing the data to 32 numbers?

**Design:** I replaced the autoencoder with two linear methods, PCA and NMF, each also compressing to 32 numbers. Everything else is the same: same input, same random forest, same seeds.

| Representation | Body-site accuracy on new studies (higher is better) | Study fingerprint (lower is better) |
|---|---|---|
| Raw genus | 0.6256 ± 0.0013 | 0.8961 ± 0.0007 |
| M0 (plain autoencoder) | 0.6240 ± 0.0053 | 0.8778 ± 0.0014 |
| M2 (autoencoder with the study in the decoder) | 0.6231 ± 0.0040 | 0.8466 ± 0.0014 |
| PCA, fit on all samples | 0.6272 ± 0.0009 | 0.8491 ± 0.0008 |
| PCA, fit on training studies only | 0.6229 ± 0.0016 | 0.8460 ± 0.0010 |
| NMF | 0.6102 ± 0.0010 | 0.8609 ± 0.0009 |

Values are the mean ± standard deviation over 5 seeds. The differences below are paired by seed, also as mean ± standard deviation.

**What it shows**
- **PCA fit on training studies only matches M2 on both metrics.** M2 minus PCA is +0.0002 ± 0.0026 in accuracy and +0.0006 ± 0.0012 in fingerprint.
- **PCA beats M0 on the fingerprint.** M0 carries 0.0318 ± 0.0018 more study signal, higher in all 5 seeds, at the same accuracy (+0.0011 ± 0.0058).
- **Most of the fingerprint drop comes from compression.** PCA alone lowers the study fingerprint by 0.0470 ± 0.0008 against raw genus, in all 5 seeds. Most of the drop we credited to the autoencoders comes from compressing, not from deep learning.
- **NMF is the weakest compression.** It is the only case where an autoencoder (M0) does better on accuracy, by 0.0138 ± 0.0044 in all 5 seeds.
- **The transductive pre-training barely matters.** Fitting PCA also on the held-out studies adds +0.0043 ± 0.0018 accuracy. That is below the 0.005 threshold I fixed in advance, so the autoencoder numbers, which also pre-train on the held-out studies, still stand.
- **Accuracy on new studies does not move.** It stays between 0.61 and 0.63 with every representation.

![Confusion matrices, PRIME: raw genus, M2, PCA (training only) and M0](outputs/meeting_after_24nov/figures/fig1_confusion_prime.png)

**The confusion matrices look the same for all four representations.**
- **Large sites:** gut, oral, skin and urogenital are above 77%.
- **Small sites:** nasal is correct only 19–24% of the time (it goes to skin and oral), and lower airway 0–3% (it goes to gut and oral).

No representation fixed the small classes.

All forests already use balanced class weights: each sample gets the weight N / (K × class size), with N = 47,330 samples and K = 6 classes, so every class counts the same in total. The table shows the weights for raw genus, seed 0; in LOPO they are recomputed in each training run, so they vary slightly.

| Body site | Samples | Studies | Weight per sample |
|---|---|---|---|
| Gut | 32,137 | 51 | 0.25 |
| Oral | 7,173 | 34 | 1.10 |
| Skin | 3,131 | 14 | 2.52 |
| Urogenital | 2,590 | 15 | 3.05 |
| Nasal | 1,684 | 11 | 4.68 |
| Lower airway | 615 | 9 | 12.83 |

One lower-airway sample counts about 51 times a gut sample, but the class comes from only 9 studies. The weights balance the classes, not the studies, so these errors are not just a sample-size problem. My guess, not yet checked, is that nasal and lower airway come from few studies, so the model learns those studies rather than the body site. More weight per class would only give more weight to the same few studies.

![Accuracy, precision, recall and study fingerprint, PRIME](outputs/meeting_after_24nov/figures/fig3_metrics_prime.png)

## Questions for the meeting

(a) Since PCA does as well as the autoencoders, should I use PCA as the baseline representation from now on, or is there a reason to keep the autoencoders?

(b) Is it worth tuning DEBIAS-M's correction strength with nested folds, or should we stop here?

(c) Should I look at the small classes next? I would first count the studies behind nasal and lower airway, which takes minutes, and then try weighting by study instead of by class, so that no single large study defines a class.

Best,
Vinícius
