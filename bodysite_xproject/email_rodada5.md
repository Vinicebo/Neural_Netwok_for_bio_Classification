**Subject:** Round 5 results: M2 with seeds, Optuna, variance across projects, Patescibacteria

**Attachments (in this order):**
1. `fig_autoencoder_variants.png`
2. `fig_optuna_pareto.png`
3. `fig_variance_by_taxon.png`
4. `fig_patescibacteria.png`
5. `phyla_rankings_and_study_quality.xlsx` (updated)

---

Hi Professor Rosen,

Here are the round 5 results ahead of tomorrow's call. I attached four figures and the updated spreadsheet (`phyla_rankings_and_study_quality.xlsx`). The numbers below are the ones behind them.

In short: the study-conditioned decoder (M2) lowers the study fingerprint by about 5 points without a significant loss of LOPO, but it does not raise LOPO, and tuning it with Optuna did not improve on it. Details by item.

## 1. M2 (study-conditioned decoder) with 5 seeds

The drop in study control is far larger than the seed noise, and LOPO holds. Raw genus and ablation B were run with the same seeds, so every comparison is paired.

| Representation | LOPO | Gap | Study control |
|---|---|---|---|
| Raw genus | 0.626 ± 0.001 | 0.183 | 0.896 |
| Ablation B | 0.629 ± 0.002 | 0.166 | 0.871 |
| M0 (plain) | 0.624 ± 0.005 | 0.186 | 0.878 |
| M2, latent 32 | 0.623 ± 0.004 | 0.158 | 0.847 |

M2 minus raw genus gives −0.050 ± 0.001 in study control, the same in all 5 seeds (the seed SD of the study control is 0.001). LOPO changes by −0.003 (p = 0.22), and macro-F1 rises 0.016 in every seed. About 3.1 of the 5 points come from the conditioned decoder itself (M2 minus M0). Against ablation B, M2 removes 2.4 more points of study control, but its LOPO is 0.006 lower (B is better in all 5 seeds). So M2 does not raise LOPO: against raw genus it removes study signal without a significant LOPO loss, and against B it costs 0.006.

Other variants (3 seeds each, latent 32 and 30 epochs unless stated):

- **Latent 16:** LOPO 0.638 ± 0.009, study control 0.843. This was the best LOPO of the round, but I looked at it after seeing the results, so I treat it as exploratory. Latent 64 is worse (0.614, 0.837).
- **More epochs** keep lowering the study control (0.847 at 30, 0.835 at 60, 0.824 at 100) with a slight loss of LOPO (0.623, 0.621, 0.616).
- **Adversary with λ = 0.03 and warm-up (M1):** LOPO 0.625, study control 0.751. The training is unstable (the adversary's loss swings to 100–600, against 4.7 at chance), so this is one seed and only a lead. The version where the adversary also sees the body site gave the same (0.625, 0.743), and it is not an honest LOPO because it uses the body-site labels of the held-out studies.

## 2. Autoencoder implementation (figure 1)

No diffusion model is involved. These are three ordinary autoencoders: encoder 4,593 → 512 → 128 → 32, mirrored decoder, MSE on log1p(counts / depth × 10⁴), Adam at 1e-3, batch 512, 30 epochs, about 4.85 million parameters. M1 adds an adversary (32 → 128 → study) behind a gradient-reversal layer. M2 concatenates the study one-hot to the latent at the decoder input; the encoder never sees the study. Pre-training uses all 52,826 samples without body-site labels and is transductive: it sees the counts and study IDs of the held-out studies, never their labels. The latent goes into the same random forest and the same LOPO / mixed / study control as everything else.

**Figure 1:** the three autoencoders as boxes (input, encoder, 32-dimensional latent, decoder). The vermillion boxes mark where the study label enters: the target of the adversary in M1, the decoder input in M2.

## 3. Optuna (figure 2)

To keep the LOPO honest I split the 96 studies once into 29 for tuning and 67 for evaluation, so the evaluation studies were never seen by the search. A multi-objective GPSampler (36 trials, 27 minutes) maximised body-site accuracy and minimised study accuracy on the tuning studies. I then retrained three points of the Pareto front and evaluated them once, on the 67 evaluation studies (seed 42):

| Model | LOPO | Gap | Study control |
|---|---|---|---|
| Raw genus | 0.599 | 0.215 | 0.913 |
| M0, default | 0.599 | 0.215 | 0.901 |
| M2, default | 0.584 | 0.210 | 0.877 |
| Pareto: best body site | 0.578 | 0.160 | 0.847 |
| Pareto: lowest study accuracy | 0.563 | 0.115 | 0.811 |
| Pareto: knee | 0.554 | 0.118 | 0.806 |

Every step down in study control cost LOPO (−0.006 to −0.030 against the default M2), so the tuning confirms the hand-picked M2 rather than improving on it. A BoTorch search on the same split found the same two groups of solutions (log1p inputs: better body site, high study accuracy; relative-abundance inputs: the reverse). One caveat: on these 67 studies, with one seed, the default M2 is 0.015 below raw genus on LOPO, while with 5 seeds on all 96 studies the difference was −0.003 and not significant.

**Figure 2** shows the search itself, on the 29 tuning studies (not the table above, which is the final evaluation on the 67 evaluation studies). Each dot is one of the 36 trials: x = how well the study can be identified (lower is better), y = body-site accuracy (higher is better). The orange step line is the Pareto front, the best trade-offs; marker shape is the input transform; hollow dots are the 10 random start-up trials. The three labelled points are the ones evaluated in the table.

## 4. Variance across projects: the spreadsheet and figure 3

The tab "Variance by project" is now the updated version. It still has the variance, SD, mean and number of projects for each of the 134 phyla (the live formulas VAR, STDEV, AVERAGE, COUNTIF over the 96 project columns), and I added:

- Coefficient of variation (SD / mean) and the range (max − min) across projects.
- The rank of each phylum by variance and by CV.
- Two columns with η² of body site: the share of the variation among (project, body site) mean abundances that body site explains, with all studies and without the low-quality ones.

There is also a new tab, "Top 25 without low-quality", with the TF-IDF and permutation rankings recomputed without the 6 low-quality studies.

**Why the CV:** the variance grows with abundance, so the abundant phyla are always at the top. The CV compares phyla of different sizes. Among the five phyla with the largest variance, Unassigned has by far the largest CV (3.46: mean 4.5%, SD 15.7%; the other four are 0.45 to 0.84): it is near zero in most projects and very high in a few. Phyla seen in a single project have CV = √96 = 9.8 by construction, so I would read the CV only for phyla present in at least 10 projects.

**Your Actinobacteriota hypothesis is partly confirmed.** Body site explains η² = 0.30 of its variation, the highest of the five abundant phyla with all studies (Bacteroidota 0.27, Firmicutes 0.12, Proteobacteria 0.09, Unassigned 0.08), and in the direction you expected (median 24.1% on skin vs 4.9% in gut). The other 70% is variation between projects within the same body site. Firmicutes, Proteobacteria and Unassigned vary mostly between projects. Without the low-quality studies Bacteroidota rises to 0.32.

**Figure 3:** SD across projects (y) against mean abundance (x), both on log axes, one dot per taxon (left: phyla with mean ≥ 0.01%; right: the 50 most abundant genera). Dots on the dashed diagonal have SD = mean (CV = 1); dots above it vary more than their size would suggest. The colour is η² of body site: dark = the variation is mostly body site, white = mostly between projects within a body site.

## 5. Patescibacteria (figure 4)

It is an oral phylum. 14 of the 15 studies with the highest mean have oral samples (the exception is a lower-airway study at 1.1%), and 78.9% of its reads come from the mouth. The highest values are 3.7%, 3.1% and 2.4% in oral studies. Within the mouth the spread is still large (0 to 3.7% across 35 oral studies), across different variable regions, so no single region explains it. Body site explains η² = 0.41 of its variation.

**Figure 4:** one dot per study within one body site (≥ 5 samples), mean relative abundance of Patescibacteria; the black bar is the median per body site, crosses are low-quality studies, and the six highest studies are labelled.

## 6. Other items from the last meeting

**Gut samples.** 44 of the 92 studies with Firmicutes have no gut sample, and Firmicutes is still a major phylum in them (median 37.4%; Urogenital 48.7%, Nasal 43.7%, Skin 39.6%, Oral 37.0%). So "most projects have gut samples" does not explain its prevalence. Your counts reproduce: 92 studies with Firmicutes, 48 with gut samples, 40 with stool, 4 with stomach (366 samples).

**70% unassigned filter** (a test only; it is off by default). Completely unassigned > 70% removes 2 studies (CHDH-CN-2024 and SABS-KR-2023). Not assigned to a phylum > 70% removes 3 (those two and CFCOP-DE-2024). No body site falls below 5 studies. LOPO moves by 0.003 to 0.005 (genus 0.623 → 0.627; phylum 0.497 → 0.500–0.501), the size of the seed noise, and the study control does not change (0.896 → 0.897 at genus). CORE-US-2025 and CFNS-DE-2025 stay under both definitions, although they have zero Firmicutes.

**Eukaryota.** The reads peak in V4 and are absent in V1-V2. Mitochondria are classified inside Bacteria in SILVA, so they are not the source. It fits off-target 18S, probably from the host, amplified by the V4 primers (eukaryotic and mitochondrial reads go together across studies, ρ = 0.54, and are highest in lower airway and nasal samples). Fungi are 0.019% of reads, 96.7% of them from the American Gut Project. Region and laboratory are confounded, so this cannot be separated from a study effect.

## Questions for tomorrow

(a) Do we apply an unassigned filter at all? If so, which definition and cutoff, and should zero Firmicutes also be a criterion? (The test shows it does not change the benchmark, so it is a data-quality decision.)

(b) Do we continue with M2? Options: confirm latent 16 with more seeds and a criterion fixed in advance, a count likelihood instead of MSE, retraining the encoder inside each LOPO fold, or a stable adversary.

Best,
Vinícius
