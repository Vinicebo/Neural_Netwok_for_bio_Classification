# scDifformer: what could apply to our model

Xiao et al., Nucleic Acids Research 2026, 54, gkag706. Round 6, Task 8. Main text read through the
PDF's text layer. The figures and the supplementary tables were not read, so a claim that rests on
them is not checked here. Methods #1, #2 and #3 were then tested in round 7 (see "Round 7 results"
and the README); the others have not been implemented.

## Round 7 results

PRIME, Compendium and curatedMetagenomicData, 5 paired seeds, differences in LOPO against the same
representation without the method. Full tables, checks and caveats: README, "Round 7".

| # | Method | PRIME | Compendium | curatedMetagenomicData | Conclusion |
|---|---|---|---|---|---|
| 1 | Rank encoding (A / M0 / M2) | −0.006 / −0.020 / −0.022, worse | −0.001 / −0.006 / −0.009; A lowers study control, M0 and M2 worse | −0.006 / −0.008 / −0.019, worse | Do not adopt |
| 1b | Rank with taxon median (A) | −0.006, worse | +0.001; lowers study control | −0.002, no clear effect | Not better than plain ranks |
| 2 | Masking 15% (M0 / M2) | −0.004 / −0.002, no clear effect | +0.017 / +0.008, helps LOPO | +0.009 / +0.008, helps LOPO | Lead only: not on PRIME, and study control rises in all 6 arms |
| 3 | Outliers within each project (A) | +0.003, no clear effect | −0.003 with fixed folds, no clear effect | +0.003, no clear effect | No reason to add it |

## What the paper does

| | scDifformer | Our model (M0 / M2) |
|---|---|---|
| Data | Single-cell RNA-seq, 34.2 million cells, 23,698 genes | 16S taxon counts, 47,382 samples, 96 projects, 4,593 genera |
| Input | Rank value encoding: genes ranked within each cell | log1p(counts / depth × 10⁴) |
| Model | 24-layer transformer, 8 heads, embedding 512, input 2,048 tokens | MLP autoencoder 4,593 → 512 → 128 → 32, about 4.85 million parameters |
| Stage 1 | Masked pre-training: hide 15% of genes, predict which they are | Reconstruct the whole profile, MSE |
| Stage 2 | Diffusion post-training: same weights, discrete diffusion with an absorbing state, spindle noise schedule, time step inferred from the number of masked tokens | None |
| Stage 3 | Fine-tuning: linear classification head, trained end to end on labels | Encoder frozen; latent goes to a random forest |
| Batch information | Not given to the model | M2: project one-hot at the decoder input |
| Hardware | 64 A100 GPUs for 119 h, then 72 A100 GPUs for 65.6 h | CPU, about 4 min of training |

Compared against: scPred (glm), scClassify, scBERT, Geneformer, CHETAH, scmap-cell, scmap-cluster,
Garnett, scFoundation, CellFM; scVI, scFoundation and scGPT for embeddings. No ComBat, Harmony or
similar batch-correction method appears in the annotation benchmark in the main text.

Metrics: accuracy and macro-F1, in 5-fold cross-validation and in pairs of studies (train on one,
test on the other).

## How strong the evidence is

**The diffusion stage has weak support.** It is the paper's main claim, and Table 1 is the direct
test (24L + diffusion against 24L, across studies):

| Bone marrow | Lung | Kidney | Pancreas | PBMC | Liver | Heart |
|---|---|---|---|---|---|---|
| +0.054 | +0.014 | +0.030 | +0.004 | −0.013 | −0.002 | −0.006 |

- It rises in 4 of 7 tissues, although the text says "across all tissues". The table gives no SD,
  seeds or test. Our own paired t on these seven values gives p = 0.23, with few points.
- The "Mean" column does not match the mean of the seven columns: 0.8788 against 0.8845 with
  diffusion, 0.8743 against 0.8727 without. Its difference is +0.005, the simple mean's is +0.012.
  The paper does not explain this, and it may use some weighting.
- The authors say themselves that the improvement should not be read as due to diffusion alone, and
  that more ablation studies are needed.

**Batch-effect removal is not measured in the text.** The paper shows UMAPs and accuracy, and reports
no number for how much study signal remains, so there is nothing equivalent to our study control.
We cannot use this paper to predict what these methods would do to our gap or study control.

**Scale does not transfer.** The depth and pre-training results come from a corpus about 700 times
larger than ours (in samples). Reliability: recent method, cited once according to the 27/10 meeting
(not checked here).

## Method by method

The tests below were proposed before round 7, using the round 5 protocol on PRIME: 5 paired seeds;
LOPO, macro-F1, gap and study control together; against A, M0 and M2.

| # | Method in the paper | Applies to us? | Cost | Minimal test |
|---|---|---|---|---|
| 1 | **Rank value encoding** | **Yes, directly.** Works on any count table and needs no new package. It replaces the input only | Low: one more option in `dl_extended.transform` | A, M0 and M2 on ranks. It can run with the compositional transforms of Task 14 |
| 2 | **Masked pre-training (15%)** | **Yes, adapted.** Hide 15% of the detected taxa at the input and still reconstruct the full profile. This is a denoising autoencoder, not their token prediction | Low: a few lines in `dl_extended.train` | M0 and M2 with masking against without |
| 3 | **Filter outliers within each dataset** (±3 SD of total and mitochondrial reads; fewer than 7 genes) | **Yes, adapted.** ±3 SD of depth and of unassigned share within each project, in place of a global cut. Minimum detected genera is needed only with masking | Low | Count what it removes, then raw genus LOPO. It adds to the filter question Gail has open |
| 4 | **Fine-tuning with a linear head** | **Yes, with care.** The labels must stay inside the fold, or the LOPO is no longer honest. Risk: supervised training can learn the study | Medium: one fine-tuning per fold; 10 folds by project reduce it | Head on M0 / M2 encoder, against the random forest on the same latent |
| 5 | **Pseudo-spots: mixing cells** | **Possible, and the adaptation is ours.** The paper uses mixtures for deconvolution, not classification. Mixing training samples from different projects of one body site could weaken the study ↔ site link | Medium: inside each fold | Random forest with and without mixtures. Exploratory |
| 6 | **Diffusion post-training** | **Not as published.** It relies on discrete tokens and on counting masks, and on a pre-trained transformer. The nearest analogue is a second training stage with masks of random level, informative taxa first | Analogue low; the real method would need a new model and GPUs | Only if #2 helps, and only the analogue |
| 7 | Penultimate-layer embedding | **Weak.** Their reason is that the last layer follows the prediction task, and our latent is not trained on a task. It would be the 128-dimension layer, and latent 64 was already worse than 32 in round 5 | Low | Not recommended |
| 8 | 24-layer transformer | **No.** Nothing here suggests that depth transfers to a corpus this small | High, needs GPUs | None |
| 9 | Attention weights for interpretation | **Only with a transformer.** We already have permutation and TF-IDF rankings | Depends on #8 | None |
| 10 | GraphSAGE and spatial deconvolution | **No.** We have no spatial data. The graph would also include the held-out samples | High | None |

## Why #1 and #2 first

Both are cheap, neither changes the architecture, and each has a clear reason to matter here:

- **Ranks** ignore absolute abundance within a sample, which could reduce a technical source of
  study signal. Depth still reaches them through which rare taxa are detected. Two risks are
  specific to our data:
  - The per-gene median that Geneformer divides by raises rare features, which for us could
    amplify rare contaminants, so test ranks with and without it.
  - A primer bias that changes the order of taxa survives ranking, so ranks do not solve PCR bias.
- **Masking** forces the encoder to use which taxa occur together, which could be body-site
  signal. Those patterns could equally be study-specific, so study control has to be read with it.

The paper does not test either of these against study signal. Rank encoding is used in all of its
compared arms, so its Table 1 says nothing about ranks.

Estimated time for #1 and #2 on PRIME, 5 seeds, from the round 5 run times: about 8 h on CPU (A on
ranks about 34 min per seed; each M0 or M2 condition about 17 min per seed).
