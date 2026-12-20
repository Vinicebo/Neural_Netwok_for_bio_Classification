**Subject:** Round 6: the model on two other databases

**Attachment:** `datasets_comparison.md`

---

Hi Professor Rosen,

Here is the model tested on other databases ahead of our meeting: the Human Microbiome Compendium (Abdill et al., Cell 2025; v1.1.2 from Zenodo) and curatedMetagenomicData (Waldron lab). I attached a table of what each database offers and what is missing. The model is the same as in round 5 (raw genus, M0 and M2); nothing new was added to it.

In short: on both databases M2 lowers the study fingerprint again but does not improve prediction in new projects over raw genus. On curatedMetagenomicData, which has body site, all three predict body site in new studies well (0.92–0.94), but it has only three sites and is mostly stool, so it is a much easier test than PRIME. The Compendium is gut only, so there the target is world region.

## Human Microbiome Compendium

### Design

Since there is no body site, the target is the UN world region (7 classes, chance 0.143), with the BioProject as the group, the same structure as the PRIME test. M0 and M2 use the same architecture as round 5, with 5 paired seeds. M2's decoder still receives the project, and country and region appear as fingerprints and as targets. Three things differ from PRIME:

- **Folds:** with 326 projects I held out 10 folds by project, not one project at a time. No project is in train and test together.
- **Scoring:** at most 200 samples per project (37,492 samples, 275 projects). Pre-training used all 93,612 filtered samples, without region labels.
- **Filters:** those stated in the paper's preprint, plus stool-only projects, which is my choice.

### Results

| Representation | LOPO region | Macro-F1 | Gap | Study control |
|---|---|---|---|---|
| Raw genus | 0.245 ± 0.001 | 0.263 | 0.170 | 0.774 |
| M0 (plain) | 0.251 ± 0.009 | 0.270 | 0.142 | 0.565 |
| M2 | 0.230 ± 0.004 | 0.246 | 0.116 | 0.507 |

- **The evaluation does not leak.** With the regions reassigned between projects, LOPO falls to 0.141–0.142.
- **Region in a new project is predicted weakly.** Most of the score is the largest class: Europe and Northern America has recall 0.99, while Australia/New Zealand, Northern Africa and Western Asia, and Latin America are at or near 0.
- **M2 is worse than raw genus and M0 on LOPO and macro-F1 in all 5 seeds.** Its smaller gap comes from the mixed score falling (−0.069 against raw genus), not from LOPO rising.
- **Most of the fall in study control comes from compressing to 32 dimensions.** Of the −0.267 of M2 against raw genus, −0.209 is already there in the plain autoencoder, and the conditioned decoder adds −0.058.

On PRIME, M2 also lowered the fingerprint without raising LOPO, but its LOPO loss was not significant (−0.003, p = 0.22) and macro-F1 rose 0.016. I would compare only that direction, because the two tests have different targets and fold schemes.

My explanation, which this test does not isolate: region is almost a property of the project (265 of 275 projects have one region), and M2's decoder receives the project, so removing project information may also remove region. That would make this an unfavourable test for M2, and it says nothing direct about body site. The same confound means a correct region in a new project can reflect biology or regional protocol.

When I reran M0 and M2 later with the same seeds, their scores moved, probably because of tiny rounding differences in the input: M2 − raw genus became −0.010 instead of −0.015, still worse in all 5 seeds. The direction holds, but the size is less certain than the table suggests.

## curatedMetagenomicData

### Design

It comes as R objects, but I read the files in Python (the `rdata` package), so no R was installed: 22,584 samples, 93 studies, 555 genera, shotgun (MetaPhlAn3) reprocessed uniformly. The test is the same as PRIME in round 5: body site, one study held out at a time, raw genus, M0 and M2, 5 paired seeds. What differs:

- **Few sites:** only stool (86 studies), oral cavity (9) and skin (6) have ≥ 5 studies, so there are 3 classes (chance 0.333). 94% of the scored samples are stool.
- **Input:** relative abundance in percent, not counts.
- **Scoring:** 22,387 samples from 93 studies; 89 studies held out (≥ 25 samples).

### Results

| Representation | LOPO body site | Macro-F1 | Gap | Study control |
|---|---|---|---|---|
| Raw genus | 0.939 ± 0.001 | 0.959 | 0.033 | 0.591 |
| M0 (plain) | 0.922 ± 0.007 | 0.951 | 0.043 | 0.494 |
| M2 | 0.920 ± 0.010 | 0.949 | 0.042 | 0.487 |

Recall in new studies (raw genus / M0 / M2): stool 0.999 in all three; oral cavity 0.905 / 0.893 / 0.902; skin 0.912 / 0.875 / 0.858.

- **The evaluation does not leak.** With body sites reassigned between studies, LOPO falls to 0.332–0.333.
- **Neither autoencoder beats raw genus.** M2 is −0.019 on LOPO (all 5 seeds), mostly from skin.
- **Almost all of the fall in study control comes from compressing to 32 dimensions.** Of M2's −0.104 against raw genus, −0.097 is already there in M0, and the conditioned decoder adds only −0.007 (−0.031 on PRIME, −0.058 on the Compendium).

This is closer to the body-site question than the Compendium, but with three very different sites and mostly stool it cannot show whether the model separates harder sites like urogenital, nasal or lower airway, which PRIME has.

## Across the databases

I would compare only directions, since targets, classes and folds differ. In all three databases M2 has the lowest study fingerprint and does not raise prediction in new projects over raw genus: −0.003 on PRIME (not significant), −0.015 on the Compendium and −0.019 on curatedMetagenomicData.

## The comparison table

Two things in the table to flag:

- **Unassigned reads:** the Compendium's pooled share is not lower than PRIME's (9.6% vs 3.0% with no phylum), although its median project is about as clean (0.02% vs 0.05%). If "the other database has fewer unassigned" meant the students' database, this does not contradict it.
- **No-phylum filter:** the same rule removes 30,058 samples on v1.1.2, against 943 in the preprint. I have not confirmed why. The preprint describes an earlier release, and I could not read the Methods of the Cell version.

## Questions for the meeting

(a) curatedMetagenomicData has only three body sites with enough studies. Is it worth looking for another body-site database, or is PRIME enough for that question?

(b) Could you send the students' presentation on their database, so I can add it to the comparison?

Best,
Vinícius
