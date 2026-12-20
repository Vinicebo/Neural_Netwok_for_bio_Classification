# HMC instrument audit

- Samples in the analysed set: 37,378
- Projects: 263
- Instrument missing or unspecified: 660 (1.77%)
- Instrument field complete for 98.23% of samples

## Counts by instrument_family

| instrument_family | samples | projects | regions | share_samples |
|---|---|---|---|---|
| MiSeq | 31721 | 227 | 7 | 0.8487 |
| HiSeq | 2718 | 20 | 4 | 0.0727 |
| 454 | 737 | 5 | 1 | 0.0197 |
| Unspecified | 660 | 5 | 3 | 0.0177 |
| NextSeq | 659 | 4 | 1 | 0.0176 |
| NovaSeq | 537 | 5 | 2 | 0.0144 |
| iSeq | 346 | 2 | 1 | 0.0093 |

## Counts by instrument_model

| instrument_model | samples | projects | regions | share_samples |
|---|---|---|---|---|
| Illumina MiSeq | 31721 | 227 | 7 | 0.8487 |
| Illumina HiSeq 2500 | 1424 | 12 | 4 | 0.0381 |
| Illumina HiSeq 2000 | 860 | 6 | 3 | 0.023 |
| 454 GS | 737 | 5 | 1 | 0.0197 |
| Unspecified | 660 | 5 | 3 | 0.0177 |
| Illumina NovaSeq 6000 | 537 | 5 | 2 | 0.0144 |
| NextSeq 500 | 459 | 3 | 1 | 0.0123 |
| Illumina MiniSeq | 346 | 2 | 1 | 0.0093 |
| Illumina HiSeq 4000 | 234 | 2 | 2 | 0.0063 |
| Illumina HiSeq 3000 | 200 | 1 | 1 | 0.0054 |
| NextSeq 550 | 200 | 1 | 1 | 0.0054 |

## Projects and instruments

- Projects with a single instrument family: 258 of 263
- Projects mixing instrument families: 5

## Instrument family x region (samples)

| instrument_family | Australia/New Zealand | Central and Southern Asia | Eastern and South-Eastern Asia | Europe and Northern America | Latin America and the Caribbean | Northern Africa and Western Asia | Sub-Saharan Africa |
|---|---|---|---|---|---|---|---|
| 454 | 0 | 0 | 0 | 737 | 0 | 0 | 0 |
| HiSeq | 0 | 493 | 635 | 1548 | 0 | 0 | 42 |
| MiSeq | 1194 | 1121 | 4888 | 21006 | 716 | 833 | 1963 |
| NextSeq | 0 | 0 | 0 | 659 | 0 | 0 | 0 |
| NovaSeq | 0 | 0 | 437 | 100 | 0 | 0 | 0 |
| Unspecified | 0 | 0 | 0 | 462 | 8 | 0 | 190 |
| iSeq | 0 | 0 | 0 | 346 | 0 | 0 | 0 |

## How much each factor tells about region

| factor | levels | majority_region_accuracy | majority_region_balanced_accuracy | U(region|factor) | I_bits | perm_p |
|---|---|---|---|---|---|---|
| project | 263 | 0.992 | 0.978 | 0.983 | 1.614 | 0.000999000999000999 |
| instrument_family | 7 | 0.674 | 0.153 | 0.055 | 0.09 | 0.000999000999000999 |
| instrument_model | 11 | 0.679 | 0.157 | 0.065 | 0.106 | 0.000999000999000999 |

U = I(F;R)/H(R): 0 = no information about region, 1 = determines region.
U(instrument family | project) = 0.984 (1 = instrument is fully nested in project).
