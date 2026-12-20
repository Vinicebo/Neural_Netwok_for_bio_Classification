# HMC instrument audit

- Samples in the analysed set: 140,272
- Projects: 408
- Instrument missing or unspecified: 5,261 (3.75%)
- Instrument field complete for 96.25% of samples

## Counts by instrument_family

| instrument_family | samples | projects | regions | share_samples |
|---|---|---|---|---|
| MiSeq | 108989 | 341 | 8 | 0.777 |
| HiSeq | 15023 | 39 | 6 | 0.1071 |
| 454 | 8786 | 12 | 2 | 0.0626 |
| Unspecified | 5261 | 11 | 3 | 0.0375 |
| NextSeq | 1082 | 6 | 1 | 0.0077 |
| NovaSeq | 693 | 7 | 2 | 0.0049 |
| iSeq | 438 | 2 | 1 | 0.0031 |

## Counts by instrument_model

| instrument_model | samples | projects | regions | share_samples |
|---|---|---|---|---|
| Illumina MiSeq | 108989 | 341 | 8 | 0.777 |
| Illumina HiSeq 2500 | 8833 | 27 | 4 | 0.063 |
| 454 GS | 8786 | 12 | 2 | 0.0626 |
| Unspecified | 5261 | 11 | 3 | 0.0375 |
| Illumina HiSeq 4000 | 2643 | 3 | 4 | 0.0188 |
| Illumina HiSeq 2000 | 2153 | 8 | 3 | 0.0153 |
| NextSeq 500 | 820 | 5 | 1 | 0.0058 |
| Illumina HiSeq 1500 | 793 | 1 | 1 | 0.0057 |
| Illumina NovaSeq 6000 | 693 | 7 | 2 | 0.0049 |
| Illumina HiSeq 3000 | 601 | 1 | 1 | 0.0043 |
| Illumina MiniSeq | 438 | 2 | 1 | 0.0031 |
| NextSeq 550 | 262 | 1 | 1 | 0.0019 |

## Projects and instruments

- Projects with a single instrument family: 398 of 408
- Projects mixing instrument families: 10

## Instrument family x region (samples)

| instrument_family | Australia/New Zealand | Central and Southern Asia | Eastern and South-Eastern Asia | Europe and Northern America | Latin America and the Caribbean | Northern Africa and Western Asia | Oceania | Sub-Saharan Africa |
|---|---|---|---|---|---|---|---|---|
| 454 | 0 | 0 | 642 | 8144 | 0 | 0 | 0 | 0 |
| HiSeq | 1 | 2027 | 3900 | 6821 | 1 | 0 | 0 | 2273 |
| MiSeq | 3915 | 3575 | 13326 | 82133 | 1106 | 1557 | 4 | 3373 |
| NextSeq | 0 | 0 | 0 | 1082 | 0 | 0 | 0 | 0 |
| NovaSeq | 0 | 0 | 593 | 100 | 0 | 0 | 0 | 0 |
| Unspecified | 0 | 0 | 0 | 4846 | 108 | 0 | 0 | 307 |
| iSeq | 0 | 0 | 0 | 438 | 0 | 0 | 0 | 0 |

## How much each factor tells about region

| factor | levels | majority_region_accuracy | majority_region_balanced_accuracy | U(region|factor) | I_bits | perm_p |
|---|---|---|---|---|---|---|
| project | 408 | 0.984 | 0.834 | 0.955 | 1.302 | 0.000999000999000999 |
| instrument_family | 7 | 0.742 | 0.129 | 0.07 | 0.096 | 0.000999000999000999 |
| instrument_model | 12 | 0.755 | 0.144 | 0.106 | 0.145 | 0.000999000999000999 |

U = I(F;R)/H(R): 0 = no information about region, 1 = determines region.
U(instrument family | project) = 0.966 (1 = instrument is fully nested in project).
