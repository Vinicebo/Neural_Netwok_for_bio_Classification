# Reunião com a Prof. Gail Rosen, 03/11

Resumo do tl;dv, colado como veio: https://tldv.io/app/meetings/6aea08ba2e6517001302d41f

## 1. Action items

* Student to run the autoencoder length experiments on Human Microbiome Compendium to compare trends. [13:59]
* Student to test balanced accuracy, macro and micro F1, precision, and recall on the models. [21:47]
* Student to explore feature selection techniques for removing noisy, uninformative features. [27:50]
* Student to try masking in the autoencoder to improve generalization. [31:59]
* Student to research why extreme samples are removed and how to apply it. [24:31]
* Student to review the Excel table before the next meeting. [19:18]
* Professor to check the regional results reported in the original paper. [02:06]

## 2. Model performance and dataset bias

* Raw accuracy of 14% is barely above chance across seven continents. [01:38]
* Prime database has 265 of 270 samples from one region, likely skewing results. [01:45]
* Prime is about 65% American gut samples, with the rest scattered worldwide. [03:36]
* Diet-driven regional similarities may make regions harder for the model to distinguish. [02:53]

## 3. Autoencoder performance

* Accuracy declined after the 16-length vector, contrary to expectations that longer representations help. [11:53]
* Increasing the autoencoder from 32 to 64 barely reduced the project fingerprint. [12:07]
* Human Microbiome Compendium showed about 26% fingerprint reduction after the autoencoder. [05:35]
* Extreme low-quality Prime samples may hinder the autoencoder from learning subtle patterns. [14:55]
* The autoencoder may not suit this data, since it rebuilds samples without learning anything new. [31:05]

## 4. Feature selection

* Genus-level data likely has too many features, which may benefit from feature reduction. [06:27]
* An abundance cutoff, such as removing taxa below 0.01%, could remove likely noise. [27:33]
* Feature selection must reduce the project fingerprint while also improving accuracy, which is challenging. [07:47]

## 5. Other notes

* Curated metagenomic data is mostly gut samples and its near-perfect test result suggests overfitting. [17:33]
* SC Deformer uses abundance ordering and masking, which may be applicable to the autoencoder. [23:12]
* Student starts an internship next Monday, possibly requiring a meeting time change for the 17th. [33:21]

## Onde está a resposta

- **Resultados:** no README, seções "Autoencoder latent size on the Compendium", "Per-class metrics…", "Audit phase 1" e "Round 7".
- **Avaliação:** "Assessment: what changed since the 03/11 meeting (24/11)".
- **Material da reunião de 24/11:** `email_after_03nov_gmail.html`, `roteiro_reuniao_after_03nov.md` e `apresentacao_reuniao/`.
