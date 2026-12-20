# Reunião com a Prof. Gail Rosen, 24/11

Resumo do tl;dv, colado como veio: https://tldv.io/app/meetings/6b05edbfd2fbcc5b899afcae

Algumas linhas não batem com o código: a divisão "39 de 93", o "M0 variacional" e o "latente menor baixa o acerto". As correções estão no README, seção "Assessment: what changed since the 24/11 meeting".

A professora mandou o artigo do DEBIAS-M (Austin et al., Nat Microbiol 2025) para ver se dá para usar na pesquisa.

## 1. Action items

* Gail to send K-fold cross-validation resources to the student. [10:28]
* Student to study scikit-learn cross-validation and metrics resources before the next meeting. [43:06]
* Student to rerun the first column with a simple k-fold split and share results. [39:39]
* Student to test leave-one-out design and compare its runtime with the current model. [40:12]
* Student to include experiment runtimes in the project report. [42:38]
* Gail to send the batch-effect publication to the student. [25:43]
* Student to search for articles on alternative batch-effect methods. [45:06]

## 2. Data splitting and validation setup

* Current setup trains on about 42% of projects (39 of 93 studies), testing on the rest. [06:57]
* Current setup uses a single random split, not 5-fold cross-validation. [09:52]
* Splitting by project keeps unseen projects in the test set, avoiding data leakage. [06:36]
* Stratified k-fold is recommended to handle the strong class imbalance in the data. [19:04]
* Hold-out parameter tuning is postponed because the dataset is small. [35:20]
* Test whether the classifier maps samples to their source project rather than region or body site. [40:42]

## 3. Accuracy metrics and study control

* First-column accuracy measures region classification for Compendium and body site classification for Prime. [02:58]
* Study control measures how each study affects predictions, indicating potentially poor data quality. [03:57]
* Study control calculation method remains unclear, and the equation was not shared during the meeting. [05:11]
* Balanced accuracy weights all classes equally and is recommended for imbalanced datasets. [20:54]

## 4. Autoencoder model

* M0 is an unsupervised variational autoencoder, while M2 is semi-supervised. [33:48]
* Reducing M2 latent size from 32 to 8 removes much of the study fingerprint. [31:38]
* Smaller latent size lowers accuracy, currently around 60–70% on good days. [33:05]
* Unclear whether the autoencoder fits parameters to training data. [13:29]

## 5. Class imbalance and dataset bias

* Microbiome datasets are heavily imbalanced due to research focus on gut and pathogen organisms. [23:11]
* Prime dataset shows large standard deviation, and handling this imbalance remains unresolved. [21:58]

## 6. Batch-effect methods

* Student found a Columbia University batch-effect paper that is likely more relevant. [29:02]
* Team should evaluate whether batch-effect correction improves human Compendium region accuracy. [24:46]

## 7. Scheduling

* Next meeting scheduled in two weeks at 2 o'clock. [44:25]

## Depois da reunião (28/11)

- **Avaliação e testes propostos:** no README, seção "Assessment: what changed since the 24/11 meeting". Cola da próxima reunião: `roteiro_reuniao_after_24nov.md`.
- **DEBIAS-M:** instalado num ambiente separado, `C:\Users\vinic\venvs\debiasm`, porque o pacote rebaixaria o numpy do ambiente principal da 2.2.1 para a 1.26.4. O teste ainda não foi rodado, a pedido do aluno.
- **Projeto:** movido para fora do OneDrive, para `C:\Users\vinic\GitHub\Neural_Netwok_for_bio_Classification`.
