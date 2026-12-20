# Roteiro de estudos de machine learning para a pesquisa

Criado em 29/11/2026. Base: as três páginas do scikit-learn (validação cruzada, aprendizado
supervisionado e não supervisionado), mais o que elas não cobrem: correção de batch, adaptação de
domínio, dados composicionais e estatística de comparação.

**Como usar.** Seis semanas, uma frente por semana. Cada item tem uma caixa para marcar e, logo
abaixo, **Onde:** com o link exato da seção para estudar. Todo item termina em algo seu (uma nota
curta, uma frase em inglês ou uma pergunta respondida), não só em leitura. A reunião com a Prof.
Rosen é por volta de 08/12, na semana 2.

**Regra dos experimentos.** Itens marcados com `[CPU]` rodam código e só começam depois que você
aprovar e depois que o DEBIAS-M terminar (a máquina tem pouca RAM livre). Os outros são só estudo.

**Aviso sobre as fontes.** Os links foram conferidos em 29/11/2026 (todos abriram, exceto o artigo do
ComBat, cujo site bloqueia acesso automático). Os resumos de artigos vêm de buscas lidas em trechos:
leia o texto original antes de citar um número ou uma conclusão.

---

## Semana 1 (30/11 a 06/12): avaliação sem vazamento

Objetivo: saber dizer exatamente o que o seu LOPO garante e o que não garante.

- [ ] Validação cruzada com grupos: `GroupKFold`, `StratifiedGroupKFold`, `LeaveOneGroupOut`,
  `LeavePGroupsOut`, `GroupShuffleSplit`.
  **Onde:** [Cross-validation iterators for grouped data](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data)
  (subseções [Group k-fold](https://scikit-learn.org/stable/modules/cross_validation.html#group-k-fold),
  [StratifiedGroupKFold](https://scikit-learn.org/stable/modules/cross_validation.html#stratifiedgroupkfold),
  [Leave One Group Out](https://scikit-learn.org/stable/modules/cross_validation.html#leave-one-group-out),
  [Leave P Groups Out](https://scikit-learn.org/stable/modules/cross_validation.html#leave-p-groups-out),
  [Group Shuffle Split](https://scikit-learn.org/stable/modules/cross_validation.html#group-shuffle-split)).
- [ ] Vazamento de dados no pré-processamento, e por que o `Pipeline` evita isso.
  **Onde:** [Common pitfalls: data leakage](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage)
  e [Pipeline: chaining estimators](https://scikit-learn.org/stable/modules/compose.html#pipeline-chaining-estimators).
- [ ] Validação cruzada aninhada (nested) e por que ela importa para o `optuna_m2.py`.
  **Onde:** [Cross validation and model selection](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-and-model-selection)
  e o exemplo [Nested versus non-nested cross-validation](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html).
- [ ] Teste de permutação, usando o parâmetro `groups`.
  **Onde:** [Permutation test score](https://scikit-learn.org/stable/modules/cross_validation.html#permutation-test-score).
- [ ] Predições agrupadas (pooled) contra média por fold.
  **Onde:** [Obtaining predictions by cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html#obtaining-predictions-by-cross-validation)
  (leia o aviso sobre `cross_val_predict`).
- [ ] Métricas: balanced accuracy, macro-F1, matriz de confusão, recall por classe.
  **Onde:** [Balanced accuracy score](https://scikit-learn.org/stable/modules/model_evaluation.html#balanced-accuracy-score),
  [Precision, recall and F-measures](https://scikit-learn.org/stable/modules/model_evaluation.html#precision-recall-and-f-measures),
  [Confusion matrix](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix).
- [ ] Reler o código do projeto com essas ideias e anotar: o que é pooled e o que é por estudo?
  **Onde:** [validate.py](validate.py) (`lopo`, `mixed_cv_baseline`, `project_control`).
- [ ] Motivação: leave-one-study-out como o desenho mais próximo do uso real, e falso positivo ao
  transferir modelos entre datasets.
  **Onde:** [SIAMCAT, Genome Biology](https://link.springer.com/doi/10.1186/s13059-021-02306-1).
- [ ] **Entrega:** nota de uma página, "o que o LOPO garante", incluindo a decisão transdutiva do
  autoencoder. Escrever também uma frase em inglês para dizer na reunião.

## Semana 2 (07/12 a 13/12): dados composicionais e normalização

Objetivo: defender por que você usa contagens brutas.

- [ ] Por que dados de microbioma são composicionais.
  **Onde:** Gloor et al., 2017, [Microbiome Datasets Are Compositional: And This Is Not Optional](https://doi.org/10.3389/fmicb.2017.02224).
- [ ] CLR, ALR, ILR e o problema dos zeros, com um benchmark favorável ao CLR.
  **Onde:** [PMC7141889](https://pmc.ncbi.nlm.nih.gov/articles/PMC7141889).
- [ ] A posição contrária: proporções simples empatam ou vencem as transformações composicionais em
  random forest, em 65 variáveis de 4 datasets 16S.
  **Onde:** Yerke et al., 2024, [Proportion-based normalizations outperform compositional data transformations in machine learning applications](https://pmc.ncbi.nlm.nih.gov/articles/PMC10913632/).
- [ ] Panorama do pré-processamento em ML de microbioma humano (95 estudos revisados).
  **Onde:** Ibrahimi et al., 2023, [Overview of data preprocessing for machine learning applications in human microbiome research](https://pmc.ncbi.nlm.nih.gov/articles/PMC10588656/).
- [ ] Comparar com os seus resultados: na triagem, o CLR foi pior (LOPO −0,0189).
  **Onde:** `outputs/phase1/screen.csv`, linha `clr`. Conferir o CSV antes de escrever.
- [ ] **Entrega:** parágrafo em inglês: "why raw counts, and what CLR did on our data".
- [ ] Reunião de 08/12: levar o roteiro desta semana e a nota da semana 1.

## Semana 3 (14/12 a 20/12): representação (PCA, NMF e o autoencoder)

Objetivo: entender o que o latente do autoencoder captura e se uma projeção linear já basta.

- [ ] PCA, SVD truncada, NMF, ICA e análise fatorial.
  **Onde:** [PCA](https://scikit-learn.org/stable/modules/decomposition.html#principal-component-analysis-pca)
  (e [PCA using randomized SVD](https://scikit-learn.org/stable/modules/decomposition.html#pca-using-randomized-svd), que o script usa),
  [Truncated SVD](https://scikit-learn.org/stable/modules/decomposition.html#truncated-singular-value-decomposition-and-latent-semantic-analysis),
  [NMF](https://scikit-learn.org/stable/modules/decomposition.html#non-negative-matrix-factorization-nmf-or-nnmf),
  [ICA](https://scikit-learn.org/stable/modules/decomposition.html#independent-component-analysis-ica),
  [Factor Analysis](https://scikit-learn.org/stable/modules/decomposition.html#factor-analysis).
- [ ] Autoencoders, a relação entre autoencoder linear e PCA, e o papel do gargalo.
  **Onde:** Goodfellow, Bengio e Courville, *Deep Learning*, [capítulo 14, Autoencoders](https://www.deeplearningbook.org/contents/autoencoders.html).
- [ ] Clusters e índice de Rand, para medir se clusters seguem o estudo ou o sítio.
  **Onde:** [K-means](https://scikit-learn.org/stable/modules/clustering.html#k-means),
  [Gaussian mixture models](https://scikit-learn.org/stable/modules/mixture.html),
  [Rand index](https://scikit-learn.org/stable/modules/clustering.html#rand-index).
- [ ] `[CPU]` Controle PCA(32) e NMF(32) no lugar do autoencoder (LOPO e controle de estudo juntos,
  5 seeds pareadas, critérios fixados antes). **Aprovado em 29/11 como o primeiro teste depois que o
  DEBIAS-M terminar.** Ordem: (1) smoke test e rerodar M0 na seed 0; (2) P0, PCA transdutivo;
  (3) P1, PCA só no treino; (4) N0, NMF, medindo o tempo de uma seed antes das outras; P2 só se
  pedido. Conferir a RAM livre antes de começar. Script pronto (29/11, ainda não rodado):
  `experiments/linear_controls.py`; ele se recusa a rodar enquanto o DEBIAS-M estiver ativo ou com
  menos de 5 GB livres.
  **Onde:** [experiments/linear_controls.py](experiments/linear_controls.py) (a docstring tem os
  comandos).
- [ ] **Entrega:** tabela com M0, M2, P0, P1 e N0, LOPO e controle de estudo lado a lado.

## Semana 4 (21/12 a 27/12): correção de batch, métodos clássicos

Objetivo: conhecer os métodos estatísticos que o seu autoencoder precisa vencer. Detalhes na seção
"Correção de batch" abaixo.

- [ ] ComBat (ajuste bayesiano empírico de posição e escala por lote).
  **Onde:** Johnson, Li e Rabinovic, 2007, [Adjusting batch effects in microarray expression data using empirical Bayes methods](https://doi.org/10.1093/biostatistics/kxj037)
  (o site pode bloquear acesso automático; abra no navegador).
- [ ] limma `removeBatchEffect` e BMC (centragem pela média do lote).
  **Onde:** [documentação do removeBatchEffect](https://rdrr.io/bioc/limma/man/removeBatchEffect.html)
  e o benchmark da [Scientific Reports 2024](https://www.nature.com/articles/s41598-024-57670-2.pdf).
- [ ] MMUPHin: ComBat estendido para perfis com muitos zeros; suposição zero-inflated Gaussian.
  **Onde:** Ma et al., 2022, [Genome Biology](https://doi.org/10.1186/s13059-022-02753-4)
  ([versão PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC9531436/)).
- [ ] ConQuR: regressão quantílica condicional em duas partes (zeros e abundância).
  **Onde:** [PMC9477887](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9477887/).
- [ ] Comparação recente entre ConQuR, MMUPHin e ComBat (sem vencedor geral).
  **Onde:** [Frontiers in Microbiology 2025](https://www.frontiersin.org/journals/microbiology/articles/10.3389/fmicb.2025.1484183/pdf).
- [ ] Percentile normalization: entender por que ela depende de amostras controle em cada estudo, e
  se isso se aplica ou não ao body site.
  **Onde:** Gibbons et al., [PMC5940237](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5940237/).
- [ ] O contraponto: combinar datasets sem correção melhorou a generalização, e o ComBat piorou.
  **Onde:** [dissertação da TU Delft](https://repository.tudelft.nl/file/File_d96207f4-b646-43a9-aa9b-221ab7c262a5).
- [ ] Para cada método, responder as quatro perguntas da seção "Correção de batch" abaixo.
- [ ] **Entrega:** tabela própria "método, suposição, precisa do rótulo de lote?, serve para body
  site?".

## Semana 5 (28/12 a 03/01): correção de batch aprendida e generalização de domínio

- [ ] DEBIAS-M: ler o artigo e o código, e relacionar com o que você rodou em
  `debiasm_compendium.py` quando o job terminar.
  **Onde:** [artigo, PMC10888995](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10888995/) e
  [código no GitHub](https://github.com/korem-lab/DEBIAS-M).
- [ ] Domain generalization e o benchmark DomainBed: por que ERM é difícil de bater e por que a
  seleção de modelo faz parte do método.
  **Onde:** Gulrajani e Lopez-Paz, [In Search of Lost Domain Generalization](https://arxiv.org/abs/2007.01434).
- [ ] DANN (treino adversarial com gradient reversal), e relacionar com o seu M1.
  **Onde:** Ganin et al., 2016, [Domain-Adversarial Training of Neural Networks](https://jmlr.org/papers/v17/15-239.html).
- [ ] CORAL, GroupDRO e IRM.
  **Onde:** [Deep CORAL](https://arxiv.org/abs/1607.01719),
  [GroupDRO (Sagawa et al.)](https://arxiv.org/abs/1911.08731),
  [Invariant Risk Minimization](https://arxiv.org/abs/1907.02893).
- [ ] GDmicro: rede de adaptação profunda mais GCN, semi-supervisionado.
  **Onde:** [PMC10749762](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10749762/).
- [ ] Autoencoder mascarado auto-supervisionado em metagenomas intestinais, que conversa com o
  `paper_methods.py`.
  **Onde:** Zahavi, Levine e Segal, [ICML 2025](https://icml.cc/virtual/2025/51244).
- [ ] Adaptação de domínio para dados biológicos pequenos.
  **Onde:** Orouji et al., 2024, *Science Advances*, [PMC11661433](https://pmc.ncbi.nlm.nih.gov/articles/11661433).
- [ ] Semi-supervisionado no sklearn (self-training), para ligar com a fase 1 do projeto.
  **Onde:** [Semi-supervised learning](https://scikit-learn.org/stable/modules/semi_supervised.html).
- [ ] **Entrega:** uma página, "o que o M1 e o M2 já testam e o que falta testar".

## Semana 6 (04/01 a 10/01): modelos, diagnóstico e estatística

- [ ] Modelos lineares regularizados.
  **Onde:** [Logistic regression](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression)
  e [Ridge classification](https://scikit-learn.org/stable/modules/linear_model.html#classification).
- [ ] Boosting e random forest (o seu classificador).
  **Onde:** [Histogram-based gradient boosting](https://scikit-learn.org/stable/modules/ensemble.html#histogram-based-gradient-boosting)
  e [Random forests](https://scikit-learn.org/stable/modules/ensemble.html#random-forests).
- [ ] Naive Bayes para contagens.
  **Onde:** [Multinomial NB](https://scikit-learn.org/stable/modules/naive_bayes.html#multinomial-naive-bayes)
  e [Complement NB](https://scikit-learn.org/stable/modules/naive_bayes.html#complement-naive-bayes).
- [ ] PLS (base do PLS-DA).
  **Onde:** [Cross decomposition](https://scikit-learn.org/stable/modules/cross_decomposition.html).
- [ ] Calibração de probabilidades.
  **Onde:** [Probability calibration](https://scikit-learn.org/stable/modules/calibration.html).
- [ ] Importância por permutação (conversa com a importância de táxons e de estudo do projeto).
  **Onde:** [Permutation feature importance](https://scikit-learn.org/stable/modules/permutation_importance.html).
- [ ] Comparação estatística de modelos (testes pareados entre configurações).
  **Onde:** exemplo [Statistical comparison of models using grid search](https://scikit-learn.org/stable/auto_examples/model_selection/plot_grid_search_stats.html)
  e [Robustness of cross-validation results](https://scikit-learn.org/stable/common_pitfalls.html#robustness-of-cross-validation-results).
- [ ] Leitura de base: validação, regularização, viés e variância.
  **Onde:** [An Introduction to Statistical Learning](https://www.statlearning.com/) (gratuito;
  capítulos de reamostragem e de regularização) e
  [The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/) (gratuito).
- [ ] **Entrega:** revisão geral. Escolher os 3 testes seguintes com critério de sucesso fixado antes.

---

## Correção de batch: o que estudar e comparar

Contexto do seu problema: o objetivo é baixar o controle de estudo sem baixar o LOPO. Estudo e sítio
são confundidos (57 de 87 estudos amostram um só sítio), então remover sinal de estudo costuma custar
sinal de sítio.

**Quatro perguntas para cada método**
1. Ele precisa do rótulo de lote (estudo) no conjunto de teste? No LOPO, o estudo retido é um lote
   novo.
2. Ele usa o rótulo do desfecho (sítio) para corrigir? Se sim, há risco de vazamento ou de
   sobreajuste.
3. Que suposição faz sobre os dados (gaussiana, zeros, contagens)?
4. Existe resultado dele em desfecho de classes múltiplas, e não só caso-controle?

| Método | Ideia | Limite ou cuidado | No projeto | Onde estudar |
|---|---|---|---|---|
| ComBat, limma, BMC | Ajusta posição e escala por lote (origem em expressão gênica) | Precisa do lote; ajusta poucos momentos | Não testado | [ComBat](https://doi.org/10.1093/biostatistics/kxj037), [limma](https://rdrr.io/bioc/limma/man/removeBatchEffect.html) |
| MMUPHin | ComBat estendido para microbioma | Supõe zero-inflated Gaussian, adequado a certas transformações de abundância relativa | Não testado | [Genome Biology 2022](https://doi.org/10.1186/s13059-022-02753-4) |
| ConQuR | Regressão quantílica condicional em duas partes (zeros e abundância) | Precisa do lote conhecido; um lote de referência ruim pode distorcer | Não testado | [PMC9477887](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9477887/) |
| DEBIAS-M | Aprende fatores de correção por micróbio e por lote, junto com a predição, avaliado em leave-one-study-out | Desenhado para fenótipos caso-controle; confira o uso em sítio corporal | Testado no Compendium e no PRIME (proxy de 10 folds): tira sinal de estudo mas perde acerto, reprova nos dois | [PMC10888995](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10888995/), [GitHub](https://github.com/korem-lab/DEBIAS-M) |
| Percentile normalization | Normaliza pela distribuição dos controles de cada estudo | Minha inferência, a confirmar: depende de amostras controle por estudo, que o body site não tem | Não testado | [PMC5940237](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5940237/) |
| DANN, CORAL, GroupDRO, IRM | Métodos de generalização de domínio | No benchmark DomainBed, nenhum superou ERM por mais de um ponto sob condições iguais | M1 é um adversário tipo DANN | [DomainBed](https://arxiv.org/abs/2007.01434), [DANN](https://jmlr.org/papers/v17/15-239.html) |
| GDmicro | Rede de adaptação profunda mais GCN, semi-supervisionado | AUC caiu de 0,803 para 0,609 entre datasets | Não testado | [PMC10749762](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10749762/) |
| Autoencoder mascarado auto-supervisionado | Pré-treino em dezenas de milhares de metagenomas | Em metagenoma intestinal; aqui só 16S | Parcial em `paper_methods.py` | [ICML 2025](https://icml.cc/virtual/2025/51244) |

**Evidências que se contradizem, e que vale levar para o texto**
- Um estudo na *Scientific Reports* de 2024 relata que BMC e limma superam outras abordagens
  ([artigo](https://www.nature.com/articles/s41598-024-57670-2.pdf)).
- Uma dissertação da TU Delft relata que combinar datasets sem correção melhorou a generalização e
  que o ComBat antes do treino piorou os classificadores
  ([tese](https://repository.tudelft.nl/file/File_d96207f4-b646-43a9-aa9b-221ab7c262a5)).
- Um estudo de 2025 comparou ConQuR, MMUPHin e ComBat e não achou vencedor geral: depende da
  métrica de distância e do dataset
  ([Frontiers in Microbiology](https://www.frontiersin.org/journals/microbiology/articles/10.3389/fmicb.2025.1484183/pdf)).
- Conclusão provisória: correção de batch não é garantia, e o resultado precisa ser medido com LOPO
  e controle de estudo juntos.

**Lacunas desta pesquisa.** Não achei benchmark que inclua ComBat-seq nem percentile normalization.
Também não pesquisei DANN aplicado diretamente a microbioma. Se algum desses importar, é o próximo
passo.

## Frase para a reunião (em inglês)

"Before testing new correction methods, I am adding linear controls (PCA and NMF at the same 32
dimensions) and reading the classical batch-correction methods (ComBat, MMUPHin, ConQuR), so that we
can say what the autoencoder adds beyond them."
