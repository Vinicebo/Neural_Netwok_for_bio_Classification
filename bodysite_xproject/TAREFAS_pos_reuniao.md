# Tarefas pós-reunião (professora Gail Rosen) — próxima rodada

Contexto: na reunião a professora validou a abordagem de permutation importance (melhor que
MDI) e levantou a hipótese de que Firmicutes / Proteobacteria / Patescibacteria aparecem no
topo do classificador de ESTUDO por **viés técnico de amplificação**, não por biologia. Ela
também apontou o confundimento óbvio: alguns estudos só coletam um body site, então
"identificar o estudo" e "identificar o body site" se misturam. As tarefas abaixo saem
diretamente dessa conversa.

Estado atual: PRIME, nível de **filo**, contagem crua, esquema de 6 classes de body site,
LOPO honesto 0.523 (3.14× acaso), controle de estudo 0.733, feature importance já rodada
(`experiments/study_feature_importance.py`).

Não alterar `validate.py`. Scripts novos em `experiments/`.

---

## Tarefa 1 — Tabela de abundância por estudo, com key de body sites

**Objetivo:** responder à pergunta dela: "qual é a média de Firmicutes por estudo, e quantos
body sites diferentes esse estudo tem?" A hipótese a testar é que estudos com **um único body
site** são os que puxam os extremos de abundância, o que explicaria por que esses filos
identificam o estudo tão bem.

**Script novo: `experiments/study_taxon_profile.py`**

1. Carregar os dados via `load_dataset(config)` (mesmo caminho de sempre, PRIME + filo +
   contagem crua). Aplicar o mesmo filtro de elegibilidade de `main.py`
   (`audit_design` → `meta.site_std.isin(eligible)`) para a tabela ficar comparável com o
   resto dos resultados.
2. Converter para abundância relativa por amostra (contagem / soma da linha), **só para esta
   análise** (a tabela é descritiva; não mudar o `normalization` do pipeline).
3. Agrupar por `project` (BioProject real) e calcular, para cada estudo:
   - `n_samples`
   - `n_body_sites` — número de body sites **únicos** (`site_std`) naquele estudo. **Esta é a
     "key" que ela pediu.**
   - `body_sites` — lista dos body sites presentes, separada por `|`, para leitura humana.
   - Para cada um dos três filos de interesse (`d__Bacteria;p__Firmicutes`,
     `d__Bacteria;p__Proteobacteria`, `d__Bacteria;p__Patescibacteria`):
     `mean_rel_abundance`, `median_rel_abundance`, `prevalence` (fração de amostras com
     contagem > 0).
   - Incluir também `Variable_Region` (moda do estudo, vem dos metadados da PRIME em
     `data/prime/sample_metadata.csv`, coluna `Variable_Region`) — ela quer poder cruzar com
     protocolo de amplificação.
4. Salvar `outputs/study_taxon_profile.csv`, ordenado por `mean_rel_abundance` de Firmicutes
   decrescente.
5. Imprimir no terminal o top 15 e o bottom 15, com as colunas
   `project, n_samples, n_body_sites, body_sites, firmicutes_mean, proteobacteria_mean,
   patescibacteria_mean, variable_region`.

**Análise a incluir (isto é o que responde à pergunta dela, não só a tabela):**

6. Testar explicitamente a hipótese do confundimento: correlacionar `n_body_sites` com a
   abundância média de cada um dos três filos (Spearman). Reportar rho e p-valor.
   Complementar com uma comparação simples: média de abundância nos estudos com
   `n_body_sites == 1` vs. estudos com `n_body_sites >= 2`, com teste de Mann-Whitney.
7. Quantificar quantos estudos têm um único body site, e qual é a distribuição de
   `n_body_sites` no banco todo. Salvar em `outputs/study_taxon_profile_summary.json`.
8. Gráfico `outputs/firmicutes_by_study.png`: barras horizontais de abundância média de
   Firmicutes por estudo (top 25), coloridas por `n_body_sites` (ou por body site dominante),
   para dar para enxergar de olho se os extremos são estudos de body site único.

**Ponto de atenção (já verificado à mão, tratar no código):** 5 estudos têm **zero**
Firmicutes detectado (`SABS-KR-2023`, `CFNS-DE-2025`, `CHDH-CN-2024`, `CORE-US-2025`,
`MILKM-RU-2024`). No `SABS-KR-2023` a maioria das leituras cai em `Unassigned;__` e até em
`d__Eukaryota;p__Cnidaria`, o que sugere falha de pipeline/protocolo naquele estudo, não
ausência biológica. Sinalizar esses estudos numa coluna booleana `suspect_zero_firmicutes` e
mencionar no resumo, porque provavelmente são casos de artefato técnico severo.

---

## Tarefa 2 — Ablação: remover `Unassigned` e não-classificados, re-rodar

**Objetivo:** a pergunta central dela — se tirarmos os bins que não têm interpretação
biológica, a classificação de body site melhora ou piora? Se o LOPO subir (ou o gap
baseline−LOPO cair), temos uma correção testada, não só um diagnóstico.

**Script novo: `experiments/ablation_unassigned.py`**

1. Definir o conjunto de features a remover: qualquer coluna cujo nome termine em `;__`
   (sem filo atribuído) ou comece com `Unassigned`. Na prática, no filo isso pega
   `Unassigned;__`, `d__Bacteria;__`, `d__Eukaryota;__`, `d__Archaea;__`. **Detectar por
   padrão, não hardcodar a lista**, para o script continuar funcionando em gênero/ordem.
   Imprimir quais colunas foram removidas e quanto elas representam da contagem total.
2. Rodar **quatro** condições, todas com a mesma semente e os mesmos hiperparâmetros de
   `config.yaml`, chamando as funções já existentes de `validate.py` (`lopo`,
   `mixed_cv_baseline`, `project_control`) — sem duplicar lógica de validação:
   - **A. baseline** — todas as features (reproduz o número atual, serve de sanity check).
   - **B. sem unassigned/unclassified** — só remover as colunas do item 1.
   - **C. sem os candidatos a espúrios** — remover as colunas do item 1 **mais** os táxons do
     topo de `outputs/spurious_taxa_candidates.csv` (usar `importance_ratio >= 5`, o que pega
     Deferribacterota, Zixibacteria, Caldatribacteriota, Sumerlaeota, Mucoromycota,
     Nitrospirota, Vertebrata, Armatimonadota, Patescibacteria; ler do CSV, não hardcodar).
   - **D. só os espúrios, sem os unassigned** — para separar o efeito das duas famílias de
     feature.
3. **Importante — re-normalizar depois de remover.** Remover colunas muda a soma da linha.
   Rodar as quatro condições nas duas formas e reportar as duas: (i) contagem crua como está
   hoje, (ii) recalculando abundância relativa **após** a remoção. Se as conclusões
   divergirem entre as duas, isso em si é um achado que precisa ir para o README.
4. Salvar `outputs_ablation/ablation_results.json` e uma tabela legível
   `outputs_ablation/ablation_summary.csv` com uma linha por condição:
   `condition, n_features, lopo_balacc, lopo_macro_f1, mixed_baseline, gap,
   study_control_acc, normalization`.
5. Imprimir uma tabela comparativa no fim, com o delta de cada condição em relação ao
   baseline.

**Critério de leitura (escrever no README):** o que interessa não é só o LOPO subir, é o
**gap (baseline − LOPO) diminuir** e o **controle de estudo cair**. Isso é que indicaria que
removemos assinatura técnica em vez de sinal biológico. Se o LOPO cair junto com o controle
de estudo, removemos biologia real também.

**Por que esta tarefa importa mais do que parece:** ela é o *baseline simples* contra o qual
qualquer método sofisticado de denoise (autoencoder, difusão, o scDifformer que a professora
mandou) vai ter que se justificar. Se apenas deletar as features ruins já fecha boa parte do
gap, um modelo generativo fica difícil de defender. Se não fechar, isso vira exatamente o
argumento de motivação: "a correção simples não resolve, é preciso aprender o ruído". Os dois
resultados são publicáveis, mas precisam estar medidos antes de investir em arquitetura.

---

## Tarefa 3 — Repetir a análise em gênero e ordem

**Objetivo:** ela foi direta nisso: 16S é mais confiável em nível de **gênero**, e filo
colapsa features demais (o exemplo dela: Prevotella tem espécies com preferências de habitat
diferentes; Proteobacteria é diversa demais para o filo dizer algo).

**Prioridade elevada — virou caminho crítico.** Além da razão biológica acima, ela mandou o
paper do scDifformer (Guo et al., NAR 2026) como direção de longo prazo: um transformer
pré-treinado em dados **não-rotulados** com um estágio de difusão para denoise de efeito de
estudo. Nessa família de método **cada táxon é um token**, e o vocabulário deles tem 23.698
genes. Nós temos **135 filos**, pequeno demais para um modelo de contexto ter o que aprender.
Saber o tamanho real do vocabulário e a esparsidade em ordem/gênero é pré-requisito para
avaliar se essa direção é sequer viável, então esta tarefa deixa de ser só "melhorar
resolução".

0. **Antes de tudo, caracterizar o vocabulário** (barato, roda em minutos): para cada rank
   (`phylum`, `order`, `genus`), reportar nº de táxons distintos, nº de táxons presentes em
   >= 1% das amostras, esparsidade da matriz (% de zeros), nº mediano de táxons não-zero por
   amostra, e a distribuição de prevalência. Salvar `outputs/vocab_size_by_rank.csv`. Este é
   o número que decide se a direção de foundation model faz sentido.
1. `config.yaml` já suporta `prime.rank: genus|order|...`, e o cache baixa automaticamente
   outro arquivo. Rodar o pipeline completo (`main.py`) e o
   `experiments/study_feature_importance.py` em **`order`** e em **`genus`**, salvando em
   diretórios de saída separados (`outputs_genus/`, `outputs_order/`) para não sobrescrever
   os resultados de filo.
2. Esperar problemas de escala: gênero tem muito mais colunas e muito mais esparsidade. Se a
   permutation importance ficar inviável, reduzir `--n-repeats` e o `--max-perm-holdout`, e
   **documentar** o que foi reduzido. Não trocar permutation por MDI silenciosamente.
3. Comparar, por nível taxonômico, numa tabela em `outputs/rank_comparison.csv`:
   `rank, n_features, lopo_balacc, x_chance, mixed_baseline, gap, study_control_acc`.
   A pergunta a responder: **mais resolução ajuda o body site, ou só facilita identificar o
   estudo?** As duas coisas são plausíveis e o resultado importa.
4. No nível de gênero, checar se `Prevotella` aparece na importância de body site (ela citou
   nominalmente) e reportar.

---

## Tarefa 4 — Comparar permutation importance com TF-IDF

**Objetivo:** sugestão dela na reunião. TF-IDF é a intuição certa para "táxon que aparece em
poucos estudos é muito informativo sobre qual estudo é" — é exatamente o mecanismo de
detecção exclusiva que encontramos, só que como uma estatística fechada em vez de sair de um
modelo treinado.

**Script novo: `experiments/tfidf_study_features.py`**

1. Tratar cada **estudo** como um documento e cada **táxon** como um termo. TF = abundância
   relativa média (ou soma de contagens) do táxon dentro do estudo; IDF = `log(N_estudos /
   n_estudos_em_que_o_taxon_aparece)`.
2. Calcular o score TF-IDF por (estudo, táxon) e agregar por táxon (média e máximo entre
   estudos) para obter um ranking global de "quão específico de estudo é este táxon".
3. Salvar `outputs/tfidf_study_features.csv` com `taxon, tfidf_mean, tfidf_max,
   n_studies_present, idf, prevalence, mean_rel_abundance`.
4. **Comparar com o ranking de permutation importance**: correlação de Spearman entre o
   ranking TF-IDF e o `study_perm_imp` de `outputs/study_feature_importance.csv`, mais um
   scatter plot `outputs/tfidf_vs_permutation.png` com os táxons anotados.
5. Reportar explicitamente onde os dois **discordam** — táxons com TF-IDF alto e permutation
   importance baixa (e vice-versa). É aí que está a informação nova, não na concordância.
6. Também salvar, por estudo, os 5 táxons de maior TF-IDF (`outputs/tfidf_top_per_study.csv`),
   porque isso responde "o que torna este estudo específico único" de forma diretamente
   legível.

---

## Tarefa 5 — Atualizar o README

Nova seção consolidando: a tabela por estudo com a key de body sites (com o resultado do teste
de correlação `n_body_sites` vs. abundância), os resultados da ablação nas quatro condições, a
comparação entre níveis taxonômicos e a comparação TF-IDF vs. permutation. Manter o padrão
atual do README: números primeiro, interpretação depois, e ressalvas explícitas.

---

## Ordem sugerida

**3.0 → 1 → 2 → 4 → 3 (resto) → 5.**

O item 3.0 (caracterizar o vocabulário por rank) foi promovido para primeiro porque é barato,
roda em minutos e responde à pergunta que decide a viabilidade da direção de longo prazo. A
tarefa 1 responde a uma pergunta direta dela; a 2 é a que pode virar resultado publicável e é
o baseline que qualquer método sofisticado terá que superar; a 4 é barata e conversa com a 1;
o resto da 3 é a mais cara em tempo de execução.

## Não fazer agora

- **Autoencoder / difusão / transformer pré-treinado para denoising**: a professora mandou o
  scDifformer (Guo et al., NAR 2026) como direção de longo prazo, e o desenho de avaliação
  deles é literalmente o nosso LOPO (pares de datasets do mesmo tecido, treina num, testa no
  outro). Mas eles usaram 34,2 milhões de células e 64–72 GPUs A100 por ~185h no total. Antes
  de discutir arquitetura, precisamos dos números das tarefas 3.0 (o vocabulário é grande o
  bastante?) e 2 (a correção simples já resolve?). Se a ablação já fechar o gap, não
  precisamos de um modelo generativo.
- Não remover nada do pipeline principal ainda. Tudo em `experiments/`, decisão de alterar o
  default fica com ela.
- Ela vai mandar uma revisão de literatura sobre técnicas de denoising de 16S; esperar isso
  antes de escolher um método de correção de batch.
