# Roteiro de fala: reunião sobre as tarefas de 03/11

Este roteiro é para ensaiar, não para mandar. Ele segue os três pontos do email. Cada ponto tem quatro partes:

- **Mostrar:** o gráfico principal e os gráficos de reserva, caso ela peça detalhe. Abra `apresentacao_reuniao/index.html` no navegador; os gráficos estão numerados de 01 a 07, com a tabela de métricas no final.
- **Falar:** o que dizer, em português.
- **Em inglês:** uma frase-chave pronta.
- **Se ela perguntar:** respostas curtas.

Todos os números vêm de `outputs/meeting_after_03nov/*.csv`, com 5 sementes pareadas (0–4).

Tempo: cerca de 10 minutos de fala, e o resto para conversa.

| Ponto | Gráfico principal (também no email) | Reserva |
|---|---|---|
| 1. Latente menor funciona melhor | 01 | 04 |
| 2. A classe maior engole as pequenas | 02 | 03, 04, tabela de métricas, 07 |
| 3. Features, máscara e filtro não tiram sinal de estudo | 06 | 05 |

---

## Abertura (30 s)

**Falar:** Fiz as cinco tarefas da última reunião. Resumi em três pontos:
1. um latente menor funciona melhor;
2. o ponto fraco continua sendo as classes pequenas;
3. seleção de features, máscara e filtro de outliers não tiram o sinal do estudo.

Tenho os gráficos detalhados de cada tarefa, se a senhora quiser ver.

Se precisar lembrar as métricas:
- **acerto em estudos novos (LOPO):** maior é melhor;
- **impressão digital do estudo (study control):** é uma floresta tentando adivinhar de qual estudo veio a amostra. Menor é melhor, desde que o acerto não caia.

**Os três modelos, em uma frase cada** (o email explica do mesmo jeito). Todos terminam na mesma floresta aleatória; o que muda é o que a floresta recebe:
- **A, gênero bruto:** as contagens por gênero vão direto para a floresta. É a linha de base.
- **M0, autoencoder simples:** uma rede aprende a resumir o perfil de gêneros de cada amostra em poucos números (o latente, 32 por padrão) e a reconstruir o perfil a partir deles. A floresta usa esses números. A rede nunca vê o estudo.
- **M2, autoencoder que conhece o estudo:** a mesma rede, mas a parte que reconstrói o perfil também recebe de qual estudo veio a amostra. Assim o latente não precisa guardar os detalhes do estudo, e a ideia é empurrar o sinal de estudo para fora dele.

> **Em inglês:** "M0 is a plain autoencoder: it compresses each sample into a few numbers and rebuilds it, and the forest uses those numbers. M2 is the same, but the decoder is told which study the sample came from, so the latent does not need to carry the study."

> **Em inglês:** "I did the five items from last meeting and grouped them into three points: a smaller latent works better; the weak point is still the small classes; and feature selection, masking and the outlier filter do not remove study signal. I have the detailed figures for each item if you want to see them."

---

## Ponto 1. Um latente menor funciona melhor (3 min)

Tarefa de 03/11: tamanho do latente no Compendium.

**Mostrar:** gráfico **01**.

**Falar:**
- **A pergunta:** na PRIME, o acerto caía depois do latente 16. Testei 8, 16, 32 e 64 no Compendium, com M0 e M2, 5 sementes cada.
- **A tendência se repete, e mais forte.**
  - O M0 vai de **0,251** no latente 32 para **0,286** no latente 8, maior em 5 de 5 sementes.
  - Passa o gênero bruto, que fica em **0,245**.
  - O latente 16 empata com o 8 (**0,283**), e o 64 piora (**0,224**).
- **Ao mesmo tempo, a impressão digital cai:**
  - no M0, de **0,565** para **0,438**;
  - no M2, de **0,508** para **0,340**;
  - o gênero bruto fica em **0,774**.
- **Na PRIME, o M2 com latente 8:**
  - mantém o acerto no nível do gênero bruto (**0,625** contra **0,626**);
  - baixa a impressão digital de **0,896** para **0,808**.
- **A frase principal:** é a primeira configuração que tira uma parte grande da impressão digital sem perder acerto.

> **Em inglês:** "On the Compendium, latent 8 raises M0 from 0.251 to 0.286, above raw genus, in all five seeds, and the fingerprint falls from 0.565 to 0.438. On PRIME it keeps accuracy at the raw-genus level and lowers the fingerprint from 0.896 to 0.808. It is the first setting that removes a large part of the fingerprint without losing accuracy."

**Se ela perguntar:**
- *"Por que menor é melhor?"* Um latente pequeno não tem espaço para guardar os detalhes de cada estudo, então guarda o que é comum entre eles. A ressalva é que ele também guarda menos de tudo; o ponto 2 mostra de onde vem o ganho.
- *"E o latente 16 na PRIME?"* Chega a **0,631** (latente 32: 0,623), mas quase não baixa a impressão digital (**0,844** contra 0,847). O 8 é o que baixa bastante.
- *"14% era quase o acaso."* Com 7 regiões o acaso é **0,143**. Estamos em **0,245** (gênero bruto) e **0,286** (latente 8): acima do acaso, mas ainda baixo, porque quase tudo é Europa e América do Norte.

---

## Ponto 2. O ponto fraco: a classe maior engole as pequenas (3 min)

Tarefa de 03/11: balanced accuracy, macro e micro F1, precisão e recall.

**Mostrar:** gráfico **02**.

**Falar:**
- **O que rodei:** A, M0 e M2 de novo nas três bases, guardando todas as previsões, para calcular as métricas por classe. Todas as rodadas reproduzem exatamente os números salvos.
- **O padrão é o mesmo nas três bases:**
  - **PRIME:** LowerAirway nunca é acertada (recall **0**) e Nasal tem recall **0,19**;
  - **curated:** **7,9%** das amostras de pele viram fezes;
  - **Compendium:** **92,7%** das amostras do Leste e Sudeste Asiático são chamadas de Europa e América do Norte, e três regiões nunca são acertadas.
- **Os autoencoders trocam os erros de lugar, não reduzem.**
  - **PRIME:** o M2 acerta mais Nasal (**0,19 → 0,28**), mas perde nas quatro classes grandes (balanced accuracy **0,890 → 0,865**).
  - **curated:** o recall de pele cai de **0,912** para **0,858**.
- **Ligação com o ponto 1:** o ganho do latente 8 no Compendium vem de prever mais as regiões minoritárias. O recall do Leste Asiático sobe de **0,065** para **0,182**, mas a precisão cai de **0,779** para **0,542**. Pela regra que fixei antes de rodar, é uma troca, não uma redução de erros. No M0 a troca é favorável: o micro-F1 sobe de **0,706** para **0,714**, ou seja, mais amostras certas no total.

> **Em inglês:** "The per-class metrics show the same pattern in all three databases: the largest class absorbs the small ones. The autoencoders move these errors rather than remove them, and the latent 8 gain on the Compendium comes from predicting the minority regions more often: higher recall, lower precision."

**Reserva, se ela pedir detalhe:**
- **Gráfico 03:** matrizes de confusão, para ver para onde vai cada classe.
- **Gráfico 04:** recall e precisão por região com o latente 8.
- **Tabela de métricas** (fim da página), com o que ela pediu:

| Base | Modelo | Balanced acc. | Macro-F1 | Micro-F1 |
|---|---|---|---|---|
| PRIME | A / M0 / M2 | 0,626 / 0,624 / 0,623 | 0,610 / 0,625 / 0,626 | 0,887 / 0,894 / 0,891 |
| curated | A / M0 / M2 | 0,939 / 0,922 / 0,920 | 0,959 / 0,951 / 0,949 | 0,994 / 0,992 / 0,992 |
| Compendium | A / M0 / M0 latente 8 | 0,245 / 0,251 / 0,286 | 0,263 / 0,271 / 0,304 | 0,706 / 0,707 / 0,714 |

O micro-F1 é a acurácia simples e é dominado pela classe maior. Por isso a balanced accuracy e o macro-F1 é que mostram as classes pequenas.

**Se ela perguntar:**
- *"O latente 8 melhora todos os projetos?"* Não. No Compendium, a balanced accuracy nos projetos testados sobe **+0,041** (intervalo de 95% de 0,025 a 0,060), mas 159 projetos pioram um pouco e 80 melhoram. A maioria dos europeus perde um pouco, e a maioria dos asiáticos e africanos ganha.
- *"O curated quase perfeito é overfitting?"* Eu leio como uma tarefa fácil e desbalanceada: 94% das amostras são fezes, e o teste é sempre num estudo novo. A balanced accuracy (**0,939**) e o recall de pele (**0,912**) mostram onde ele erra.
- *"Por que LowerAirway nunca acerta?"* Mostre o gráfico **07**:
  - o escarro vai para Oral (**69%**);
  - o lavado broncoalveolar se divide entre Oral (**56%**) e Gut (**41%**);
  - as amostras nasais parecem pele: "Nasopharynx" vai para Skin em **75%**, e a maior parte delas é do American Gut.

---

## Ponto 3. Features, máscara e filtro não tiram sinal de estudo (3 min)

Tarefas de 03/11: seleção de features, máscara, e amostras extremas.

**Mostrar:** gráfico **06**, e o **05** se ela quiser ver a seleção de features.

**Falar, seleção de features:**
- **Manter os gêneros vistos em pelo menos 20 estudos:**
  - ficam **435 de 4.593**;
  - o acerto sobe um pouco (**+0,008**);
  - a impressão digital também sobe (**+0,010**): tira ruído das duas tarefas, e não sinal de estudo.
- **O corte de 0,01% que a senhora sugeriu, testado de duas formas:**
  - **por entrada** (zerar as contagens abaixo de 0,01% da profundidade de cada amostra): baixa a impressão digital (**−0,007**, 5 de 5 sementes), mas o ganho no acerto não é claro (**+0,005**, intervalo cruzando o zero);
  - **por gênero** (abundância média): repete o resultado dos 20 estudos.

**Falar, máscara:**
- Esconder 15% dos táxons durante o treino do autoencoder, como no scDifformer:
  - ajuda no Compendium (**+0,017**, 5 de 5) e no curated (**+0,009**, 5 de 5);
  - não muda a PRIME (**−0,004**, dentro do ruído).
- A impressão digital sobe em todas as bases (Compendium **+0,034**): o latente guarda mais informação, não menos estudo.
- É uma primeira versão. Falta a do artigo, com a perda só nos gêneros escondidos.

**Falar, amostras extremas:**
- **O porquê:**
  - o scDifformer tira, dentro de cada conjunto de dados, as células a mais de 3 desvios padrão da média em reads totais e mitocondriais;
  - é controle de qualidade: em single-cell, os extremos costumam ser células danificadas ou duas células lidas juntas;
  - fazem por conjunto, e não com corte global, para não tirar estudos inteiros só porque têm outra profundidade.
- **A aplicação:**
  - adaptei para profundidade e fração unassigned, dentro de cada projeto;
  - tira **4,2%** das amostras da PRIME (1.981, três quartos do American Gut);
  - o acerto muda menos de **0,005** em todas as bases, então não há efeito claro.

> **Em inglês:** "None of the three removes study signal. Keeping common genera raises accuracy slightly but also the fingerprint; the 0.01% cutoff per sample lowers the fingerprint with no clear accuracy gain. Masking helps the Compendium and curatedMetagenomicData but not PRIME, and raises the fingerprint everywhere. The 3 SD filter is a quality-control step in scDifformer; it removes 4.2% of PRIME samples and changes accuracy by less than 0.005."

**Se ela perguntar:**
- *"E o HistGradientBoosting?"* O acerto sobe **+0,021**, mas porque ele empurra as previsões para as classes pequenas: 39 estudos pioram e 36 melhoram.
- *"E as amostras ruins atrapalhando o autoencoder?"* O filtro foi testado na floresta com gênero bruto. Ainda não testei filtrar antes do pré-treino do autoencoder; é um dos próximos testes.
- *"E a codificação por rank, do scDifformer?"* Já testei na rodada 7: o acerto cai nos 9 braços. Não vale seguir.

---

## Perguntas para ela (1 min)

Não estão no email: são para perguntar pessoalmente. Também estão no fim da página em português, com a frase pronta em inglês.

1. **Latente 8 como padrão nos próximos experimentos?** Isso inclui a máscara só nos gêneros escondidos e o autoencoder nos 435 gêneros comuns.
2. **Corte de 0,01%:** ela quis dizer por gênero ou por entrada de cada amostra? Testei as duas.
3. **Resultados por região no artigo original do Compendium:** ela conseguiu olhar? Servem para comparar com os nossos 0,245 e 0,286.

> **Em inglês:** "Three questions: should latent 8 be the default from now on? For the 0.01% cutoff, did you mean per genus or per sample entry? And did you have a chance to check the regional results in the original Compendium paper?"

**Se sobrar tempo, outras decisões:**
- **LowerAirway:** manter e relatar como não resolvida, juntar o escarro com Oral, ou relatar 5 classes?
- **Nasal:** buscar os metadados originais do American Gut (Qiita 10317) para as amostras "Nasopharynx"?
- **Relato:** relatar a balanced accuracy de 4 classes ao lado da de 6?

**Próximos testes que você pode propor:**
- máscara com a perda só nos gêneros escondidos;
- autoencoder nos 435 gêneros comuns;
- latente 8 com máscara, para ver se o latente 8 segura a alta da impressão digital que a máscara traz;
- filtro de 3 DP antes do pré-treino do autoencoder.

**Tabela Excel** (tarefa sua): [preencha antes da reunião: o que você revisou e se achou algo.]

---

## Cola rápida

| O quê | Número |
|---|---|
| Compendium, M0: latente 32 → 8 (acerto) | 0,251 → 0,286 (gênero bruto 0,245; acaso 0,143) |
| Compendium, M0: impressão digital 32 → 8 | 0,565 → 0,438 (gênero bruto 0,774) |
| PRIME, M2 latente 8: acerto / impressão digital | 0,625 / 0,808 (gênero bruto 0,626 / 0,896) |
| PRIME, recall LowerAirway / Nasal | 0 / 0,19 |
| curated, pele → fezes | 7,9% |
| Compendium, Leste Asiático → Europa | 92,7% |
| Latente 8: recall / precisão do Leste Asiático | 0,065 → 0,182 / 0,779 → 0,542 |
| 20 estudos (435 gêneros): acerto / impressão digital | +0,008 / +0,010 |
| Corte de 0,01% por entrada: acerto / impressão digital | +0,005 (não claro) / −0,007 |
| Máscara, M0: Compendium / curated / PRIME | +0,017 / +0,009 / −0,004 |
| Filtro de 3 DP | tira 4,2% da PRIME; acerto muda menos de 0,005 |
