# Cola: reunião depois de 24/11

Esta cola é para ensaiar, não para mandar. As figuras vêm de `experiments/plot_video_style.py` (semente 0, com as predições conferidas contra os CSVs). Os números vêm do README, nas seções "Assessment: what changed since the 24/11 meeting", "DEBIAS-M on the Compendium" e "Linear controls for the autoencoders: PCA and NMF". O bloco do instrumento (reunião de 21/12) vem das seções "Project × region and instrument confounding on the Compendium" e "T5". O DEBIAS-M no PRIME vem da seção "T4 results". O bloco do MicrobeAtlas vem da seção "MicrobeAtlas stage 1: project × body site and instrument".

## O e-mail que já mandei (20/12) (1 min)

Mandei um e-mail só, com as três respostas e o MicrobeAtlas no fim. O texto está em `email_rodada8.md`. Ela pode já ter lido, então comece perguntando se ela viu e use os blocos abaixo só no que ela quiser detalhar.

- **O que foi no e-mail:** projeto × região, correção por instrumento, gênero bruto, PCA(32) e DEBIAS-M nas duas bases (as cinco métricas, mais a impressão digital do estudo), duas matrizes de confusão e um parágrafo curto do MicrobeAtlas.
- **Três perguntas já feitas por escrito:** (a) tentar ConQuR ou MMUPHin por instrumento (precisam de R) ou parar no instrumento; (b) se vale comparar o DEBIAS-M no PRIME com 10 dobras por estudo; (c) se posso baixar os cerca de 4,2 GB do MicrobeAtlas. Se ela já respondeu alguma, pule a pergunta correspondente no fim desta cola.
- **Pontos que o e-mail diz e esta cola dizia menos:**
  - Nenhum método subiu a acurácia em projetos novos.
  - O PCA perde acurácia quando os estudos se misturam nas dobras (balanceada 0,808 para 0,776 no PRIME, 0,415 para 0,384 no Compendium).
  - O DEBIAS-M vê as contagens dos projetos de teste, nunca os rótulos.
  - A impressão digital do DEBIAS-M no PRIME pode estar superestimada, então a queda de 0,024 pode estar subestimada (não testado).
  - O conjunto do Compendium tem no máximo 200 amostras por projeto. Sem esse teto, U é 0,942 e não 0,983.

> "Did you have a chance to read my email? In short, within what we tested, PCA is the only method that lowers the study fingerprint without losing accuracy on new projects. No method raised that accuracy, and we do not know if more is possible, because we have not measured the limit set by the project and region confound."

## Corrigir o que ficou confuso na reunião (1 min)

**A divisão dos dados.** Hoje não usamos uma divisão única de 42% dos projetos.
- **PRIME:** cada um dos 92 projetos fica de fora uma vez e é testado. É o LOPO.
- **Compendium:** 10 dobras por projeto.

> "To clarify: we do not use a single split. On PRIME every one of the 92 projects is held out once and the model is trained on all the others; on the Compendium we use 10 folds by project."

**M0 e M2.**
- **M0:** é um autoencoder comum, não variacional.
- **M2:** recebe o estudo no decoder.
- **Os dois:** nunca veem o sítio corporal.

> "M0 is a plain autoencoder, not a variational one, and M2 gets the study id in the decoder. Neither sees the body-site labels."

**O latente menor não baixou o acerto.**
- **PRIME:** 0,625 com latente 8, contra 0,623 com latente 32.
- **Compendium:** subiu, de 0,251 para 0,286.

> "The smaller latent did not lower accuracy: on PRIME it is 0.625 at latent 8 against 0.623 at latent 32."

**Study control.** É a acurácia de uma floresta que adivinha o projeto, em 3 dobras, com os 87 projetos de pelo menos 40 amostras. O acaso é cerca de 1%.

> "Study control is the accuracy of a forest that predicts the project from the same features, with 3-fold cross-validation over the 87 projects with at least 40 samples; chance is about 1%."

## k-fold e tempo de execução (1 min)

Já existe um 10-fold por estudo, com `StratifiedGroupKFold`. Ele dá o mesmo acerto que o LOPO:

| Modelo | LOPO | 10-fold | Tempo do LOPO | Tempo do 10-fold |
|---|---|---|---|---|
| A, gênero bruto | 0,626 | 0,622 | 55 min | 3 min |
| M0 | 0,621 | 0,620 | 41 min | 9 min |
| M2 | 0,622 | 0,621 | 35 min | 9 min |

Os tempos são por semente. Misturar os estudos nas dobras sobe o A para 0,808: essa diferença é o que o LOPO evita.

> "A 10-fold split by study gives the same accuracy as leave-one-out, within 0.005, and is 4 to 20 times faster. Mixing studies in the folds would raise raw genus from 0.626 to 0.808, which is the leakage we avoid."

## O artigo DEBIAS-M: testado no Compendium e no PRIME (3 min)

O método corrige cada táxon de cada estudo por um fator, aprendido junto com o classificador. Rodei a versão que não usa os rótulos dos estudos de teste, com as configurações padrão do pacote.

- **Desenho:** as mesmas 10 dobras por projeto, com 5 sementes pareadas e comparação com o gênero bruto rodado no mesmo ambiente.
- **Critérios fixados antes:** o study control tinha de cair pelo menos 0,02, sem a região cair mais de 0,01.

| Métrica | Gênero bruto | DEBIAS-M | Diferença |
|---|---|---|---|
| LOPO de região | 0,230 | 0,144 | −0,085, pior nas 5 sementes |
| Study control | 0,774 | 0,699 | −0,075, menor nas 5 sementes |

O acaso, com 7 regiões, é 0,143.

![Matrizes de confusão, Compendium: gênero bruto contra DEBIAS-M](outputs/meeting_after_24nov/figures/fig2_confusion_compendium.png)

**Como ler a matriz** (mesmo esquema do vídeo: real nas linhas, previsto nas colunas, verde = acerto, vermelho = erro, semente 0):
- **Gênero bruto:** quase tudo já cai em "Europe & N. America", que tem 24.858 das 37.378 amostras. Só a África Subsaariana (36%) e a Ásia Central e do Sul (20%) têm algum acerto.
- **DEBIAS-M:** manda 99–100% de todas as regiões para "Europe & N. America". Ao igualar os projetos, a correção apagou o que separava as regiões menores.

![Acurácia, precisão, recall e study control, Compendium](outputs/meeting_after_24nov/figures/fig4_metrics_compendium.png)

- **Acurácia:** cai pouco (0,70 para 0,66), porque a classe grande continua certa. Por isso usamos a média por classe.
- **Precisão e recall médios:** caem de 0,39 para 0,24 e de 0,23 para 0,14.

> "In the confusion matrix, DEBIAS-M sends almost every sample to Europe and North America. Plain accuracy barely moves, 0.70 to 0.66, because that class dominates; the per-class recall falls from 0.23 to chance."

- **Leitura:** é uma troca, e pior que a dos autoencoders. Tira sinal de estudo, mas leva junto quase todo o sinal de região, porque no Compendium cada projeto vem de uma região só. A própria cabeça linear do método também fica perto do acaso (0,154).
- **Ressalva:** usei só os hiperparâmetros padrão. Uma força de similaridade menor talvez troque melhor, mas ajustar isso pede dobras aninhadas.
- **PRIME:** rodei depois, no T4. O resultado está logo abaixo da frase em inglês.

> "I ran DEBIAS-M on the Compendium with its default settings, five seeds, the same ten folds by project. It removes study signal, the study control drops by 0.075, but region accuracy drops by 0.085, close to chance. Since each project comes from a single region, matching the projects also matches the regions. So it is a trade, and a worse one than the autoencoders."

**No PRIME (T4, rodado em 13 e 14/12).** O mesmo método, com as configurações padrão e as mesmas 5 sementes, ao lado do gênero bruto (A) e do PCA(32) por dobra (P1). O alvo aqui **não é o LOPO**, porque o DEBIAS-M é lento demais para treinar uma vez por estudo. Os três braços usam as mesmas 10 dobras por estudo (47.330 amostras pontuadas). Nessa divisão o gênero bruto dá acurácia balanceada 0,622, contra 0,626 no LOPO.

| Diferença pareada contra o bruto (5 sementes, média ± desvio) | Acurácia balanceada (bruto 0,622) | Controle de estudo (bruto 0,896) | Controle de estudo, balanceado (bruto 0,641) | Critério |
|---|---|---|---|---|
| PCA(32) por dobra (P1) | −0,001 ± 0,001 (menor em 4 de 5) | −0,050 ± 0,001 (5 de 5) | −0,155 ± 0,001 (5 de 5) | cumpre |
| DEBIAS-M + floresta (D) | −0,050 ± 0,002 (5 de 5) | −0,024 ± 0,001 (5 de 5) | −0,084 ± 0,005 (5 de 5) | falha, a acurácia balanceada cai |

- **Leitura:** é a mesma troca do Compendium. O DEBIAS-M baixa o controle de estudo em 0,024, mas perde 0,050 de acurácia balanceada do sítio corporal, nas 5 sementes. O PCA(32) por dobra mantém o sítio (−0,001) e baixa o controle de estudo mais (−0,050), na mesma divisão e nas mesmas sementes. Aqui o PCA(32) baixa os dois controles mais que o DEBIAS-M e perde menos sítio.
- **Ressalvas:** só configurações padrão (todas as sementes pararam no piso de 25 épocas, e nenhuma outra configuração foi testada). O American Gut tem 65% das amostras pontuadas. O controle de estudo do DEBIAS-M usa linhas corrigidas por 10 modelos de dobra diferentes e pode estar superestimado, então a queda de 0,024 pode ser subestimada (inferência, não testado). Isso não muda o veredito, porque o D reprova na acurácia balanceada. As cinco métricas completas estão no README, "T4 results".

> "I also ran DEBIAS-M on PRIME, with default settings and five seeds, on a 10-fold split by study because it is too slow to train once per study. It lowers the study control by 0.024, but body-site balanced accuracy falls by 0.050 in all five seeds, so it fails the same criterion. The 0.024 may be an understatement, because that control mixes rows corrected by ten fold models, but that does not change the verdict. PCA to 32 dimensions keeps balanced accuracy, minus 0.001, and lowers the study control by 0.050."

## Controle linear: PCA e NMF contra os autoencoders (2 min)

A pergunta é se o efeito dos autoencoders vem só de comprimir para 32 dimensões. No PRIME gênero, com a mesma entrada, a mesma floresta e 5 sementes pareadas:

| Braço | LOPO | Study control |
|---|---|---|
| Gênero bruto | 0,626 | 0,896 |
| M0, autoencoder | 0,624 | 0,878 |
| M2, autoencoder + estudo no decoder | 0,623 | 0,847 |
| PCA ajustado em todas as amostras | 0,627 | 0,849 |
| PCA ajustado só no treino | 0,623 | 0,846 |
| NMF | 0,610 | 0,861 |

![Matrizes de confusão, PRIME: gênero bruto, M2, PCA só no treino e M0](outputs/meeting_after_24nov/figures/fig1_confusion_prime.png)

- **Mesmo padrão nas quatro:** Gut, Oral, Skin e Urogenital ficam acima de 77%. Os erros estão nas classes pequenas: Nasal vai para Skin e Oral (19–24% de acerto) e LowerAirway vai para Gut e Oral (0–3%).
- **O PCA não muda isso.** Nenhuma representação resolveu as classes pequenas.

![Acurácia, precisão, recall e study control, PRIME](outputs/meeting_after_24nov/figures/fig3_metrics_prime.png)

> "The confusion matrices look the same for raw genus, the autoencoders and PCA: the four large body sites are above 77%, and the errors sit in nasal and lower airway, which go to skin, oral and gut. No representation fixed the small classes."

**Proposta: as classes pequenas.** Os pesos de classe já estão ligados em todas as florestas (`class_weight: balanced`, em `config.yaml`), então esses erros já são o resultado com classes ponderadas.

Como o peso é calculado: peso da classe = N ÷ (K × n da classe), com N = 47.330 amostras e K = 6 classes. Cada classe passa a pesar o mesmo no total. Os números são das predições salvas do gênero bruto, semente 0; no LOPO o peso é recalculado em cada treino, então varia um pouco.

| Classe | Amostras | Estudos | Peso de cada amostra |
|---|---|---|---|
| Gut | 32.137 | 51 | 0,25 |
| Oral | 7.173 | 34 | 1,10 |
| Skin | 3.131 | 14 | 2,52 |
| Urogenital | 2.590 | 15 | 3,05 |
| Nasal | 1.684 | 11 | 4,68 |
| LowerAirway | 615 | 9 | 12,83 |

Uma amostra de LowerAirway vale cerca de 52 de Gut (52,3, com os pesos sem arredondar), mas vem de só 9 estudos. O peso iguala as classes, não os estudos.

> "The forest already weights each class by N over K times the class size, so one lower-airway sample counts about 52 times a gut sample. But lower airway comes from only 9 studies and nasal from 11, against 51 for gut. The weights balance the classes, not the studies."

- **Hipótese (não verificada):** Nasal e LowerAirway vêm de poucos estudos, e o modelo aprende esses estudos em vez do sítio. Peso por classe não resolve isso: dá mais atenção às mesmas amostras e, com elas, ao sinal desses poucos estudos.
- **Testes propostos, nada rodado:**
  1. Contar estudos e amostras por classe. Custa minutos e diz se vale fazer os outros dois.
  2. Dar peso por estudo em vez de por classe, para nenhum estudo grande definir sozinho a classe.
  3. Ajustar o limiar de decisão por classe, mostrando quanto recall de Nasal se ganha e quanto de Skin e Oral se perde.

> "All forests already use balanced class weights, so the errors in nasal and lower airway are not just a sample-size problem. My guess is that these classes come from few studies, so the model learns those studies rather than the body site. I would like to check how many studies each class has, and then try weighting by study instead of by class. Does that sound like the right next step?"

- **PCA contra M2:** o PCA ajustado só no treino empata com o M2 nas duas métricas, com diferença abaixo de 0,001.
- **PCA contra M0:** o PCA tem cerca de 0,03 menos sinal de estudo que o M0, com o mesmo LOPO.
- **Compressão:** o PCA sozinho baixa o study control em 0,047 em relação ao gênero bruto, nas 5 sementes. A queda que atribuíamos aos autoencoders vem quase toda daí.
- **NMF:** é a pior compressão. É o único caso em que um autoencoder (M0) ganha em LOPO, por 0,014.
- **Transdução:** ajustar o PCA também nos estudos de teste dá +0,004 de LOPO, em todas as 5 sementes. Fica abaixo do limite fixado de 0,005, então os números transdutivos dos autoencoders continuam valendo.
- **LOPO:** nenhuma representação mexeu nele, que continua entre 0,61 e 0,63.

> "As a control, I replaced the autoencoder with PCA to 32 dimensions. PCA fit on training studies only matches M2 on both accuracy and study control, and it carries less study signal than M0 at the same accuracy. So most of what we credited to the autoencoders comes from compressing to 32 dimensions, not from deep learning. Accuracy on held-out studies did not move with any representation: it stays between 0.61 and 0.63."

## Projeto × região: o primeiro e-mail da Gail (2 min)

O e-mail de 08/12 perguntava quanto o projeto diz sobre a região geográfica, porque o DEBIAS-M por projeto pode apagar o sinal de região junto com o sinal do projeto. Ela pediu cinco coisas: a tabela projeto × região, a porcentagem de projetos com uma região só, a acurácia e a acurácia balanceada de prever a região pela região mais comum do projeto, a razão I(P;R) / H(R) e um heatmap. Rodei nas 37.378 amostras dos 263 projetos que o DEBIAS-M pontua, com 7 regiões e 10.000 permutações.

| Passo que ela pediu | Resultado |
|---|---|
| Projetos com uma região só | 253 de 263 (96,2%), com 35.839 amostras (95,9%). Os outros 10 projetos têm 1.539 amostras. |
| Prever a região pela região mais comum do projeto | Acurácia 0,992 ± 0,003, balanceada 0,978 ± 0,017, macro F1 0,981 ± 0,015. Chutar sempre a maior região dá 0,665 e 0,143. |
| Coeficiente de incerteza U = I(P;R) / H(R) | 0,983 (H(R) = 1,641 bits, I = 1,614 bits; desvio 0,006, intervalo de 0,968 a 0,994). |
| Permutação, 10.000 sorteios | U nulo com média 0,020 e máximo 0,023. p = 0,0001, o menor possível com 10.000 sorteios. |
| Heatmap | `resultados_projeto_regiao/heatmap_all_projects.png` (todos os projetos) e `heatmap_mixed_projects.png` (os 10 projetos com mais de uma região). |

É uma conta única, sem sementes. O ± e o desvio do U vêm de um bootstrap sobre projetos (10.000 sorteios). O `summary.md` traz valores de 1.000 sorteios, que diferem na terceira casa (macro F1 0,014 lá, 0,015 aqui).

A tabela do ponto 5 do e-mail dela, com o PCA(32) ao lado (5 sementes, média ± desvio, as mesmas dobras):

| Braço | Região, acurácia balanceada | Fingerprint do projeto |
|---|---|---|
| Gênero bruto (A) | 0,230 ± 0,002 | 0,774 ± 0,001 |
| DEBIAS-M por projeto (D) | 0,144 ± 0,000 | 0,699 ± 0,001 |
| PCA(32) por dobra (P1) | 0,231 ± 0,001 | 0,541 ± 0,001 |

- **Leitura:** o projeto quase determina a região. Na tabela ilustrativa dela, 90% já é "forte", e aqui são 99,2%. O p está no piso, então o resultado é o tamanho do efeito, como ela escreveu.
- **Só associação:** isto vale dentro dos projetos que existem. Não testa projetos novos, que é o que dividir os dados por projeto mede. O e-mail dela diz o mesmo.
- **Sob a permutação:** a acurácia pela região mais comum fica em 0,665 e a balanceada em 0,143, iguais aos chutes constantes. Os 0,992 e 0,978 observados estão longe disso.
- **O DEBIAS-M combina com a confusão, mas não a prova como causa:** a região cai de 0,230 para 0,144 junto com o fingerprint. O PCA(32) baixa o fingerprint ainda mais (0,541) e mantém a região (0,231), nas mesmas dobras e sementes. A confusão torna a perda possível, não inevitável (inferência: D e P1 tiram coisas diferentes dos dados).
- **Não é perfeita:** 10 projetos misturam regiões e U fica abaixo de 1. Como ela escreveu, nem a confusão perfeita provaria que todo efeito de projeto é biológico. Aqui os dados não separam o que é técnico do que é geográfico na maioria dos projetos.

> "On the 37,378 scored samples, 253 of 263 projects hold a single region. Predicting each sample's region from its project's majority region gives accuracy 0.992 and balanced accuracy 0.978, and the uncertainty coefficient is 0.983, against about 0.02 under the permutation null. So the project almost determines the region. This is association within the existing projects, not a test on unseen ones. DEBIAS-M by project lowers region accuracy from 0.230 to 0.144, which fits the confounding but does not show it is the cause: PCA lowers the project fingerprint further, to 0.541, and keeps region accuracy at 0.231."

Números: README, seção "Project × region and instrument confounding on the Compendium", subseção "Project × region (email of 08/12)" (tabelas geradas e conferidas por `.audit/project_region_section.py`).

## Corrigir pelo instrumento: o pedido da Gail, DEBIAS-M em 5 sementes (3 min)

O e-mail dela pedia para tentar o tipo de instrumento (MiSeq, 454, HiSeq, NovaSeq) no lugar do projeto, porque tem menos categorias, "especialmente para o HMC". Rodei no Compendium (o HMC), onde o instrumento tem 7 famílias contra 263 projetos.

**Por que a ideia fazia sentido, e a ressalva.**
- **Pouca ligação com a região:** o coeficiente de incerteza da região dado o instrumento é 0,055, contra 0,983 dado o projeto. Corrigir o instrumento tende a apagar menos região do que corrigir o projeto (inferência).
- **Mas o instrumento está quase dentro do projeto:** 258 dos 263 projetos usam uma família só, e o MiSeq tem 84,9% das amostras. A correção por instrumento é parecida com uma correção grosseira por projeto.

> "You suggested correcting for the instrument because it has far fewer categories. It has seven families against 263 projects, and it says little about region: the uncertainty coefficient is 0.055, against 0.983 for the project. But it is nearly nested in the project: 258 of 263 projects use a single family, and MiSeq alone covers 85% of the samples."

**O que rodei.**
- **Método:** DEBIAS-M com a família do instrumento como lote, no lugar do projeto, nas mesmas 10 dobras por projeto, com 5 sementes pareadas com o gênero bruto e com o DEBIAS-M por projeto (D).
- **Critério fixado antes:** o controle de instrumento (acurácia balanceada de uma floresta que adivinha o instrumento) tinha de cair pelo menos 0,02, sem a região (acurácia balanceada) cair mais de 0,01, em pelo menos 4 de 5 sementes.

| Métrica (5 sementes, média ± desvio) | Gênero bruto | D, DEBIAS-M por projeto | DEBIAS-M por instrumento |
|---|---|---|---|
| LOPO de região, balanceada | 0,230 ± 0,002 | 0,144 ± 0,000 | 0,223 ± 0,001 |
| Controle de instrumento, balanceado | 0,532 ± 0,007 | 0,466 ± 0,002 | 0,734 ± 0,010 |
| Controle de estudo | 0,774 ± 0,001 | 0,699 ± 0,001 | 0,850 ± 0,002 |

| Diferença pareada contra o bruto | Região | Controle de instrumento | Controle de estudo | Critério cumprido |
|---|---|---|---|---|
| D, por projeto | −0,085 ± 0,002 | −0,066 ± 0,008 | −0,075 ± 0,002 | 0 de 5 (falha na região) |
| DEBIAS-M por instrumento | −0,006 ± 0,001 | +0,201 ± 0,013 | +0,076 ± 0,003 | 0 de 5 (falha no instrumento) |

- **Leitura:** a região se mantém (−0,006, dentro do limite de 0,01 nas 5 sementes), mas o controle de instrumento sobe de 0,532 para 0,734 em todas as sementes (de +0,189 a +0,222). Era para cair. O D faz o contrário: baixa os controles e perde 0,085 de região. Nenhum dos dois dá fingerprint menor com a região intacta.
- **O controle de estudo também sobe** (+0,076). Na semente 0, boa parte dessa subida parece vir de misturar os 10 modelos de dobra na matriz completa. A do instrumento persiste dentro de cada dobra (0,933 contra 0,808 no bruto), então ela é a mais firme (inferência, de uma semente).
- **PCA(32):** é o único braço desta tabela que baixa um controle e mantém a região (região 0,231 ± 0,001, controle de estudo 0,541 ± 0,001). O controle de instrumento do PCA nunca foi calculado, então não dá para dizer que ele cumpre o critério.
- **Não leia o 10-fold misto como ganho:** a acurácia balanceada mista do DEBIAS-M por instrumento (0,469 contra 0,415 no bruto) vem de predições de 10 modelos de dobra diferentes.

> "I ran DEBIAS-M with the instrument family as the batch, five seeds, the same ten folds by project. Region balanced accuracy stays at 0.223 against 0.230 for raw genus, so the signal is kept. But the instrument control goes up from 0.532 to 0.734 in all five seeds, where the criterion I fixed before running asked for a drop of at least 0.02. Correcting by project does the opposite: it lowers the controls but costs 0.085 of region accuracy. So neither gives a lower fingerprint with the region intact."

**Também tentei, só na semente 0 (CLR, com subtração da média por instrumento e com ComBat).**
- **Subtraindo a média de cada instrumento, zeros incluídos:** o instrumento fica quase perfeitamente legível (controle balanceado 0,995 com a média e 0,997 com o ComBat). Os zeros se movem por um valor que depende do instrumento, e a floresta lê isso (medido em 3 dobras com 20 árvores: 0,629 no CLR, 0,996 depois de centrar, 0,630 com os zeros mantidos).
- **Mantendo os zeros fixos:** a correção some e fica igual ao CLR sozinho (a região muda −0,000 e +0,001 contra o CLR). O CLR sozinho já perde 0,029 de região contra o bruto (0,202 contra 0,231), então ambas falham no critério.
- **Ressalva:** isso é uma semente só. Não rodei as outras quatro, porque a perda de 0,029 é muito maior que o desvio entre sementes (cerca de 0,002) e o gasto seria de cerca de 16 horas (estimativa pelos tempos da semente 0).

> "I also tried centering and ComBat by instrument on CLR counts, one seed only. Moving the zeros makes the instrument almost perfectly readable, 0.995 and 0.997, because the zeros shift by an amount that depends on the instrument. Keeping the zeros fixed removes that, but then the correction does nothing beyond CLR itself, which already loses 0.029 of region accuracy."

- **Resposta curta ao e-mail:** nenhuma correção por instrumento cumpriu o critério neste desenho. Isso não mostra que o instrumento seja pior que o projeto, porque o D também falha, na região.

> "So I could not make the instrument a better variable to denoise on: no correction by instrument meets the criterion on this design. That does not show it is worse than the project, since correcting by project also fails, on region accuracy."

Números: README, seção "Project × region and instrument confounding on the Compendium" (subseção "Instrument") e seção "T5", subseção "Five seeds of DEBIAS-M by instrument" (a tabela é gerada e conferida por `.audit/t5_5seed_table.py`).

## MicrobeAtlas: a base nova que a Gail achou, só metadados (2 min)

A Gail mandou o link de uma base maior. Baixei só os 3 arquivos de metadados (567 MB). Não baixei a tabela de OTUs e não rodei modelo nenhum. Rodei nela só as contas de associação do e-mail de 08/12 e da auditoria de instrumento (tabela de contingência, U e a acurácia de adivinhar o rótulo pelo projeto), com o sítio corporal no lugar da região. Isso é contagem de metadados e não teste de modelo: nada de LOPO, controle de estudo, PCA ou DEBIAS-M. São 431.854 corridas humanas com um sítio só (os 6 sítios do PRIME e o estômago), em 1.849 projetos. Ler `nose` como nasal e `lung` como vias aéreas inferiores é uma suposição minha.

| | Compendium, teto de 200 | MicrobeAtlas, teto de 200 | MicrobeAtlas, todas as corridas | Compendium, sem teto |
|---|---|---|---|---|
| Amostras; projetos | 37.378; 263 | 162.035; 1.849 | 431.854; 1.849 | 78.279; 275 |
| Acurácia pela maioria do projeto | 0,992 ± 0,003 | 0,972 ± 0,004 | 0,920 ± 0,019 | 0,978 ± 0,016 |
| Acurácia balanceada | 0,978 ± 0,017 | 0,919 ± 0,017 | 0,820 ± 0,033 | 0,952 ± 0,030 |
| U, rótulo dado o projeto | 0,983 ± 0,007 | 0,950 ± 0,007 | 0,843 ± 0,038 | 0,942 ± 0,034 |
| Projetos com um rótulo só | 96,2% | 95,2% | 95,1% | 96,4% |
| Amostras nesses projetos | 95,9% | 92,7% | 77,8% | 88,0% |
| Projetos mistos (fatia das amostras) | 10 (4,1%) | 89 (7,3%) | 91 (22,2%) | 10 (12,0%) |
| U, rótulo dado a família do instrumento | 0,055 | 0,036 | 0,075 | não calculado |
| Famílias de instrumento; fatia do MiSeq | 7; 84,9% | 13; 53,4% | 13; 44,0% | não calculado |
| Projetos com uma família só; amostras neles | 98,1%; 97,3% | 93,0%; 90,3% | 93,0%; 74,1% | não calculado |

As duas colunas de MicrobeAtlas são a mesma base com e sem teto, e as duas do Compendium também. É uma conta única, sem sementes: o ± vem de um bootstrap sobre projetos (10.000 sorteios), e na coluna com teto é a média de 5 sorteios de corridas. As cinco métricas estão no README.

- **Correção minha (19/12):** o 0,84 contra 0,98 que eu tinha escrito compara coisas diferentes. O Compendium pontuado tem no máximo 200 amostras por projeto, e na primeira conta do MicrobeAtlas usei todas as corridas (até 23.661 por projeto). O teto dilui os projetos grandes e mistos e sobe o U sozinho. Só vi isso na auditoria final, e a conta com teto foi feita depois de ver a diferença, não fixada antes.
- **Com o mesmo teto:** U 0,950 ± 0,007 contra 0,983 ± 0,007. A diferença é de 0,033 (3,6 desvios da diferença), cerca de um quarto dos 0,140 que eu tinha dito. O MicrobeAtlas continua menos aninhado no projeto, mas por pouco.
- **Sem teto nos dois:** 0,843 ± 0,038 contra 0,942 ± 0,034. A diferença é de 0,099, com 1,9 desvio, na borda do que o ruído explica. O U do próprio Compendium cai 0,041 quando se tira o teto.
- **O que eu esperava:** U pelo menos 0,90 e acurácia pelo menos 0,95. Com teto deu 0,950 e 0,972 (cumpre). Sem teto deu 0,843 e 0,920 (não cumpre). Pela regra de "comparável" que fixei (U a até 0,03 e acurácia a até 0,02 do Compendium), o MicrobeAtlas com teto fica por pouco de fora (0,033 e 0,0203).
- **Não é o marcador `-` nem o American Gut (contas sem teto):** sem as 3.948 corridas do projeto `-`, U sobe a 0,851. Sem os 3 projetos que o PRIME também tem, a 0,858.
- **A diferença está nas corridas, não nos projetos:** a fração de projetos de um sítio só é quase a mesma (95,1%, e 95,2% com teto, contra 96,2%). Os 91 projetos mistos têm 22,2% das corridas, e 7,3% com teto. No Compendium, 10 projetos têm 4,1%.
- **Instrumento:** com teto, U(sítio dado a família) é 0,036 e o MiSeq fica com 53,4% (sem teto, 0,075 e 44,0%). A família continua dizendo pouco do sítio. "Menos aninhada no projeto que no Compendium" vale só em parte: 93,0% dos projetos têm uma família só (Compendium 98,1%), mas as amostras nesses projetos são 74,1% sem teto e 90,3% com teto (Compendium 97,3%).
- **Só associação:** como no Compendium, vale dentro dos projetos que existem. Sem modelo, não há LOPO nem controle de estudo nessa base.
- **O nasal é fraco:** são 6.212 corridas em 30 projetos, e em só 13 deles o nasal é o sítio mais comum (recall 0,337). O rótulo vem de um único termo, `nose`.
- **Sobreposição:** 72,1% das corridas do Compendium estão no MicrobeAtlas, e o PRIME tem 3 projetos lá (o American Gut é 99,2% das corridas em comum). Fora o American Gut, ela poderia servir de teste independente do sítio corporal (inferência).
- **A próxima etapa depende dela:** baixar cerca de 4,2 GB (3,3 GB da tabela filtrada e 935 MB de taxonomia), instalar um leitor de HDF5 e sortear projetos, porque 431.854 corridas não cabem no treino desta máquina (inferência). Os modelos seriam os mesmos três: gênero bruto, PCA(32) e DEBIAS-M. A comparação com o Compendium tem de usar o mesmo teto por projeto (inferência).

> "On MicrobeAtlas I only checked the metadata: no OTU table downloaded and no model trained. With body site as the label, the project predicts the label a little less than it predicts region in the Compendium, and how much depends on sampling. With at most 200 runs per project in both databases, the uncertainty coefficient is 0.95 against 0.98. Using every MicrobeAtlas run it is 0.84, but the Compendium without its cap is 0.94, so most of that larger gap comes from how many runs the biggest projects contribute. The instrument family tells little about the site either way, 0.04 to 0.08. I have not trained anything yet to see what it means for the correction."

Números: README, seção "MicrobeAtlas stage 1: project × body site and instrument" (tabelas conferidas contra `.audit/microbeatlas_stage1_report.out.txt`) e a subseção "Like for like", com a conta do teto de 200 em `.audit/final_audit_cap_check.out.txt` e `.audit/final_audit_cap_bootstrap.out.txt`.

## Perguntas para fazer pessoalmente

A do MicrobeAtlas e a de parar no instrumento já foram por escrito no e-mail (junto com a das 10 dobras no PRIME). Se ela respondeu, pule essas duas.

- **MicrobeAtlas:** sigo para os modelos nessa base? Ela serviria como teste independente do sítio corporal ou como terceira base para os mesmos testes?
  > "Do you want me to run the models on MicrobeAtlas? It needs about 4.2 GB of downloads. I could use it as an independent test for body site, or as a third database for the same tests as PRIME and the Compendium."
- **Critério da correção por instrumento:** o limite que fixei (controle de instrumento cai pelo menos 0,02, região cai no máximo 0,01) é o que ela tinha em mente?
  > "Is the bar I fixed, a drop of at least 0.02 in the instrument control with at most 0.01 lost in region accuracy, the right one for this question?"
- **Se paramos no instrumento:** a correção por instrumento falhou, então paro aqui ou há outra forma que ela queira que eu teste?
  > "Correcting by instrument did not meet the criterion. Should I stop here on the instrument, or is there another way you would like it tried?"
- **A divisão:** de onde veio "39 de 93 estudos"?
  > "Where did the 39 of 93 split come from? I want to make sure we mean the same evaluation."
- **Próximo passo depois do PCA:** se o PCA faz o mesmo que os autoencoders, sigo com o PCA como representação base ou continuo com os autoencoders?
  > "Given that PCA does as well as the autoencoders, should I use PCA as the baseline representation from now on, or is there a reason to keep the autoencoders?"
- **DEBIAS-M:** vale ajustar a força de similaridade, com dobras aninhadas, ou paramos aqui?
  > "Is it worth tuning DEBIAS-M's similarity strength with nested folds, or should we stop here?"
- **Classes pequenas:** sigo com a contagem de estudos por classe e o peso por estudo?
  > "Should I look at the small classes next: count the studies behind nasal and lower airway, and try weighting by study instead of by class?"
