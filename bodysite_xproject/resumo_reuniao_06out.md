# Resumo para a reunião de 6/10, 10:30 Eastern (11:30 Brasil)

> Substitui os resumos antigos (`resumo_reuniao_amanha.md`, `resumo_reuniao_terca.md`), que
> ainda dizem "~3x". Não use essa frase.

## 0. O que ela já recebeu por e-mail (não precisa repetir)

O e-mail final já explica os três gráficos antigos, descreve os cinco novos, traz os estudos sem
Firmicutes e o primeiro teste de deep learning, e já faz as três correções (3×, +0,006 e
Lachnospiraceae). A reunião serve para **tirar dúvidas, apresentar o que ficou de fora e pegar as
decisões dela**.

**Numeração:** no e-mail usei a numeração dela.

| no e-mail | arquivo antigo | o que é |
|---|---|---|
| Fig. 1 | `fig3_ablation_deltas` | ablação (B, C, D) |
| Fig. 2 | `fig5_rank_comparison` | desempenho por rank |
| Fig. 3 | `fig8_genus_study_vs_bodysite` | Prevotella e gêneros intestinais |

Cuidado: num outro e-mail ela chamou o gráfico de sítio único (`fig2_confound_body_sites`) de
"figure 2", por causa do nome do arquivo. Se ela disser "figure 2", confirme qual é.

**Anexos enviados** (pasta `outputs/round3/email_attachments/`):

| anexo | pedido de origem |
|---|---|
| `how_the_scores_split_the_data` | reunião: como funcionam LOPO, mixed k-fold e study control |
| `bacteroidetes_by_number_of_body_sites` | e-mail dela: "plot Bacteroidetes instead of Patescibacteria" |
| `abundance_by_body_site` | reunião: o gráfico por body site em vez de por estudo |
| `ablation_sets_and_scores` | **não foi pedida**; apoio para explicar unassigned vs spurious (seção 6) |
| `scores_by_rank_redrawn` | reunião: mesma dúvida dos métodos, na figura por rank |
| `phyla_rankings_and_study_quality.xlsx` | reunião: top 25 filos (TF-IDF e permutation); estudos sem Firmicutes |

## 1. Roteiro sugerido

1. Perguntar se ela leu o e-mail e se ficou alguma figura sem entender. Começar pelas dúvidas
   dela.
2. Apresentar o que **não** está no e-mail: filos vs protocolo (seção 3) e o detalhe dos estudos
   de baixa qualidade (seção 2).
3. Discutir o deep learning (seção 5): o que fazer a seguir.
4. Pegar as decisões dela (seção 7).

## 2. Estudos de baixa qualidade (no e-mail só o resumo)

- O study control quase não muda sem os 6 estudos (filo 0,821 → 0,820; gênero 0,896 → 0,898).
  Eles não concentram a impressão digital de estudo; são só 1,5% das amostras.
- **Detalhe que não está no e-mail:** o pequeno ganho no LOPO (+0,003 em filo, +0,008 em gênero)
  vem de não **testar** nesses estudos, e não de não treinar com eles. Separado com uma condição
  extra: treina com todos, testa só nos 86 bons.
- Excluí-los junto com B dá o menor gap em filo (0,150) e o maior LOPO em gênero (0,634).

## 3. Filos vs protocolo (NOVO, não está no e-mail)

Responde a duas frases do resumo da reunião passada.

- **"Proteobacteria pode ser artefato":** nenhum dos 16 testes (Gut e Oral × região variável e
  instrumento) sobrevive à correção para múltiplos testes. Dentro do mesmo body site, não há
  evidência de que a abundância dos grandes filos dependa do protocolo.
- **"Firmicutes lidera por ter a maior amplitude":** amplitude e importância se correlacionam
  (ρ = 0,69), mas controlando pela abundância média a correlação some (ρ parcial = −0,11).
  Firmicutes é importante por ser abundante, não por variar mais.
- Ressalva: região variável e laboratório andam juntos (cada estudo usa uma só região), então
  não achar efeito não prova que não há viés.
- Figura, se ela quiser ver: `outputs/round3/fig_phylum_vs_region.png`.
- *"I checked whether the big phyla depend on the sequencing protocol within the same body site.
  None of the 16 tests survives correction. And Firmicutes ranks first because it's the most
  abundant phylum, not because it varies the most: once abundance is accounted for, range no
  longer predicts importance."*

## 4. Ablação e importância por família (já no e-mail; números para ter à mão)

| B − A, média ± desvio entre sementes | filo (5 sementes) | gênero (3) |
|---|---|---|
| LOPO | +0,003 ± 0,002 | +0,002 ± 0,002 |
| gap | −0,027 ± 0,002 | −0,015 ± 0,003 |
| study control | −0,034 ± 0,001 | −0,026 ± 0,001 |

- Robusto: gap e study control caem em todas as sementes. Não robusto: o ganho no LOPO.
- **Prevotella** é irrelevante para body site, não redundante: embaralhar os clados juntos não
  custa nada. O mesmo para Parabacteroides, Campylobacter e Fusobacterium.
- **Lachnospiraceae** é redundante: cada gênero sozinho dá zero, mas a família inteira vale 5,7
  pontos de acurácia.
- Para identificar o estudo é o contrário: o sinal fica em gêneros individuais.

## 5. Deep learning (já descrito no e-mail; aqui, para a discussão)

Critério escrito antes de rodar: só vale se o study control cair **sem** o LOPO cair junto.

- **Adversário:** apagou o estudo (control 0,62) e o body site junto (LOPO 0,43). Como 2/3 dos
  estudos têm um único body site, estudo e sítio são quase a mesma informação.
- **Decoder condicionado no estudo (estilo scVI):** study control cai 5 pontos, o dobro do que B
  consegue, e o LOPO fica igual dentro do ruído.
- ~4,5 min por modelo em CPU. O limite é dado, não computação: a PRIME tem ~650× menos amostras
  que o scDifformer.
- Uma rodada só, sem barras de erro. Apresentar como primeira versão.

**Próximos passos possíveis, para propor:**
- Repetir o scVI com várias sementes e no gênero completo.
- Pré-treinar com mais amostras sem rótulo (ela disse na reunião passada que dá para conseguir
  mais amostras, menos bem rotuladas).
- Ver o que o modelo aprendeu (ela falou da importância da interpretabilidade): quais gêneros o
  decoder associa a cada estudo.

## 6. Se ela perguntar da tabela da ablação (`ablation_sets_and_scores`)

Ela não pediu essa figura. Na reunião ela perguntou como você separou o "unassigned" do
"spurious" e ficou com dúvida na condição C; a figura foi feita para responder a isso. É gerada
pelo matplotlib (`experiments/plot_round3_explainers.py`), mas é um esquema com caixas e texto,
não um gráfico com eixos.

- **Caixa azul (unassigned):** 4 colunas em que a classificação não chegou ao filo, 3% das
  leituras. Escolhidas só pelo nome (terminar em `;__`), sem modelo.
- **Caixa laranja (spurious):** 10 filos pelo menos 5× mais importantes para o estudo do que para
  o body site, 0,4% das leituras. Escolhidos pela permutation importance.
- **Asterisco:** "Bacteria, unclassified at phylum" está nos dois grupos.
- **Tabela:** valores absolutos de cada condição. Mostra que em B o gap cai porque o mixed cai
  (0,685 → 0,660), não porque o LOPO sobe.
- *"I made this one to answer your question about how the two sets are defined. The table shows
  the actual scores instead of the changes, so you can see that in B the gap shrinks because the
  mixed score drops, not because LOPO goes up."*

## 7. Decisões para pedir a ela

1. Tirar as colunas `;__` (condição B) deve virar padrão do pipeline?
2. Excluir os 6 estudos de baixa qualidade por padrão, ou só como análise de sensibilidade?
3. Seguir com a linha scVI? Com quais próximos passos (seção 5)?
4. Algum ângulo de publicação em mente? O material até aqui: vazamento do proxy comprovado,
   ablação com resultado negativo limpo, TF-IDF como validação independente, Prevotella vs
   Lachnospiraceae, e o primeiro resultado do scVI.

## 8. Se ela perguntar

- **"Isso já é significativo?"** A queda do gap e do study control com B, sim (robusta em todas
  as sementes). O ganho no LOPO, não.
- **"Por que o adversário falhou?"**
  - **Como ele funciona:** o autoencoder comprime cada amostra num conjunto pequeno de números.
    Uma segunda rede, o adversário, tenta adivinhar o estudo a partir desses números, e o
    autoencoder é treinado para fazer o adversário errar. A ideia é que só sobre o que não
    denuncia o estudo.
  - **Por que isso apaga o body site:** 65 dos 96 estudos (dois terços) coletaram um único body
    site. Nesses estudos, saber o body site já entrega boa parte da resposta: se a amostra é
    oral, ela só pode vir de um dos estudos que coletaram boca. Para o adversário errar, o
    autoencoder precisa esconder tudo o que separa um estudo do outro, e o body site é uma das
    pistas mais fortes. Então ele apaga o body site junto com o ruído técnico.
  - **O que os números mostram:** o study control caiu para 0,62, mas o LOPO caiu para 0,43
    (com as features brutas de gênero ele é 0,62). Ou seja, o modelo "esqueceu" o estudo à custa
    de esquecer a biologia, que é exatamente o que o critério de sucesso proibia.
  - **Por que o scVI não tem esse problema:** ele não obriga os números comprimidos a esconder o
    estudo. Ele entrega o estudo diretamente ao decoder, então os números comprimidos só deixam
    de carregar a parte que o rótulo do estudo já explica. O body site continua útil para
    reconstruir a amostra e fica. Por isso o study control cai menos (5 pontos), mas o LOPO não
    cai.
  - **O que isso ensina:** com dados confundidos assim, "apagar tudo sobre o estudo" é agressivo
    demais; o método precisa modelar o efeito do estudo, não apagá-lo. Ideias ainda não
    testadas: um adversário que tenta adivinhar o estudo **dentro do mesmo body site**, ou um peso
    menor para a perda do adversário.
  - *"Two thirds of the studies sampled a single body site, so body site is one of the strongest
    clues to which study a sample came from. To fool the adversary, the encoder had to remove it
    along with the technical noise: study control dropped to 0.62, but LOPO dropped to 0.43,
    against 0.62 with the raw genus features. The scVI-style version avoids this because it
    gives the study to the decoder instead of forcing the representation to hide it."*
- **"Quantos gêneros importam para body site?"** 119 com importância individual positiva (de
  4.593). Por família o quadro muda, como em Lachnospiraceae.
- **"Por que os estudos sem Firmicutes são quatro e não cinco?"** O quinto (MILKM-RU-2024) é de
  leite materno, que não está entre os 6 body sites modelados.
