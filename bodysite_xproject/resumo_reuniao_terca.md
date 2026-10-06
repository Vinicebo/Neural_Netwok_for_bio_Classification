# Resumo para a reunião de terça, 10:30 EST (11:30 Brasil)

> Ela já recebeu por e-mail as respostas escritas para todas as perguntas abaixo, então não
> precisa reexplicar do zero. O objetivo desta call é aprofundar nos pontos que ela sinalizou
> como abertos, principalmente o Prevotella (ela disse estar "a little concerned that it's
> not working how I would expect") e a questão de samples vs. features.

---

## 0. Abertura

- Confirmar que o e-mail chegou e que as figuras (Fig. 1/2/3 + os 2 extras) fizeram sentido.
- Agenda dela, na ordem que ela mandou: Fig. 1 (LOPO/ablação) → Fig. 2 (accuracy por rank) →
  Fig. 3 (Prevotella, ela quer discutir) → hipótese de sítio único → TF-IDF → samples vs.
  features → scDifformer.

## 1. LOPO e Fig. 1 (ablação) — já respondido por e-mail, reforçar ao vivo

- LOPO = leave-one-project-out: treina em todos os estudos menos um, testa só no que ficou de
  fora, repete para cada estudo, junta as predições. É a métrica "honesta" porque o modelo
  nunca viu o estudo em que está sendo testado.
- **Unassigned** = estrutural (bins sem nome de táxon, tipo `d__Bacteria;__`), achado só
  procurando o padrão no nome da coluna.
- **Spurious** = data-driven (razão importância-para-estudo / importância-para-body-site ≥ 5,
  via permutation importance).
- Resultado: só remover unassigned ajudou (LOPO 0.497→0.503, gap 0.188→0.158). Remover os
  espúrios piorou. Ou seja, a correção simples resolve só ~1/6 do problema.

## 2. Fig. 2 — accuracy por rank

- Confirmar: sim, "study control" é a acurácia de um classificador treinado só para adivinhar
  o estudo de origem.
- Mixed k-fold = validação cruzada padrão que mistura amostras do mesmo estudo em treino e
  teste (vaza informação de propósito, serve de teto).
- Gap = mixed − LOPO, mede o quanto o modelo depende de saber o estudo.
- Resultado: gênero ganha 25% em LOPO vs. só 9% em study control, saindo de filo. Body site
  ganha ~3x mais que o fingerprint com a resolução.

## 3. Fig. 3 (Prevotella) — PONTO PRINCIPAL, ela quer se aprofundar aqui

- O que os dados mostram: `Prevotella` e `Prevotella_9` ficam nos ranks 19 e 21 de 4593 para
  identificar ESTUDO, mas quase no fim do ranking para identificar BODY SITE (4471 e 2285).
  `Prevotella_7` e `Alloprevotella` fazem o oposto (ranks 62 e 13 para body site).
- **Por que ela pode estar certa em desconfiar:** Prevotella é um gênero MUITO estudado em
  microbioma, tem literatura forte ligando subgrupos a dieta/geografia/enterótipo. Faz sentido
  biológico ele variar por população (=estudo) tanto quanto por body site. Não é óbvio que
  isso seja um artefato, pode ser biologia real de população confundida com estudo.
- **A ressalva que já mandei, repetir:** rank baixo em body site não prova irrelevância, pode
  ser redundância (outro Prevotella_X correlacionado carrega o mesmo sinal).
- **O que eu NÃO fiz ainda e ela pode perguntar:** não chequei se os subgrupos de Prevotella
  estão correlacionados entre si (se sim, a "irrelevância" de Prevotella_9 pra body site pode
  ser porque Prevotella_7 já carrega a mesma informação). Não tenho essa resposta pronta,
  dizer isso direto em vez de especular.
- **Pergunta para fazer a ela:** o que especificamente parece "não estar funcionando como
  esperado"? Ela esperava Prevotella_9 e Prevotella também serem bons para body site (não só
  Prevotella_7/Alloprevotella)? Vale deixar ela detalhar a preocupação antes de tentar
  responder.

## 4. Hipótese de sítio único — já respondida, é só confirmar metodologia

- Agrupei os 96 estudos por nº de body sites (65 com 1, 31 com ≥2).
- Testei correlação de Spearman (nº de sítios × abundância média) e Mann-Whitney (grupo 1 vs.
  grupo ≥2) para os 3 filos.
- Nenhum resultado significativo (p entre 0.22 e 0.72). Hipótese não se sustentou.

## 5. TF-IDF — ela levantou um ponto interessante sobre "noise parameter"

- Spearman ρ = 0.60 entre TF-IDF e permutation importance.
- O ponto dela ("high noise parameter mais indicativo de estudo do que de body site"): bate
  exatamente com o achado de Proteobacteria, presente nos 96 estudos (IDF = 0, TF-IDF cego a
  ele), mas 2º mais importante pro modelo identificar o estudo. A variação não é "presença",
  é "quantidade" — sinal de viés de amplificação por protocolo, não contaminação.

## 6. Samples vs. features — pergunta em aberto, ainda sem resposta fechada

- Temos 52.826 amostras PRIME no total, mas só 47.382 são utilizáveis para o body-site task
  (depois do filtro de elegibilidade por nº de estudos por site).
- scDifformer: 34,2 milhões de CÉLULAS (não amostras/espécimes), então a comparação direta de
  escala é enganosa, unidades diferentes.
- Se seguíssemos o approach de duas etapas deles, o pré-treino não precisaria de rótulo de
  body site, só da tabela de contagem. Em teoria dá pra usar as 52.826 (ou mais, puxando mais
  da PRIME) sem exigir bom rótulo.
- Mesmo assim, provavelmente ficamos 2-3 ordens de grandeza abaixo da escala deles. Não afirmei
  que é viável, só que meça algo, não é uma resposta fechada — deixar isso claro pra ela.

## 7. scDifformer — contexto de fundo se ela quiser voltar nisso

- Vocabulário: 134 táxons em filo, 4593 em gênero, vs. 23.698 genes deles. Só gênero dá
  "contexto" suficiente pra um modelo tipo transformer (mediana de 88 táxons não-zero por
  amostra em gênero, contra 8 em filo).
- Compute deles: 34,2M células, 64-72 A100 por ~185h total. Fora do nosso alcance direto.

## 8. Perguntas que ela pode fazer

- **"Prevotella_9 é irrelevante pra body site então?"** → Não necessariamente, pode ser
  redundância com Prevotella_7. Não testei isso ainda, é um bom próximo passo.
- **"Isso já é publicável?"** → O material já dá: vazamento comprovado, ablação com resultado
  negativo limpo, TF-IDF como validação independente, mecanismo de detecção exclusiva. Falta
  decidir o ângulo.
- **"Vale a pena tentar o método do scDifformer mesmo com poucas amostras?"** → Ainda não sei,
  é a pergunta em aberto da seção 6. Proponho isso como próximo passo de investigação, não
  como decisão de hoje.

## 9. O que eu ainda não fiz (não inventar que já foi feito)

- Não testei correlação entre os subgrupos de Prevotella entre si.
- Não testei correlação entre erro do LOPO e região variável por estudo.
- Não rodei nenhum protótipo de modelo aprendido (autoencoder/difusão) ainda.
- Não tenho uma resposta fechada sobre viabilidade de samples para o approach do scDifformer,
  só medi o lado de features/vocabulário.
