# Tarefas para o Claude Code — rodada 6 (reunião de 27/10/26)

Contexto: feedback da orientadora (Gail Rosen) e reunião de 27/10. Reunião curta marcada para
antes de 10/11. A rodada 5 está no README ("Round 5") e em `results_rounds_4_5.md`.

Regras de sempre: não alterar `validate.py`; scripts novos em `experiments/`; saídas em
diretórios próprios (`outputs/round6/`); figuras no estilo de `experiments/plot_round3_explainers.py`
(fundo branco, serif, título descritivo curto, sem conclusão no título). Toda afirmação nova no
README precisa vir com o número e o arquivo de onde saiu. Pipeline padrão não muda (96 estudos,
sem filtro de unassigned) a menos que a Tarefa 0 decida o contrário.

Ordem: 0 → 1 → 2 → 3 → 4 → 5 (rápidas) → 10 → 11 → 12 → 13 → 14 (extras) → 6 → 7 → 8 (precisam de
dados da Gail) → 9 (por último, usa tudo).

---

## Tarefa 0 — Pendências para confirmar com ela (não implementar antes)

Não decidir sozinho. Deixar o código parametrizado e registrar a pergunta no README.

1. **Filtro de unassigned.** Nas notas, o filtro de 70% "foi descartado", mas também "projetos
   com 30-40% ou mais unassigned serão excluídos". Confirmar corte e definição (`no_domain` vs
   `no_phylum`). A lista atual usa 40% de leituras sem filo (6 estudos, `low_quality_studies.csv`).
2. **Zero Firmicutes.** "Firmicutes não deve ser zerado" pode significar que zero Firmicutes não
   é critério de exclusão. Confirmar.
3. **PCR bias.** Ela disse que o modelo pode estar normalizando artefatos de bioinformática, e
   não viés de PCR. Hoje nada no pipeline corrige PCR bias. Confirmar o que "corrigir" significa
   (ver Tarefa 5).
4. **"Figura 4".** Confirmado em 02/11: é `fig_variance_by_taxon.png` (variação entre projetos),
   não a de Patescibacteria.
5. **"Denoising dos dados"** aparece duas vezes na lista. Assumido: o M2 e seus ajustes, não um
   método novo.

## Tarefa 1 — Excel com as bolinhas da figura 4 — FEITA em 02/11

`experiments/export_fig4_dots.py` → `outputs/round6/fig4_dots.xlsx`: uma linha por bolinha da
`fig_variance_by_taxon.png` (25 filos no painel da esquerda, 50 gêneros no da direita), a partir de
`outputs/variance_by_taxon.csv`, com aba "Notes". Recalculado: 150 fórmulas, 0 erros. Não refazer.

## Tarefa 2 — Excel dos táxons mais abundantes por body site

1. Por body site (6), os 10 filos e os 10 gêneros mais abundantes. Duas medidas lado a lado:
   média de abundância relativa por estudo (cada estudo pesa igual) e share de leituras
   agrupadas. Colunas: nº de estudos e de amostras do site, prevalência (% de estudos com o
   táxon), mediana entre estudos, desvio padrão entre estudos.
2. Excluir colunas `;__` e `Unassigned` dos rankings, mas mostrá-las numa linha à parte por site.
3. Saída: `outputs/round6/top_taxa_by_body_site.xlsx` (aba por rank + aba "Notes"). Fórmulas
   quando possível, como em `export_round3_workbook.py`.
4. Anotar na planilha o que a reunião comentou: Bacteroidota parece mais restrito ao intestino
   que Firmicutes, que aparece em vários sítios (conferir com os números antes de afirmar).

## Tarefa 3 — Projetos com mais de um body site

1. A partir de `project_by_site.csv` e `read_assignment_by_study.csv`, listar os estudos com
   2 ou mais body sites: nº de sítios, amostras por sítio, região, instrumento, país.
2. Saída: `outputs/round6/multisite_studies.csv`. Resumo no README: quantos estudos (hoje
   cerca de 1/3 dos 96 têm mais de um sítio; 65 têm um só), e quais sítios coocorrem.
3. Estes estudos são os que permitem separar efeito de estudo de efeito de body site. Rodar o
   study control e o LOPO só neles como análise descritiva, dizendo o nº de estudos.

## Tarefa 4 — País e continente

1. Mapear `Country` (metadados PRIME) para continente numa tabela explícita
   `outputs/round6/country_to_continent.csv`. Listar valores ausentes ou ambíguos (ex.: "Unknown").
   Não inventar país para amostras sem país.
2. Tabela por estudo: país, continente, nº de amostras, body sites. Distribuição de estudos e
   amostras por continente × body site.
3. Filtros em `config.yaml`: `countries` (lista) e `continents` (lista), default `null` (sem
   filtro). Com `null` os números atuais ficam iguais.
4. Testes: (a) predizer país e continente a partir dos perfis (como o study control) e comparar
   com a predição de estudo; (b) LOPO por país (deixar um país inteiro fora) em vez de por
   projeto, só onde cada body site mantém ≥ 5 grupos.
5. Alertar no README o que é confundido: país e estudo se confundem (muitos países têm um
   estudo só).

## Tarefa 5 — PCR bias (a definir na Tarefa 0)

Só começar depois da confirmação. Enquanto isso, preparar o diagnóstico:

1. Região da 16S (`Variable_Region`) e instrumento por estudo já estão em
   `read_assignment_by_study.csv`. Medir quanto da variância de cada filo é explicada por região
   depois de controlar body site (modelo linear ou η² parcial), com a ressalva de que região e
   estudo se confundem (V4 é dominado pelo American Gut Project).
2. Opções de correção a testar, cada uma comparada com o genus bruto em LOPO, gap e study
   control: (a) região como covariável do decoder do M2 (além do estudo); (b) restringir às
   regiões com ≥ 3 estudos (V4 e V3-V4); (c) normalização por região.
3. Registrar claramente que isso é correção de **viés de primer/região**, não de viés de PCR
   propriamente dito, e deixar a pergunta para ela.

## Tarefa 6 — Compendium (Blekhman Lab) com o autoencoder

**Bloqueada:** a Gail vai enviar o dataset e a OTU table. Não baixar por conta própria nem
juntar com o PRIME (pré-processamento diferente).

1. Quando chegar: inventário (`data_inventory.csv`): nº de amostras (~168.000), colunas de
   metadado disponíveis (região, país etc.), formato e taxonomia da OTU table.
2. Aplicar **a mesma análise** do original: M0 e M2 (mesma arquitetura, latente 32, MSE sobre
   log1p(contagem/profundidade × 10⁴)), mas com **país e região no lugar de projeto**
   (study control = predizer país/região; LOPO por grupo equivalente). Se não houver rótulo de
   body site, dizer que o LOPO de body site não pode ser medido e usar só o fingerprint.
3. Registrar o que a base tem e o que falta, numa tabela comparando PRIME × Compendium × a
   terceira base (tabela de documentação pedida por ela).
4. Rodar com 5 sementes pareadas e relatar em LOPO, gap, study control e macro-F1 juntos.

## Tarefa 7 — Artigo da Cell e outra base

1. Ler o artigo (`cell.com/cell/fulltext/S0092-8674(24)01430-2`) e resumir em ½ página: dados,
   metadados, taxonomia, o que dá para reaproveitar. Não afirmar nada que não esteja no texto.
2. A Gail vai mandar a apresentação dos alunos sobre a outra base. Quando chegar, aplicar a
   mesma análise da Tarefa 6. A outra base tem menos unassigned, sugerindo outro pipeline de
   bioinformática: não combinar com o PRIME.

## Tarefa 8 — Avaliar o artigo scDifformer (NAR 2026, gkag706)

1. Ler o PDF e listar: etapas de denoising, tipo de dado, métricas, e os métodos simples com que
   eles comparam.
2. Para cada etapa, dizer se se aplica ao nosso M2 (contagens de táxons, não single-cell) e qual
   seria o teste mínimo. Incluir uma linha sobre confiabilidade: método recente, citado uma vez
   (segundo a reunião), então decidir se vale seguir depois de comparar com os métodos simples.
3. Saída: `scdifformer_notes.md` com uma tabela método → aplica? → custo → teste.

## Tarefa 9 — Simplificar os resultados

A professora disse que o relatório está denso demais.

1. Nova versão curta, `resultados_curto.md` (máx. 2 páginas): uma pergunta por seção, um número
   principal, uma figura, uma frase de leitura. Detalhes ficam em `results_rounds_4_5.md`.
2. Sempre mostrar juntas as métricas (LOPO, macro-F1, gap, study control); a Gail disse que uma
   queda de 5% na acurácia geral pode ser válida se mostrada em várias métricas.
3. Correções a aplicar nesta versão:
   - M2 − genus bruto no LOPO é **−0,003 (p = 0,22)**, não uma melhora. O resultado é o study
     control −0,050 sem perda de LOPO. Dizer isso explicitamente.
   - Em toda tabela do Optuna: "LOPO nos 67 estudos de avaliação, treinando nos demais".
   - Explicar uma frase sobre o macro-F1 subir em todas as sementes (as sementes são as mesmas
     para A, B e M2, e a comparação é pareada), e conferir que o cálculo está certo antes de afirmar.
   - Mean × SD: ajustar curva (potência/quadrática) além da reta em `variance_by_taxon.py` e
     reportar R² de cada uma.
   - Eukaryota: ela tratou como contaminação humana (mitocôndria). Os dados indicam 18S do
     hospedeiro pelos primers V4, não mitocôndria (SILVA 138 classifica mitocôndria dentro de
     Bacteria). Mostrar a tabela por região e deixar a pergunta.
   - O filtro de 70%: registrar que ela considerou que não melhorou e foi descartado.
4. Regerar as figuras da rodada 5 (`outputs/round5/` está vazia neste computador): rodar
   `plot_round5_autoencoder.py`, `variance_by_taxon.py`, `patescibacteria_by_study.py` e conferir
   `fig_optuna_pareto.png`.

---

## Análises extras (a Gail pediu: "veja o que mais você gostaria de acrescentar")

Inspiradas no resumo dos alunos (Ruby Zheng, Vincent Chen: `EESI summary week 1-3.pdf`) e nas
lacunas da nossa análise. Todas com o mesmo random forest e a mesma validação (`validate.py`),
5 sementes pareadas, e LOPO, macro-F1, gap e study control sempre juntos. Ordem de prioridade:
10 → 11 → 12 → 13 → 14. Os alunos somam quatro grupos de unassigned por projeto; usar a nossa
definição por leituras (`read_assignment_by_study.csv`), não a deles.

## Tarefa 10 — Profundidade de sequenciamento como confundidor

1. Por amostra: profundidade total (`X.sum(axis=1)`). Usar `depth_by_project.csv` como ponto de
   partida.
2. **Impressão digital de profundidade:** predizer o estudo (87 estudos com ≥ 40 amostras) só com
   log10(profundidade) e, separado, com log10(profundidade) + região + instrumento. Comparar com
   o acaso (1/87). Fazer o mesmo para body site.
3. **LOPO sem amostras de baixa profundidade:** corte de 5.000 reads por amostra (o dos alunos) e
   também 1.000 e 10.000. Reportar quantas amostras e estudos saem e se algum body site cai abaixo
   de `min_projects_per_site`.
4. Fração de amostras com < 5.000 reads por estudo (tabela e figura simples), marcando os estudos
   de baixa qualidade.
5. Saída: `outputs/round6/depth_confounder.csv` e resumo no README.

## Tarefa 11 — Filtro de prevalência (condição E da ablação)

Os alunos acharam que ~84% das entradas taxonômicas aparecem em 0-1% das amostras. Testar se os
táxons raros carregam o fingerprint de estudo.

1. Prevalência por táxon **em estudos** (nº de estudos em que o táxon aparece) e **em amostras**.
   Reaproveitar `vocab_audit.py`.
2. Condição E: manter só táxons presentes em ≥ k estudos (k = 2, 3, 5, 10), em filo e gênero. Uma
   segunda variante: presentes em ≥ 1% das amostras.
3. Para cada k: nº de colunas, share de leituras removidas, LOPO, macro-F1, gap e study control,
   contra A e B (5 sementes). Também E + B (sem `;__` e sem táxons raros).
4. Um táxon que só aparece em 1 estudo não pode ajudar na generalização entre estudos, mas pode
   identificar o estudo. Dizer isso no README se os números confirmarem.
5. Saída: `outputs/round6/prevalence_filter.csv`.

## Tarefa 12 — Diversidade alfa por estudo e body site

1. Por amostra: riqueza (nº de táxons com contagem > 0), Shannon e Pielou, em filo e em gênero,
   excluindo as colunas `;__` e `Unassigned`. Dizer a convenção usada (Shannon pelo log natural,
   amostras rarefeitas ou não). A fórmula do slide dos alunos tem erro de notação; usar a
   definição padrão, H = −Σ p_i ln p_i, Pielou = H / ln(riqueza).
2. Por body site: média e SD entre estudos; η² de body site sobre as médias (estudo, body site),
   como em `abundance_by_body_site.py`. Dizer quanto da diversidade é de body site e quanto de
   estudo.
3. A diversidade depende da profundidade; repetir com amostras rarefeitas a uma profundidade
   comum (ex.: 5.000 reads) para separar as duas coisas.
4. Study control usando só (riqueza, Shannon, Pielou) como features, para ver quanta impressão
   de estudo está só na diversidade.
5. Figura: diversidade por body site, uma bolinha por (estudo, body site) com ≥ 5 amostras, no
   estilo da `fig_patescibacteria.png`. Saída: `outputs/round6/alpha_diversity.csv`.

## Tarefa 13 — Método simples de correção de batch como comparação

A Gail quer comparar o M2 com métodos mais simples (e decidir se vale seguir o scDifformer).

1. Baselines, todos aplicados aos mesmos dados e avaliados com o mesmo LOPO e study control:
   (a) centralizar cada táxon pela média do estudo em log1p(abundância relativa);
   (b) CLR por amostra, seguido de (a);
   (c) MMUPHin ou ComBat-seq (se instalar sem conflito; se não, ComBat em log1p).
2. **Cuidado com vazamento:** a correção de batch usa o estudo da amostra de teste. Rodar como no
   pré-treino transdutivo do M2 (vê as contagens e os ids de estudo, nunca os rótulos de body site)
   e dizer isso. Um estudo novo no mundo real não teria média para centralizar.
3. Tabela: genus bruto, B, M0, M2 e cada baseline com LOPO, macro-F1, gap e study control.
4. Saída: `outputs/round6/batch_baselines.csv`.

## Tarefa 14 — Controles negativos e transformação composicional

1. **Regressão logística** (L2, `class_weight=balanced`, entrada CLR) no lugar do random forest,
   com o mesmo LOPO. Se a logística generaliza igual ou melhor, o random forest não está só
   memorizando estudos.
2. **Embaralhar body site dentro de cada estudo** (mantém a composição por estudo, destrói a
   relação com o sítio) e rodar o LOPO. Esperado: ~acaso (1/6 = 0,167). Se ficar acima, há
   vazamento.
3. **Random forest com CLR** contra contagens brutas, para isolar o efeito da transformação do
   efeito do autoencoder (o Optuna mostrou que entradas relativas baixam o study control).
4. Saída: `outputs/round6/negative_controls.csv`.

## Tarefa 15 — Tamanho do resumo do autoencoder nas outras bases (pedido pela Gail em 03/11)

**Pedido dela:** rodar os autoencoders com resumos de 16, 32, 64 e 128 números **nas outras bases**
(Compendium e curatedMetagenomicData), para comparar as tendências com as da PRIME. Na PRIME
(rodada 5): latente 16 → LOPO 0,638 (3 sementes), 32 → 0,623 (5), 64 → 0,614 (3); a impressão
digital quase não muda (0,843 / 0,847 / 0,837). Falta 128 na PRIME.

1. Latentes 16, 32, 64 e 128, M0 e M2, 5 sementes pareadas com o gênero bruto (A), em **Compendium
   e curatedMetagenomicData** (prioridade) e, para completar a curva, 128 na PRIME. O 32 já existe
   nas três bases (rodada 6); reaproveitar, sem rodar de novo.
2. Ajustar as camadas para o latente não ser maior que a camada anterior (para 128: 4.593 → 512
   → 256 → 128; manter 4.593 → 512 → 128 → 32 para os demais, registrar a arquitetura de cada um).
   Nas bases com menos táxons (curated: 555), registrar também a arquitetura usada.
3. Critério fixado antes de rodar e escrito no README: um tamanho é bom se o LOPO ficar ≥ o do
   gênero bruto (diferença pareada não negativa em ≥ 4 de 5 sementes) e o study control cair.
4. Reportar, para cada base, tamanho e modelo: acurácia balanceada, F1 macro **e micro**,
   precisão e revocação (pedido da Gail; ver Tarefa 16), study control e o recall por body site
   (pele em destaque no curated).
5. Saída: `outputs/round6/latent_size/` e uma figura simples (acerto e impressão digital contra o
   tamanho do latente, uma linha por base).
6. Tempo estimado, a partir dos tempos da rodada 7: cerca de 16 min por semente (M0 + M2) no
   Compendium, então 3 tamanhos novos × 5 sementes ≈ 4 h; o curated é mais rápido. Rodar com os
   pontos de verificação (checkpoint) já usados nos outros scripts.

## Tarefa 16 — Métricas completas (03/11)

Acurácia balanceada, F1 macro e micro, precisão e revocação, para A, M0 e M2 nas três bases. Hoje
reportamos acurácia balanceada e F1 macro. Sem alterar `validate.py`: calcular a partir das
predições, em um script novo, e salvar a matriz de confusão por base.

## Tarefa 17 — Seleção de características (03/11)

Gail: o nível de gênero tem características demais. Testar a remoção de ruído:
1. Corte de abundância (ex.: remover táxons abaixo de 0,01%), nas três bases.
2. Junta-se à Tarefa 11 (filtro de prevalência por estudos). Comparar os dois cortes.
3. O objetivo é reduzir a impressão digital e **melhorar** o acerto, o que é difícil; reportar os
   dois números juntos, com 5 sementes pareadas.

## Tarefa 18 — Mascaramento no autoencoder (03/11)

Gail disse que pode ajudar. Já testado na rodada 7 com 15%: PRIME −0,004 (M0) / −0,002 (M2);
curated +0,009 / +0,008; Compendium +0,017 / +0,008; impressão digital sobe nas 6 comparações.
Novo teste: frações de 5%, 15% e 30%; combinar com a Tarefa 17 e com o latente 16; nas três bases.

## Tarefa 19 — Amostras extremas (03/11)

Pesquisar por que se removem amostras extremas e como aplicar (ver a Tarefa 10 e o método 3 do
`scdifformer_notes.md`). As amostras de baixa qualidade da PRIME podem atrapalhar o autoencoder
(observação da Gail). Contar o que o corte remove por projeto, antes de rodar.

## Tarefa 20 — Revisar a tabela Excel antes da próxima reunião (03/11)

Rever `outputs/round6/fig4_dots.xlsx` (uma linha por bolinha do gráfico de variância) e
`datasets_comparison.md` com a Gail antes da próxima call.

---

Entrega ao fim: README atualizado ("Round 6"), os dois Excel, as tabelas das tarefas 10 a 20,
`resultados_curto.md` e e-mail curto para a Gail antes da reunião seguinte (a de 17/11 pode mudar
de horário; ver o aviso do estágio).
