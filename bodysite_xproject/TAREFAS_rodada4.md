# Tarefas para o Claude Code — rodada 4 (antes da reunião de 6/10)

Contexto: as entregas da reunião de 22/09 que eram só descritivas já foram feitas e estão em
`outputs/round3/` (fig2 por body site com Bacteroidota, planilha top-25 TF-IDF vs permutation,
estudos de baixa qualidade, figuras explicativas). Ver a seção "Round 3" do README.
O que sobra exige **retreino** ou é trabalho novo. Não alterar `validate.py`; scripts novos em
`experiments/`; saídas em diretórios próprios para não sobrescrever nada.

Ordem: 0 → 1 → 2 → 3 → 6 → 4 → 5.

---

## Tarefa 0 — Rerodar e conferir tudo o que foi feito na rodada 3

Os resultados da rodada 3 foram gerados fora do Claude Code. Rerodar tudo no ambiente do repo,
nesta ordem, e conferir contra os valores esperados abaixo. Não editar os scripts para "fazer
bater": se algum número divergir, reportar a diferença e a causa provável (versão do sklearn,
cache da PRIME etc.).

```bash
python experiments/low_quality_studies.py --config config.yaml
python experiments/abundance_by_body_site.py --config config.yaml
python experiments/export_round3_workbook.py
python experiments/plot_round3_explainers.py
```

Depois, rodar `scripts/recalc.py` da skill de xlsx (ou abrir no LibreOffice) na planilha para
confirmar que as 337 fórmulas calculam sem erro, e abrir as 4 figuras para checar rótulos.

| saída | valor esperado |
|---|---|
| `low_quality_studies.csv` | 6 estudos: CFCOP-DE-2024 (96,3% unassigned), SABS-KR-2023 (87,1%), CHDH-CN-2024 (81,6%), CORE-US-2025 (63,6%), HFOR-CN-2024 (61,3%), CFNS-DE-2025 (39,6%, zero Firmicutes, mediana de 1.703 leituras) |
| `low_quality_reference.json` | gut nos outros estudos: Firmicutes 0,399, Bacteroidota 0,292, unassigned 0,0248; 699 de 47.382 amostras sinalizadas; mediana por estudo 0,07% unassigned |
| `abundance_by_body_site_summary.json` | 138 pares (estudo, body site); nível de estudo com Bacteroidota: ρ = −0,09 (p = 0,39), Mann-Whitney p = 0,34; menor p dentro de body site = 0,03 (Firmicutes, Oral); 12 comparações testadas |
| η² do body site (recalcular a partir de `abundance_by_study_and_site.csv`, sem os estudos de baixa qualidade) | Firmicutes 0,13, Proteobacteria 0,14, Bacteroidota 0,32; Gut Firmicutes de 16% a 86% |
| planilha, aba "Top 25" | 1º Firmicutes (ranks 1 e 1), 2º Actinobacteriota (4 e 5), 3º Unassigned (2 e 8) |
| planilha, aba "Disagreements" | Proteobacteria: TF-IDF 126, permutation 2 |
| `fig3b_ablation_feature_sets.png` | A: LOPO 0,497 / mixed 0,685 / gap 0,188 / controle 0,821; B: 0,503 / 0,660 / 0,158 / 0,787 |
| gênero, `outputs_genus/spurious_taxa_candidates.csv` | 120 gêneros com importância positiva para body site, 393 para estudo |

Também acrescentar o cálculo do η² ao `abundance_by_body_site.py` (hoje ele só foi feito à mão)
e salvar no JSON de resumo. A tabela de referência "gut nos outros estudos" na aba
"Low-quality studies" está fixa no código de `export_round3_workbook.py`: passar a lê-la de
`outputs/low_quality_reference.json`. As tarefas 1–3 e 6 são necessárias para o dia 6; 4 e 5 podem
ficar como "primeira versão" se o tempo apertar (dizer isso no README, não esconder).

---

## Tarefa 1 — Rerodar sem os 6 estudos de baixa qualidade (sensibilidade)

Ela levantou na reunião que estudos com >40% de leituras unassigned podem ser de baixa
qualidade e distorcer os extremos. Os 6 estudos estão em `outputs/low_quality_studies.csv`:
CFCOP-DE-2024, SABS-KR-2023, CHDH-CN-2024, CORE-US-2025, HFOR-CN-2024 (>40% unassigned) e
CFNS-DE-2025 (zero Firmicutes, 39,6% unassigned). Juntos: 699 de 47.382 amostras.

**Script novo: `experiments/exclude_low_quality.py`**
1. Ler a lista de BioProjects do CSV (não hardcodar). Excluir essas amostras **depois** do filtro
   de elegibilidade de `main.py`, e reaplicar `audit_design` (um body site pode cair abaixo de
   `min_projects_per_site`; reportar se acontecer).
2. Rodar `lopo`, `mixed_cv_baseline` e `project_control` de `validate.py` em **filo e gênero**,
   condições: (a) todos os estudos, (b) sem os 6. Mesma semente e hiperparâmetros.
3. Também rodar (b) combinado com a condição B da ablação (sem as colunas `;__`), porque a
   pergunta natural é se os dois efeitos se sobrepõem (os estudos ruins são justamente os que
   têm muito unassigned).
4. Saída: `outputs_lowq/summary.csv` com `rank, condition, n_studies, n_samples, lopo_balacc,
   lopo_macro_f1, mixed_baseline, gap, study_control_acc` + F1 por classe (das matrizes de
   confusão) em `outputs_lowq/per_class_f1.csv`.
5. Critério de leitura (escrever no README): se o gap e o controle de estudo caem bem mais do
   que na ablação B, a "impressão digital" estava concentrada nesses estudos. Se quase nada muda,
   eles são raros demais (1,5% das amostras) para explicar o efeito de estudo.

## Tarefa 2 — Barras de erro para A vs B (várias sementes)

Os deltas da ablação (+0,006 no LOPO) vêm de uma única rodada com semente fixa. Ela vai
perguntar se é significativo.

1. Rodar A (todas as features) e B (sem `;__`) em **filo** com 5 sementes do RF
   (`random_state` 0–4). No LOPO a partição é fixa (um estudo por vez); só a semente do RF muda.
   No mixed 5-fold e no study control, variar também a semente da partição.
2. Reportar média ± desvio para LOPO, mixed, gap e study control, e a diferença pareada B − A por
   semente (mesma semente nas duas condições). Saída: `outputs_seeds/ablation_seeds.csv`.
3. Se der tempo, repetir em gênero com 3 sementes; se não der, dizer no README.
4. Frase de conclusão no README: a diferença B − A é maior que a variação entre sementes ou não.

## Tarefa 3 — Proteobacteria e Firmicutes: artefato de protocolo?

Do resumo da reunião: Proteobacteria aparece nos 96 estudos e pode ser artefato; Firmicutes é o
primeiro no ranking de estudo porque tem a maior amplitude entre estudos.

**Script novo: `experiments/phylum_vs_protocol.py`** (descritivo, sem retreino)
1. Por estudo: abundância relativa média de cada filo (amostras elegíveis). Juntar
   `Variable_Region`, `Instrument`, `Sequencing_Type`, `Primer_Cut` dos metadados da PRIME
   (moda por estudo).
2. Para Firmicutes, Proteobacteria, Bacteroidota e Actinobacteriota: Kruskal-Wallis da
   abundância por estudo contra `Variable_Region` e contra `Instrument`, **estratificado por body
   site** (pelo menos Gut e Oral, onde há estudos suficientes), para não confundir protocolo com
   sítio. Correção para múltiplos testes.
3. Para os 134 filos: desvio-padrão e amplitude (máx − mín) da média por estudo; correlação de
   Spearman entre essa amplitude e o rank de permutation importance para estudo
   (`outputs/tfidf_vs_permutation.csv`). Testa diretamente a frase "Firmicutes ranks highest
   because it has the widest range".
4. Saídas: `outputs/phylum_vs_protocol.csv`, `outputs/phylum_spread_vs_importance.csv`, uma
   figura `outputs/round3/fig_phylum_vs_region.png` no **mesmo estilo neutro** de
   `experiments/plot_round3_explainers.py` (fundo branco, serif, título descritivo curto, sem a
   conclusão no título).
5. Ressalva obrigatória no README: região variável e laboratório estão confundidos entre si
   (cada estudo usa uma região), então uma associação não prova causa.

## Tarefa 4 — Importância por grupo (família) em gênero

Só 120 dos 4.593 gêneros têm importância positiva para body site; o resto é zero/ruído. Isso
deixa em aberto se Prevotella / Prevotella_9 são irrelevantes ou **redundantes**.

1. Permutation importance **agrupada**: embaralhar juntas todas as colunas de uma mesma família
   (mesma permutação de linhas para o bloco inteiro), para os classificadores de estudo e de
   body site em gênero. Começar pelas famílias dos gêneros da fig8 (Prevotellaceae,
   Lachnospiraceae, Tannerellaceae, Campylobacteraceae, Fusobacteriaceae) e, se der tempo,
   todas as famílias com ≥ 3 gêneros.
2. Comparar com a importância individual: se Prevotellaceae como bloco tem importância alta para
   body site enquanto Prevotella sozinha tem zero, é redundância, não irrelevância.
3. Saída: `outputs_genus/grouped_importance.csv` e um parágrafo no README.

## Tarefa 5 — Viabilidade do denoising com deep learning (primeira versão)

Item da reunião: avaliar se um método de deep learning que aprende e corrige o ruído de estudo
(na linha do scDifformer / autoencoder) é viável nos nossos dados. Entregar uma **avaliação**,
não um modelo final.

1. **Inventário de dados** (`outputs_dl/data_inventory.csv`): amostras com contagem utilizável
   na PRIME inteira (incluindo body sites não elegíveis e `Other`, que servem para pré-treino sem
   rótulo), por rank; amostras rotuladas para o body site task (47.382); profundidade, esparsidade
   e nº de táxons não-zero por amostra em gênero.
2. **Protótipo pequeno**, em gênero, rodando em CPU:
   - um autoencoder (ou VAE) com **o estudo como covariável de lote** (estilo scVI) ou com um
     **adversário que tenta adivinhar o estudo** a partir do espaço latente;
   - pré-treinar em todas as amostras com contagem (sem usar rótulo de body site);
   - avaliar o espaço latente com o **mesmo LOPO** de `validate.py` (RF sobre o latente) e com o
     **study control** sobre o latente.
3. Critério de sucesso, escrito antes de rodar: o latente só vale a pena se baixar o study
   control **e** manter ou subir o LOPO em relação às features brutas de gênero (0,623). Baixar o
   study control derrubando o LOPO junto é só destruir informação.
4. Também reportar tempo de treino e memória, e uma estimativa do que seria preciso para escalar.
5. Relatório curto em `outputs_dl/README_dl.md`: o que funcionou, o que não, e se vale continuar.
   Se o protótipo não ficar pronto até o dia 6, entregar só o inventário (item 1) e o desenho do
   experimento, e dizer isso claramente.

## Tarefa 6 — Corrigir o "3×" nas figuras antigas

O título da `fig5_rank_comparison` em `experiments/plot_post_meeting.py` diz que o body site
ganha "about three times more" que o fingerprint de estudo. Isso só vale em variação relativa
(+25% vs +9%); em pontos absolutos é 1,7× (+0,126 vs +0,074) e, como fração do que faltava até
100%, o controle de estudo ganhou mais (42% vs 25%). Trocar o título por algo descritivo
(ex.: "Scores by taxonomic rank") e regerar. O README já foi corrigido.

---

## Não fazer agora
- Não mudar o default do pipeline (excluir estudos ou colunas por padrão) — decisão dela.
- Não escalar o protótipo de deep learning para GPU nem para milhões de amostras antes de ela
  ver o resultado da Tarefa 5.
