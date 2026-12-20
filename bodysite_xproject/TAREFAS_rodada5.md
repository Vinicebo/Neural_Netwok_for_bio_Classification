# Tarefas para o Claude Code — rodada 5 (reunião de 06/10)

Contexto: na reunião de 06/10 a professora pediu os itens abaixo. A rodada 4 está no README
("Round 4"). Regras de sempre: não alterar `validate.py`; scripts novos em `experiments/`;
saídas em diretórios próprios; estilo das figuras igual ao de `experiments/plot_round3_explainers.py`
(fundo branco, serif, título descritivo curto, sem conclusão no título). Toda afirmação nova no
README precisa vir com o número e o arquivo de onde saiu.

Ordem: 1 → 2 → 3 → 4 → 8 (rápidas) → 5 (rodar de noite, ~8 h) → 6 → 7.

Já feito, não refazer: o protocolo 111 → 96 estudos está documentado no README, seção
"Sample and study selection".

---

## Tarefa 1 — Teste: excluir estudos com mais de 70% de leituras unassigned

**Ainda não discutido com ela.** Nenhum filtro foi decidido; o corte de 70% é uma sugestão de
teste nossa (antes falamos em 40% só para listar os estudos de baixa qualidade). Rodar como
análise de sensibilidade, com o filtro **desligado por padrão**, e apresentar a ela como
proposta.

**Atenção, definição corrigida em 07/10.** A porcentagem de unassigned é a fração de **todas as
leituras** do estudo (leituras somadas sobre as amostras, divididas pelo total do estudo), não a
média por amostra, e "completamente unassigned" (`Unassigned;__`, sem domínio) é separado dos
grupos sem filo (`d__Bacteria;__`, `d__Eukaryota;__`, `d__Archaea;__`). Já está implementado em
`experiments/low_quality_studies.py` → `outputs/read_assignment_by_study.csv`. Usar esse arquivo
(ou o mesmo cálculo), não a versão antiga.

1. Adicionar ao `config.yaml` as opções `max_unassigned_fraction` (padrão `null`, filtro
   desligado; `0.70` para o teste) e `unassigned_definition: no_domain | no_phylum`, e aplicá-las
   em `data.py`/`main.py` **antes** do filtro de body site, por estudo, com a definição por
   leituras acima. Logar quais estudos saem. Com `null` os números atuais ficam iguais.
2. Esperado, conforme a definição (de `outputs/read_assignment_by_study.csv`):
   - `no_domain` (completamente unassigned > 70%): saem **2** estudos, CHDH-CN-2024 (77,0%) e
     SABS-KR-2023 (75,1%), 282 amostras. CFCOP-DE-2024 fica (68,4%).
   - `no_phylum` (não atribuído a um filo > 70%): saem **3**, os dois acima e CFCOP-DE-2024
     (89,2%), 346 amostras.
   - Em nenhum dos dois casos saem CORE-US-2025 e CFNS-DE-2025, embora tenham zero Firmicutes.
   - Rodar as duas definições e registrar no README como pergunta para ela: se vale aplicar um
     filtro, com qual corte e qual definição, e se zero Firmicutes também deve ser critério.
3. Conferir que nenhum body site cai abaixo de `min_projects_per_site` (LowerAirway perde um ou
   dois estudos, de 9 para 8 ou 7).
4. Rerodar `main.py` e a condição B da ablação em filo e gênero com o filtro ligado. Tabela no
   README: antes × depois para LOPO, mixed, gap e study control, nº de estudos e amostras.
5. Atualizar a seção "Sample and study selection" do README com este passo novo (passo 0).

## Tarefa 2 — Estudos com amostras de intestino e estudos só de fezes

1. Por estudo (96, ou o novo número após a Tarefa 1): nº de amostras de Gut e a quebra pelo
   `Body_Site` bruto da PRIME (Stool/feces, Stomach, Cardia, Rectum, colon, Ileum etc.).
2. Classificar cada estudo: **sem Gut**, **Gut só de fezes** (todas as amostras de Gut são
   Stool/feces), **Gut com outros tecidos**; e, à parte, **só Gut** (o estudo não tem outro body
   site) vs **Gut + outros sítios**.
3. Saída: `outputs/gut_studies.csv` e um resumo no README. Já calculado à mão (conferir): entre
   os 92 estudos com Firmicutes, 48 têm Gut, 40 têm fezes, 4 têm estômago (366 amostras:
   GERD-US-2024, ZJUG-CN-2024, GCHP-BR-2024, GAAD-FR-2025). Fezes são ~98% das amostras de Gut.
4. Responde à frase dela de que "a maioria dos projetos tem pelo menos uma amostra de intestino,
   o que explica a prevalência de Firmicutes": dizer quantos estudos **sem** Gut também têm
   Firmicutes, e com que abundância.

## Tarefa 3 — Quais estudos têm muito Patescibacteria, e de que body site

1. Por estudo e por (estudo, body site): abundância relativa média e prevalência de
   `d__Bacteria;p__Patescibacteria`, com body sites, `Variable_Region`, `Instrument`, país.
2. Top 15 estudos por abundância média, e a distribuição por body site (Patescibacteria costuma
   ser oral; checar).
3. Saída: `outputs/patescibacteria_by_study.csv` e uma figura `outputs/round5/fig_patescibacteria.png`.

## Tarefa 4 — Variância da abundância média por estudo, para todos os filos

Pedido dela: na planilha, a variância, entre projetos, da abundância relativa média de cada
bactéria ("Variance of mean relative abundance in each project"). Ela levantou a hipótese de
que Actinobacteriota tem alta variância entre estudos por causa dos body sites (pele tem muita
Actinobacteria).

Uma primeira versão já foi feita fora do Claude Code; esta tarefa é **rerodar, conferir e
completar**.

**4a. Rerodar e conferir a aba da planilha**

1. Rodar, nesta ordem:
   ```bash
   python experiments/mean_abundance_by_study.py --config config.yaml
   python experiments/export_round3_workbook.py
   ```
   O primeiro gera a matriz filo × projeto (`outputs/mean_abundance_by_study.csv`, 134 × 96) e
   `outputs/study_names.csv`. O segundo cria na planilha a aba **"Variance by project"** (uma
   linha por filo, uma coluna por projeto, e variância, DP, média e nº de projetos onde o filo
   aparece calculados **por fórmula**: `VAR`, `STDEV`, `AVERAGE`, `COUNTIF`) e acrescenta a coluna
   "Variance of mean rel. abundance across projects" nas abas "Top 25" e "All 134" (busca por
   `INDEX`/`MATCH` na aba nova).
2. Recalcular a planilha (Excel ou LibreOffice) e confirmar **zero erros de fórmula** (eram
   1.032 fórmulas). Dica: o LibreOffice estourou o tempo rodando direto na pasta do OneDrive;
   copiar para uma pasta local, recalcular e copiar de volta resolveu.
3. Conferir contra os valores esperados (variância amostral entre os 96 projetos):

   | filo | variância | DP | média dos projetos | projetos onde aparece |
   |---|---|---|---|---|
   | Firmicutes | 0,0379 | 19,5% | 42,9% | 92 |
   | Proteobacteria | 0,0279 | 16,7% | 19,9% | 96 |
   | Unassigned | 0,0246 | 15,7% | 4,5% | 73 |
   | Bacteroidota | 0,0144 | 12,0% | 15,3% | 92 |
   | Actinobacteriota | 0,0084 | 9,2% | 11,3% | 92 |

   A coluna "projetos onde aparece" tem que bater com `n_studies_present` de
   `outputs/tfidf_vs_permutation.csv`. Se algo divergir, reportar sem ajustar o código.
4. Conferir contra `outputs/phylum_spread_vs_importance.csv` (rodada 4). Os DPs diferem um pouco
   porque lá entram só os 87 projetos com ≥ 40 amostras; dizer isso no README.

**4b. Completar a aba**

5. Acrescentar, também por fórmula, o **coeficiente de variação** (DP / média) e a **amplitude**
   (máx − mín) entre projetos, e o rank de cada filo por variância e por CV.
6. Motivo: a variância cresce com a abundância, então os filos abundantes ficam sempre no topo. O
   CV compara filos de tamanhos diferentes; por ele, Unassigned é o que mais varia (média 4,5%,
   DP 15,7%). Explicar isso numa nota na própria aba e na aba "Notes".

**4c. Decompor a variância por body site (a hipótese sobre Actinobacteriota)**

7. Decompor a variância em **entre body sites** e **dentro do body site** (η² sobre as médias por
   (estudo, body site), como em `abundance_by_body_site.py`), para os 134 filos, com e sem os
   estudos de baixa qualidade. Responde diretamente se a variância de Actinobacteriota vem do
   body site.
8. Levar o η² para a aba "Variance by project" (coluna "Share of variance explained by body
   site").
9. Repetir 7 em gênero só para os 50 gêneros mais abundantes.
10. Saídas: `outputs/variance_by_taxon.csv` e uma figura `outputs/round5/fig_variance_by_taxon.png`
    com DP entre projetos × abundância média (eixos log), cor = η² do body site, rotulando
    Firmicutes, Proteobacteria, Bacteroidota, Actinobacteriota e Patescibacteria.
11. Seção curta no README com a tabela dos 10 filos de maior variância e de maior CV, o η² de
    cada um, e uma frase sobre a hipótese de Actinobacteriota.

## Tarefa 5 — Testes estendidos do decoder condicionado no estudo (rodar de noite, ~8 h)

Pedido dela: rodar o modelo estilo scVI (M2) por mais tempo e com mais variações. Usar
`experiments/dl_denoise_prototype.py` com checkpoint (já existe `dl_checkpoint.jsonl`), para poder
retomar se cair.

Orçamento: ~19 min por configuração (4,5 de treino + ~14 de avaliação) → cabem ~24 em 8 h.

| bloco | configurações | sementes | nº |
|---|---|---|---|
| M2 padrão (latente 32, 30 épocas) | 1 | 5 | 5 |
| M0 padrão (controle) | 1 | 5 | 5 |
| M2 latente 16 e 64 | 2 | 3 | 6 |
| M2 com 60 e 100 épocas | 2 | 3 | 6 |
| M1 adversário com λ = 0,03 e warm-up | 1 | 1 | 1 |
| M1 adversário **dentro do body site** (o adversário recebe o body site e tenta adivinhar o estudo dado o sítio) | 1 | 1 | 1 |

Reportar média ± DP entre sementes para LOPO, macro-F1, mixed, gap e study control, e a diferença
pareada M2 − M0 e M2 − ablação B. A pergunta central: **a queda de ~5 pontos no study control do
M2 é maior que o ruído entre sementes, e o LOPO se mantém?** Manter a ressalva do pré-treino
transdutivo.

## Tarefa 6 — Otimização de hiperparâmetros com Optuna

Sugestão dela: usar Optuna para escolher os parâmetros do decoder em vez de testar à mão.

**Cuidado central: não otimizar olhando o LOPO**, senão o LOPO deixa de ser um teste honesto.
Desenho recomendado:

1. Separar os estudos em **ajuste** (~30%, estratificado por body site) e **avaliação** (~70%),
   com semente fixa. A lista vai para `outputs_optuna/study_split.csv`.
2. O Optuna só vê os estudos de ajuste. Objetivo interno: validação agrupada por estudo
   (GroupKFold, 5 grupos) nos estudos de ajuste, com RF mais leve (ex.: 100 árvores) para caber
   no tempo.
3. **Dois objetivos**: maximizar a acurácia balanceada de body site e minimizar a acurácia de
   identificar o estudo. Guardar a frente de Pareto.
   - **Sampler: `GPSampler`** (Bayesiano, multiobjetivo desde o Optuna 4.4). **Não usar NSGA-II
     nem o TPE padrão:** cada tentativa custa ~20 min e o orçamento é de dezenas de tentativas;
     o NSGA-II precisa de populações grandes (50 por geração no padrão) e só compensa com
     centenas de tentativas. Começar com ~10 tentativas aleatórias e seguir com o GPSampler.
   - Alternativa, se der tempo: `BoTorchSampler` (pacote `optuna-integration`), que usa o mesmo
     algoritmo do Ax/BoTorch dentro do Optuna.
   - **Sem pruning:** no Optuna, os pruners não funcionam em estudos multiobjetivo, e o custo
     está na avaliação (o RF), não nas épocas de treino, então cortar cedo economizaria pouco.
     Para baratear cada tentativa, usar a validação interna leve do item 2.
   - Gravar o estudo em SQLite (`storage="sqlite:///outputs_optuna/optuna.db"`) para poder
     retomar se o processo cair durante a noite.
4. Espaço de busca: tamanho do latente (8–128), larguras das camadas, taxa de aprendizado
   (1e-4 a 3e-3, log), épocas (20–100), dropout (0–0,3), tamanho do batch, transformação de
   entrada. Orçamento: 30 a 40 tentativas.
5. No fim, avaliar 2–3 configurações da frente de Pareto **uma única vez** com o LOPO completo,
   só nos estudos de avaliação, comparando com M2 padrão, M0 e gênero bruto **nos mesmos estudos**.
6. Registrar nº de tentativas, tempo e a frente de Pareto (`outputs_optuna/`), e uma figura da
   frente (acurácia de body site × acurácia de estudo).

## Tarefa 7 — Documentar a implementação do autoencoder

Pedido dela: detalhar a implementação no próximo relatório. **Atenção:** o resumo automático da
reunião chamou de "diffusion autoencoder", mas **não implementamos difusão**. O que existe são
três autoencoders comuns (M0, M1, M2). Deixar isso explícito, para ela não achar que é o método do
scDifformer.

1. No README principal (o `outputs_dl/README_dl.md` está numa pasta ignorada pelo git), uma seção
   "Autoencoder implementation" com: entrada (`log1p(counts / depth × 10⁴)`, 4.593 gêneros,
   52.826 amostras, sem rótulo de body site); arquitetura (4.593 → 512 → 128 → 32 → decoder
   espelhado); perda (MSE de reconstrução); M1 (adversário 32 → 128 → nº de estudos, gradient
   reversal com λ); M2 (one-hot do estudo concatenado ao latente na entrada do decoder);
   otimizador, épocas, batch, semente; como o latente é avaliado; e as ressalvas.
2. Uma figura-esquema das três variantes (`outputs/round5/fig_autoencoder_variants.png`), no
   mesmo estilo do `fig_methods_validation`: caixas para encoder, latente, decoder e adversário,
   mostrando onde entra o rótulo de estudo em M1 e em M2.

## Tarefa 8 — Eukaryota e fungos: de onde vêm? (rápida)

Na reunião surgiu a hipótese de que as leituras de Eukaryota vêm de 16S de mitocôndria. Vale
checar, porque no SILVA 138 a mitocôndria costuma ser classificada **dentro de Bacteria**
(Proteobacteria → Rickettsiales → família Mitochondria), não como Eukaryota. A rodada 2 já mostrou
que `d__Eukaryota;__` é quase zero em V1-V2 e ~0,93% em V4, o que combina melhor com amplificação
de 18S pelos primers de V4.

1. Em gênero/família: procurar colunas de Mitochondria e Chloroplast; prevalência, abundância e
   por região variável.
2. Eukaryota (todas as colunas `d__Eukaryota`) por região variável e por body site.
3. Fungos (Mucoromycota, Basidiomycota, Ascomycota etc.): em quais estudos aparecem, body site,
   região e abundância.
4. Parágrafo no README com a conclusão e a ressalva (região e laboratório andam juntos).

---

## Não fazer agora
- Não ligar nenhum filtro por padrão, nem o de 70%: é só um teste proposto, ainda não discutido
  com ela.
- Não aplicar o autoencoder a variáveis de doença ainda; isso é o próximo objetivo dela, depois que
  o método estiver estável no body site.
