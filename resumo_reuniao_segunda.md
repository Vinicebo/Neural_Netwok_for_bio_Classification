# Resumo para a reunião de segunda (10:30am dela / 11:30am Brasil)

> Atualização do resumo de sexta. Ela leu o parágrafo de feature importance, gostou muito,
> quer discutir uma estratégia de "denoise" de artefatos de estudo (possível ângulo de
> publicação), e trouxe um gráfico de outro aluno (top features por importância padrão do RF)
> que precisa ser reconciliado com o que encontramos.

---

## 1. Onde paramos (recapitular se ela pedir)

- Body site, esquema de 4 classes, filo, contagem: LOPO honesto ≈ 3× o acaso — pipeline entre-estudos validado.
- Classificar os 90 estudos a partir do microbioma: **73%** de acurácia (`project_control`, acaso ~1%) — forte assinatura técnica/de estudo, mesmo na PRIME.
- Feature importance no classificador de estudo (MDI + permutation importance) identificou candidatos a espúrios: táxons raros com "detecção exclusiva" (presentes em poucos estudos, mas quase sempre presentes/ausentes dentro deles) e bins não-classificados ligados à região variável sequenciada (verificado mecanisticamente contra os metadados da PRIME).

## 2. O que é novo: a reação dela e o rumo da conversa

- Ela achou o achado "muito interessante" e quer ir além do diagnóstico: pensar numa **estratégia de denoise/integração de estudos** — ela mesma disse "eu duvido que 'deconvolve' seja o termo certo", então é uma ideia em aberto, não um plano fechado.
- Ela sinalizou que isso pode virar **artigo**: "this database presents a challenge we could at least publish on how to try to integrate studies." Vale ouvir o que ela tem em mente antes de propor algo específico — é cedo para comprometer com uma abordagem.

**Possíveis direções para trazer à mesa, se ela perguntar o que eu acho:**
- Remover/filtrar os táxons candidatos a espúrios e re-rodar o LOPO (a ablação que ainda não fiz) — teste mais simples e mais rápido de propor.
- Correção de batch mais estrutural (ex.: ComBat, ajuste por região variável) se a ablação simples não fechar o gap.
- Qualquer proposta deve ficar em aberto — é uma conversa de brainstorm, não uma decisão de hoje.

## 3. O ponto técnico principal da reunião: reconciliar meu resultado com o do outro aluno

Ele rodou importância de features (provavelmente `.feature_importances_` padrão do RF, ou seja, **MDI/Gini**) para os 90 estudos e o top 10 dele é:

`Firmicutes, Proteobacteria, Unassigned, Actinobacteriota, d__Bacteria;__ (não classificado), Bacteroidota, Desulfobacterota, Campylobacterota, Fusobacteriota, Verrucomicrobiota`

**Isso é essencialmente a lista dos filos mais abundantes/prevalentes do banco inteiro** — não é o mesmo mecanismo que encontrei.

| | Meu achado (permutation importance) | Achado dele (provável MDI) |
|---|---|---|
| Táxons no topo | Raros: Deferribacterota, Vertebrata, Mucoromycota, Zixibacteria... | Abundantes: Firmicutes, Proteobacteria, Bacteroidota... |
| Mecanismo | "Detecção exclusiva" — presente em pouquíssimos estudos, funciona como impressão digital | Provável viés do MDI: features de maior variância/abundância dominam splits, independente de discriminar de fato |
| Overlap com body site | Baixo — são justamente os que NÃO importam para body site | Alto — Firmicutes/Bacteroidota/Proteobacteria são os mesmos táxons que encontrei como importantes para **body site**, não para estudo |

**Ponto em comum genuíno:** `Unassigned` / `d__Bacteria;__` aparecem no top dele também — isso bate com meu achado do bin não-classificado ligado à região variável. Essa parte é real e reforça o diagnóstico.

**Pergunta a fazer a ele (via professora):** a importância que ele reportou é MDI padrão ou permutation importance? Isso explicaria a diferença de forma limpa.

## 4. Explicação simples caso surja no meio da conversa

- **MDI (Gini importance):** vem de graça do Random Forest, mas é conhecido por favorecer features de maior variância/escala — não necessariamente as mais discriminativas. Documentado na própria documentação do scikit-learn.
- **Permutation importance:** embaralha cada feature e mede a queda de acurácia — mais confiável para dados composicionais/correlacionados como microbioma, mas custa mais para calcular (por isso rodei num subsample de 5.000 linhas).
- Os dois achados (o dele e o meu) provavelmente são **verdadeiros ao mesmo tempo**, só que capturam fenômenos diferentes: biologia real vazando para "identidade de estudo" (porque cada estudo amostra certos body sites) vs. artefato técnico puro (táxons raros / bins não-classificados).

## 5. Ressalvas para mencionar proativamente

- Os números do meu classificador de estudo (holdout 0,824) não são diretamente comparáveis ao `project_control` original (0,733) — protocolos de validação diferentes. O *ranking* dos táxons é robusto; a acurácia isolada, não.
- A permutation importance rodou num subsample de 5.000 linhas (limite de memória).
- Ainda não fiz a ablação (remover os espúrios e re-rodar o LOPO) — é diagnóstico, não correção testada.

## 6. Perguntas que ela pode fazer (resposta pronta)

- **"Isso significa que Firmicutes também é um artefato de estudo?"** → Não pelo que vejo: no meu comparativo, Firmicutes cai do lado de body site (importante para classificar o local do corpo), não do lado "espúrio" (alto para estudo, baixo para body site). O que ele encontrou provavelmente é viés de método (MDI), não o mesmo fenômeno que eu descrevi.
- **"Por que os dois classificadores de estudo dão números diferentes (0,733 vs 0,824)?"** → Protocolos de validação diferentes, mesma amostragem; não afeta o ranking de importância.
- **"Podemos publicar sobre isso?"** → Cedo para dizer, mas o material já dá: leakage comprovado, esquemas de classe testados, mecanismo de detecção exclusiva, verificação contra região variável. Vale ouvir a ideia dela antes de estruturar um argumento.

## 7. Próximo passo natural (ainda não fiz — proponha se fizer sentido)

Rodar a LOPO de body site removendo os candidatos a espúrios e ver se o gap (baseline − LOPO) diminui. Se ela quiser ir na linha de "denoise", esse é o experimento mais barato para começar a conversa.
