# Tarefa para o Claude Code — importância de features no classificador de ESTUDO

Contexto: a professora perguntou (1) qual classificador estamos usando — resposta: Random
Forest (`validate.py`, tanto no LOPO de body site quanto no `project_control`, que classifica
os ~90 estudos) — e (2) pediu para olhar **quais features são mais importantes para
classificar os 90 estudos**, para identificar táxons "espúrios"/"ruidosos" que talvez devam
ser ignorados. Isso é sobre o classificador de **estudo** (`project_control`), não o de body
site.

## Objetivo

Rodar o classificador de estudo (RF, 90 estudos, igual ao `project_control` já existente),
extrair a importância de cada táxon de filo, e produzir um ranking interpretável: quais
filos mais "denunciam" o estudo de origem. São candidatos a features espúrias/ruidosas para
descartar ou tratar (correção de batch) antes de treinar o classificador de body site ou de
um futuro fenótipo.

## Tarefas

1. **Novo script `experiments/study_feature_importance.py`** (não alterar `validate.py`):
   - Reusar a mesma amostragem de `validate.project_control` (estudos com >= `min_samples`,
     default 40, como já está lá) para manter comparabilidade com o número 0.733 já reportado.
   - Treinar UM `RandomForestClassifier` (mesmos hiperparâmetros de `config.yaml: rf`) para
     prever `project` (estudo) a partir de todas as features de filo.
   - Extrair `feature_importances_` (Gini/MDI, já vem de graça do RF).
   - **Também calcular permutation importance** (`sklearn.inspection.permutation_importance`)
     num holdout separado — mais confiável que MDI para features correlacionadas/composicionais,
     que é exatamente o nosso caso. Reportar os dois lado a lado.
   - Salvar `outputs/study_feature_importance.csv`: colunas `taxon, mdi_importance,
     permutation_importance_mean, permutation_importance_std`, ordenado por permutation
     importance decrescente.
   - Gerar um gráfico de barras horizontal com os top 20 táxons por permutation importance
     (`outputs/study_feature_importance_top20.png`).

2. **Contextualizar com prevalência/abundância** (para separar "sinal de estudo real" de
   "ruído de baixa contagem"): juntar ao CSV acima, por táxon, a prevalência (% de amostras
   com valor > 0) e a abundância relativa média. Um táxon raro e pouco abundante que aparece
   como muito importante para identificar o estudo é candidato forte a ruído técnico
   (ex.: contaminação de kit, artefato de sequenciador) em vez de sinal biológico real.

3. **Comparar com a importância para BODY SITE** (não só estudo): rodar a mesma extração de
   importância (MDI + permutation) no classificador de body site (LOPO já treina RF; usar o
   modelo do fold ou treinar um RF simples nos dados completos só para essa análise). Salvar
   `outputs/bodysite_feature_importance.csv` no mesmo formato.
   - Calcular, por táxon, a razão `study_importance / bodysite_importance` (ou o rank em
     cada lista). Táxons com importância ALTA para estudo e BAIXA para body site são os
     melhores candidatos a "espúrios" — carregam sinal técnico, não biológico. Salvar esse
     comparativo em `outputs/spurious_taxa_candidates.csv`, ordenado por essa razão.

4. **Nota curta de leitura** (adicionar ao README, seção nova "Feature importance / spurious
   taxa"): listar os top 5-10 táxons candidatos a espúrios, com prevalência/abundância, e uma
   frase de interpretação biológica quando possível (ex.: filo raro e de baixa abundância
   media, típico de contaminação de kit de extração, ou táxon amplamente conhecido como
   contaminante em estudos 16S de baixa biomassa).

## Aceite
- `study_feature_importance.csv` e o PNG gerados, com MDI e permutation importance.
- `bodysite_feature_importance.csv` gerado no mesmo formato.
- `spurious_taxa_candidates.csv` com o ranking comparativo.
- Nota no README com os principais candidatos e alguma leitura biológica.
- Não alterar `validate.py`; script novo em `experiments/`.

## Não fazer agora
- Não remover nenhuma feature do pipeline principal ainda — esta tarefa é só de diagnóstico/
  identificação. Decisão de filtrar fica para depois, com a professora.
