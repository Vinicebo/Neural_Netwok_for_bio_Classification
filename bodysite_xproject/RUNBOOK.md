# Runbook — classificador de Body Site entre estudos (PRIME)

Objetivo: rodar o pipeline de body site sobre a **PRIME database**, em **contagem** (não
abundância relativa), no nível de **filo**, com o **`BioProject` real** da PRIME agrupando o
leave-one-project-out. O código está em `bodysite_xproject/`.

Este runbook espelha o [README.md](README.md) e o [config.yaml](config.yaml) atuais.

## 1. Rodar

```bash
cd bodysite_xproject
pip install -r requirements.txt
python main.py --config config.yaml
```

Ordem de execução do `main.py`: ingestão PRIME → auditoria do desenho cruzado → relatório de
profundidade por estudo → **LOPO** (métrica honesta) → baseline k-fold misturado → controle
de projeto.

**Primeira execução:** baixa a tabela de contagem (~16 MB) e os metadados de ~53k amostras em
lotes de 1000 (~7 min). Tudo fica em `data/prime/` (gitignored), então as execuções seguintes
pulam essa etapa. Com cache, o run leva ~5 min.

Saídas em `outputs/`: `metrics.json`, `lopo_per_project.csv`, `project_by_site.csv`,
`depth_by_project.csv`, `lopo_confusion.png`.

## 2. Como ler os resultados (`metrics.json`)

- `lopo_honest.pooled_balanced_accuracy` / `pooled_macro_f1` → **o número que vale**:
  desempenho em estudos que o modelo nunca viu.
- `mixed_kfold_baseline` → teto (mistura estudos no treino/teste). Deve ser **maior** que o LOPO.
- `project_fingerprint_control.accuracy` vs `chance` → confirma a assinatura técnica de estudo.
- A **diferença** entre LOPO e o baseline mede o quanto o modelo depende do estudo.
- `depth_by_project_summary.cv_of_project_means` → se alto, a profundidade de sequenciamento
  varia muito entre estudos e pode virar atalho técnico (com contagem crua). Já auditado: o
  efeito de estudo é **composicional**, não de profundidade (ver README).
- `lopo_confusion.png` → quais body sites se confundem.

## 3. Verificações a fazer

- `project` vem do `BioProject` real da PRIME (não do proxy de accession).
- É contagem: o log deve dizer `rows sum to 1? False`.
- LOPO acima do acaso (1 / nº de classes) e **< baseline misturado**.
- Body sites com F1 perto de 0: checar se são classes pequenas / com poucos estudos.
- Registrar tempo de execução e `n_held_out_projects`.

## 4. Ajustes (`config.yaml`)

- `normalization` — `none` (contagem crua, **default atual, decisão da professora**) |
  `relative` | `rarefy` (exige `rarefy_depth`).
- `prime.db` / `prime.rank` — `silva`|`gg` e `phylum`…`species`. Trocar o rank rebaixa
  automaticamente para outro arquivo de cache.
- `min_projects_per_site` — quais body sites entram (precisam existir em vários estudos).
- `min_test_samples` — só retém estudos com pelo menos tantas amostras (folds estáveis).
- `rf.n_estimators` — 200 por padrão.
- `source: existing_phylum` — volta para a fonte antiga (proxy de accession), só para comparação.

## 5. Experimentos auxiliares (`experiments/`)

```bash
python experiments/vocab_audit.py --config config.yaml   # vocabulário PRIME + composição do "Other"
python experiments/leakage_test.py --config config.yaml  # LOPO por BioProject real vs proxy antigo
```

- `vocab_audit.py` → `outputs/prime_bodysite_vocab.csv` (os 94 body sites da PRIME, com
  contagem, nº de estudos, o "system" da PRIME e a categoria para a qual mapeamos) e
  `outputs/other_bucket_audit.csv` (o que caiu em `Other`).
- `leakage_test.py` → `outputs_leakage_test/` com a comparação de LOPO por agrupamento e as
  estatísticas de fragmentação. Não altera `validate.py`: só troca o vetor `groups`.

## 6. Pendências (decisão da professora)

1. **Rarefação vs contagem crua** — a ablação mostrou que profundidade não é o driver;
   mantido `normalization: none`.
2. **Filtrar amostras não-humanas** — `outputs/other_bucket_audit.csv` quantifica
   (`Non-human` = 3.228 amostras, além de tecido tumoral de fígado, `Penis`, `Eye`, `Unknown`).
3. **Gênero e outros fenótipos** — só depois que o body site estiver fechado.

## Critério de sucesso

LOPO acima do acaso e razoavelmente estável entre estudos → o pipeline entre-estudos está
validado sobre uma fonte com processamento bioinformático uniforme e `study_id` real.
