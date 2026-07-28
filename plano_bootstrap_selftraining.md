# Plano de Implementação — Bootstrap Self-Training (Pseudo-Labeling com Random Forest)

> **Como usar:** cole no Claude Code como spec. Cada "Módulo" é um arquivo a criar, com responsabilidades, assinaturas e critérios de aceite. Implemente na ordem dos milestones (§9).

---

## 1. Objetivo

Reproduzir o pipeline "Simplified Testing" da Prof. Rosen: **self-training iterativo (pseudo-labeling)** com um **Random Forest teacher**, como baseline leve (CPU) antes de partir para CNN/contrastivo.

**Escopo deste PRIMEIRO teste (decisões confirmadas com a professora):** ainda NÃO é o loop completo. Progressão em etapas:

1. **Etapa 1 — treinar SÓ com dados nomeados** (`label=1`), usando um modelo **one-class** (aprende "como é um microbioma de alergia" sem precisar de negativos).
2. **Etapa 2 — testar a confiança** desse modelo num holdout de nomeados vs. nos não nomeados.
3. **Etapa 3 — "se der certo", trazer os não nomeados** para o treino (PU com negativos assumidos / loop de pseudo-labeling, §8).

Granularidade escolhida: **filo (phylum)**. O loop iterativo (§8) fica implementado, mas desligado por padrão (`config.mode: "confidence_test"`).

**Objetivo por ora:** apenas **alergia ou não** (binário). Não separar por body site nesta fase. **Teste isolado:** holdout de ~25% (faixa 20–30%) separado antes de treinar.

---

## 2. Dataset (3 arquivos)

| Arquivo | Conteúdo | Shape |
|---|---|---|
| `allergies_features_phylum_counts.csv` | Contagens por **filo** + metadados (`Sample_ID, Body_Site, Phenotype, Label`) | 13.631 × 137 táxons |
| `allergies_features_genus_counts.csv` | Contagens por **gênero** (`Sample` + táxons) | 13.631 × 4.593 táxons |
| `allergies_labels_counts.csv` | `Sample, label` (0/1) | 13.631 linhas |

### 2.1 Semântica do rótulo (crítico — leia)

O `label` **não** é "Healthy vs Allergy" como alvo balanceado. Ele indica **se a amostra é rotulada/nomeada**:

- **`label = 1` → dado NOMEADO** (rotulado): 5.144 amostras, todas com `Phenotype = Seasonal allergies` confirmado. **É o positivo.**
- **`label = 0` → dado NÃO NOMEADO** (sem rótulo confiável): 8.487 amostras marcadas `Healthy`, mas "Healthy" é o default, não um rótulo confirmado. **É o pool não rotulado.**

Portanto: **isto é Positive-Unlabeled (PU) learning.** "Não usar os zeros" = não treinar com as linhas `label=0` na Fase 1.

### 2.2 Fatos de pré-processamento

- **Contagens** (não proporções); **~93% de zeros** no nível de filo (mais ainda no gênero).
- **122 amostras com soma total zero** → remover.
- **Confounding com body site persiste:** os nomeados (`label=1`) são dominados por `Stool/feces` (4.420) + `Oral cavity` (349) + `Skin` (288). Os não nomeados se espalham por muitos sítios. Um classificador pode aprender "é stool?" em vez de "é alérgico?". Auditar (§7).

---

## 3. Arquitetura do primeiro teste (Fases 1–2)

```
[label=1] nomeados (positivos) ─┐
                                ├─► [1] treina RF teacher ─► [2] predict_proba
[label=0] amostra p/ negativos ─┘         (confidence)          │
   assumidos (config: pu_negatives)                             ▼
                                              [3] distribuição de confiança
                                              nos NOMEADOS vs NÃO NOMEADOS
                                                          │
                                                          ▼
                                     [4] escolher threshold + plotar (holdout)
```

Depois (fase 2 = loop, §8) ligaria o pseudo-labeling iterativo.

---

## 4. Decisões de design

| Decisão | Default | Alternativas / confirmar com a professora |
|---|---|---|
| Granularidade | **`phylum`** (decisão da professora) | `genus` (4.593 features, sinal mais fino, mais esparso) |
| Como treinar (Etapa 1) | **One-class** (IsolationForest) treinado só nos nomeados `label=1` | PU com negativos assumidos — fica para a Etapa 3 ("se der certo") |
| Normalização | Abundância relativa (proporção) | CLR com pseudocount; `none` |
| Holdout de teste | ~20% dos nomeados, estratificado + **agrupado por `Body_Site`** (sem vazamento) | Restringir a `Stool/feces` (maior sítio, domina os nomeados) |
| "Confiança" | `decision_function`/`score_samples` do one-class, normalizado p/ 0–1 | `predict_proba().max()` quando virar classificador (Etapa 3) |
| Métrica | Separação da confiança nomeado vs não nomeado (histograma + AUROC do "é nomeado?") | AUPR/AUROC quando houver 2 classes (Etapa 3) |

> **Config inicial:** `feature_level: phylum`, `teacher: one_class`, `mode: confidence_test`. Os negativos assumidos e o loop ficam plugáveis para a Etapa 3.

---

## 5. Estrutura de arquivos

```
bootstrap_ssl/
├── config.yaml
├── data.py         # carga dos 3 CSVs, junção por Sample, limpeza, normalização, pools
├── augment.py      # weak augmentation composicional (para o loop, §8)
├── model.py        # constrói teacher: RF (PU) ou one-class
├── selftrain.py    # loop de self-training (fase 2, desligado por padrão)
├── evaluate.py     # confiança nomeado vs não nomeado, métricas, plots
├── main.py         # orquestra segundo config.mode
├── requirements.txt
└── README.md
```

Dependências: `scikit-learn`, `pandas`, `numpy`, `pyyaml`, `matplotlib`.

---

## 6. Módulos (especificação)

### 6.1 `config.yaml`
```yaml
mode: confidence_test          # confidence_test | self_training
feature_level: phylum          # phylum | genus  (decisão: phylum)
features_phylum: ./data/allergies_features_phylum_counts.csv
features_genus:  ./data/allergies_features_genus_counts.csv
labels_path:     ./data/allergies_labels_counts.csv
sample_key: Sample_ID          # chave no arquivo de features (genus usa "Sample")
meta_cols: [Sample_ID, Body_Site, Phenotype, Label]
group_col: Body_Site

teacher: one_class             # one_class (Etapa 1) | pu_negatives (Etapa 3)
normalization: relative        # relative | clr | none
test_fraction: 0.25            # holdout isolado (faixa 20–30% definida pela professora)
n_assumed_negatives: null      # null = mesmo nº de positivos (balanceado)
rf: { n_estimators: 300, class_weight: balanced, n_jobs: -1, max_depth: null }
one_class: { method: isolation_forest, contamination: 0.1 }

# usados só no modo self_training (fase 2)
threshold: 0.80
per_class_threshold: false
max_iterations: 10
samples_per_iteration: 2000
augmentation: multinomial
aug_strength: 0.1

random_state: 42
```

### 6.2 `data.py`
- `load(config) -> (features_df, labels_df)`: lê o CSV de features da granularidade escolhida e o de labels. Atenção: **phylum usa `Sample_ID`, genus usa `Sample`** — normalizar o nome da chave.
- `merge_and_clean(...) -> (X, y_islabeled, groups, meta)`: junta features+labels por amostra; **remove as 122 amostras de soma zero**; `y_islabeled` = coluna `label` (1=nomeado, 0=não nomeado); `groups` = `Body_Site` (só existe no arquivo phylum — para genus, juntar o `Body_Site` a partir do phylum pela chave de amostra).
- `normalize(X, method)`: `relative` (linha/soma), `clr` (log+centragem, pseudocount 1e-6), `none`.
- `make_pools(X, y_islabeled, groups, config) -> dict`:
  - `named` = linhas `label=1` (positivos).
  - `unnamed` = linhas `label=0` (pool não rotulado).
  - Separar um **holdout de teste** dos `named` (estratificado, agrupado por sítio) para medir a Fase 2 de forma honesta; opcionalmente também um holdout dos `unnamed`.
- Critério de aceite: nenhuma amostra vazia; log imprime nº de nomeados/não nomeados e a composição por `Body_Site` de cada pool (auditoria de confounding).

### 6.3 `model.py`
- `build_teacher(config)`:
  - `pu_negatives`: monta conjunto de treino com todos os positivos (`named` de treino) + `n_assumed_negatives` amostrados de `unnamed`; treina `RandomForestClassifier(**rf)`. Retorna modelo com `predict_proba`.
  - `one_class`: treina `IsolationForest`/`OneClassSVM` só nos `named` de treino. Confiança = `decision_function`/`score_samples`.
- Critério de aceite: expõe uma interface única `confidence(X) -> np.ndarray` (0–1) para ambos os modos (normalizar o score do one-class para 0–1).

### 6.4 `evaluate.py`
- `confidence_report(teacher, named_test, unnamed)`: calcula a confiança em cada pool e retorna estatísticas (média, mediana, histograma) **separadas por nomeado vs não nomeado** — o coração do que a professora pediu.
- `plot_confidence(...)`: histograma sobreposto (nomeado vs não nomeado) + curva de quantos passariam por cada threshold. Salva PNG.
- `supervised_metrics(...)`: no modo `pu_negatives`, AUROC/AUPR/acc no holdout nomeado vs negativos assumidos de teste.
- Critério de aceite: gera figura mostrando se a confiança **separa** nomeados de não nomeados (é isso que valida se o teacher é utilizável para pseudo-labeling).

### 6.5 `augment.py` (para a fase 2)
`weak_augment(X_counts, method, strength, rng)` preservando shape: `multinomial` (reamostra contagens via `rng.multinomial(depth, probs)`), `dirichlet`, `clr_noise`, `dropout`. Teste unitário garantindo perturbação pequena (distância de Bray-Curtis/Aitchison baixa).

### 6.6 `selftrain.py` (fase 2, `mode: self_training`)
Loop clássico: treina teacher → weak-augmenta uma amostra do `unnamed` → `predict_proba` → filtra `max_prob >= threshold` → `argmax` vira pseudo-label → adiciona ao treino → repete. Registra por iteração: nº de pseudo-labels, balanço de classe, métricas no holdout. Early stop se nada passa o threshold ou métrica estabiliza.

### 6.7 `main.py`
Lê config; se `mode=confidence_test` roda §6.2→§6.3→§6.4; se `mode=self_training` roda também §6.6. Salva `metrics.json`, `history.csv` e os PNGs. Comando único: `python main.py --config config.yaml`.

---

## 7. Como validar

1. **Fase 1/2 (confidence_test):** o histograma de confiança deve mostrar os **nomeados** com confiança alta e os **não nomeados** mais espalhados. Se não separar, o teacher ainda não serve para pseudo-labeling — resultado válido e informativo.
2. **Auditoria de confounding:** verificar se a alta confiança não vem só de `Stool/feces`. Reportar confiança média por `Body_Site`.
3. **PU sanity:** os negativos assumidos são "ruidosos" (podem conter alérgicos não diagnosticados) — esperar isso e não superinterpretar a acurácia.
4. **Fase 2 (quando ligar o loop):** os pseudo-labels não devem colapsar para uma só classe; a métrica de holdout deve subir vs o teacher inicial.

---

## 8. Milestones (ordem para o Claude Code)

1. `config.yaml` + `requirements.txt` + esqueleto dos módulos.
2. `data.py`: carga dos 3 CSVs (tratar chave `Sample_ID` vs `Sample`), limpeza das 122 vazias, normalização, `make_pools` (named/unnamed/holdout). Log de auditoria por sítio.
3. `model.py`: teacher `pu_negatives` (RF) primeiro; `one_class` depois.
4. `evaluate.py`: `confidence_report` + `plot_confidence` (nomeado vs não nomeado).
5. `main.py` no modo `confidence_test` — **entrega do primeiro teste que ela pediu.**
6. Rodar em `phylum`; depois repetir em `genus` trocando só o config.
7. `augment.py` + `selftrain.py`: ligar o loop (`mode: self_training`) — fase seguinte.

---

## 9. Decisões da professora (respondidas)

- **Como treinar na Etapa 1:** ✅ só com os nomeados → **one-class**. Trazer os não nomeados só "se der certo" (Etapa 3).
- **Granularidade:** ✅ **filo (phylum)**.
- **Objetivo:** ✅ só **alergia ou não** (binário) por enquanto — sem separar por sítio.
- **Negativos assumidos, todos os sítios ou o mesmo?** ⏭️ só relevante na Etapa 3. Recomendação: mesmo sítio (stool) para neutralizar o confounding.
- **O que é o "Test Data":** ✅ holdout de **~25% (20–30%)** separado antes de treinar, para medir se "deu certo".
- **Threshold de confiança:** ⏳ não comentado. Default 0.80, configurável; só importa ao ligar o loop (Etapa 3).

---

## 10. Referência

Diagrama "Simplified Testing" (Prof. Gail Rosen, EESI Lab) + Phan, Brouard & Mourad (2024), *Briefings in Bioinformatics* (SSL por pseudo-labeling; negativos assumidos amostrados do pool não rotulado; variante Noisy Student com pesos de confiança). RF substitui CNN/LLM como teacher para um baseline rápido em CPU.
