# Tarefas para o Claude Code — integrar PRIME + dados de contagem

Contexto: o pipeline de body-site entre projetos já existe em `bodysite_xproject/` e roda
em tabelas de contagem SILVA. Agora migramos a fonte para a **PRIME database** e usamos
**dados de contagem** (decisão da professora).

Por que PRIME: 16S com processamento bioinformático uniforme (SILVA 138.2 / Greengenes2),
metadados curados, ~53k amostras / 111 estudos / 93 body sites / 101 fenótipos, com API REST
e pacote R. Vantagem chave: fornece o **study_id real**, que substitui o proxy de accession
que usamos até agora.

## Objetivo

Adaptar o pipeline para ingerir da PRIME e validar o classificador de **body site** entre
estudos, com **contagem** (não abundância relativa), em nível de **filo**, usando o
`study_id` real da PRIME no leave-one-project-out.

## Tarefas

### 1. Adaptador de ingestão PRIME (`ingest_prime.py`, plugado em `data.py`)
- Ler a documentação da PRIME (API REST e/ou pacote R — o link está no artigo da NAR; achar
  a URL base / endpoints ou instalar o pacote R). Não inventar endpoints: confirmar na doc.
- Baixar, ao nível de **filo (SILVA)**: a tabela de **contagem** (read counts) por táxon e,
  por amostra, os metadados `sample_id`, `study_id`, `body_site`, `phenotype`.
- Se o download for grande, baixar por estudo/lote e cachear em `data/prime/`.
- Expor `source: prime` no `config.yaml`, retornando o MESMO shape que o `data.py` atual:
  `(X_counts, meta)` com `meta = [sample_id, site_std, project]`, onde **`project = study_id`
  real da PRIME** (não mais o proxy de accession). Manter `existing_phylum` como fallback.

### 2. Trocar para contagem (não relativa)
- `config.yaml`: `normalization: none` por padrão (contagem crua), conforme a professora.
- Adicionar a opção `normalization: rarefy` (subamostragem para uma profundidade comum) para
  controlar profundidade mantendo base de contagem. Deixar configurável; default `none` até
  a professora responder sobre rarefação.
- Garantir que `data.py` não force `relative`.

### 3. Harmonização de body site
- Reusar `harmonize.harmonize_site`, mas conferir contra o vocabulário padronizado da PRIME
  (93 body sites). Como a PRIME já é curada, o mapeamento tende a ser mais direto; registrar
  qualquer termo não mapeado em vez de descartar em silêncio.
- Não é mais necessário o `project_id` proxy quando houver `study_id` da PRIME.

### 4. Validação (reusar `validate.py`, sem mudanças de lógica)
- `audit_design`: matriz body_site × study_id na PRIME; manter só sites em ≥ `min_projects_per_site` estudos.
- **LOPO agrupado por `study_id` real** (métrica honesta).
- Manter o baseline k-fold misturado e o controle "prever o estudo".

### 5. Rodar e reportar
- `python main.py --config config.yaml` com `source: prime`, `normalization: none`, filo.
- Reportar: LOPO (balanced accuracy, macro-F1), baseline misturado, controle de projeto,
  matriz de confusão, `lopo_per_project.csv`.
- Comparar com a referência atual (dados antigos, LOPO ~0.67 no smoke) e comentar se o
  processamento uniforme da PRIME **reduz a diferença LOPO vs baseline** (menos efeito de
  estudo é o resultado esperado e desejado).

## Verificações (o Claude Code deve checar)
- `project` vem do `study_id` real da PRIME (não do accession).
- É **contagem**: confirmar que as linhas de `X` NÃO somam 1.
- Se usar contagem crua, reportar a distribuição da profundidade (soma por linha) por estudo
  — se variar muito, é um possível atalho técnico; anotar.
- LOPO acima do acaso (1/nº de classes) e **< baseline misturado**.

## Pendente da professora
- Rarefação vs. contagem crua (pergunta já enviada). Default por enquanto: contagem crua.

## Não fazer agora
- Gênero e outros fenótipos: só depois que o body site validar na PRIME.
