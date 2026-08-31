# Tarefas para o Claude Code — ajustes pós-PRIME (Rodada 2)

Contexto: a integração PRIME funcionou (LOPO honesto 0.630, filo, contagem, agrupado por
BioProject real). Antes do retorno para a professora, três ajustes + uma auditoria. Não
mexer em `validate.py` (a lógica de LOPO/baselines está certa); as mudanças são de
agrupamento, de harmonização e de documentação.

---

## Tarefa 1 — Provar a hipótese do vazamento (proxy vs BioProject real)

Hoje temos uma explicação para o gap ter crescido (o proxy de accession antigo fragmentava
estudos reais em vários pseudo-projetos, deixando "irmãos" no treino e inflando o LOPO). É
uma hipótese não testada. Testar diretamente, com os **mesmos dados PRIME**, mudando só o
agrupamento:

- Rodar o LOPO duas vezes no dataset PRIME:
  1. agrupado por `BioProject` real (já é o atual → 0.630).
  2. agrupado pelo proxy `harmonize.project_id(sample_id)` aplicado às accessions de run da
     PRIME.
- Reusar `validate.lopo` (só troca o vetor `groups`). Não alterar a função.
- Reportar os dois LOPO lado a lado. **Expectativa:** o proxy dá LOPO mais alto (na direção
  de ~0.67), confirmando que era vazamento.
- Quantificar a fragmentação: quantos grupos-proxy distintos caem dentro de um mesmo
  BioProject (média e máximo). Se um BioProject vira vários grupos-proxy, o vazamento está
  demonstrado.
- Entregar como um script à parte (ex.: `experiments/leakage_test.py`) + uma tabelinha no
  output; não tocar no `main.py` principal.

**Aceite:** tabela comparando LOPO(BioProject) vs LOPO(proxy) nos mesmos dados, e a
estatística de fragmentação. Registrar o veredito (confirmada/não).

---

## Tarefa 2 — Refinar a harmonização de body site (o problema do "Airway")

O Airway está com F1 0.12 porque a categoria mistura biologias diferentes: nariz (parecido
com pele) com faringe/orofaringe (parecido com boca). Corrigir com base no **vocabulário
real da PRIME**, não no chute:

1. Primeiro, **auditar o vocabulário**: listar os valores distintos de `Body_Site` da PRIME
   com contagem (salvar `outputs/prime_bodysite_vocab.csv`). A PRIME é curada, então deve
   haver um conjunto padronizado.
2. Redesenhar `_SITE_RULES` em `harmonize.py` contra esse vocabulário, no mínimo **separando
   o Airway** em categorias anatomicamente coerentes, por exemplo:
   - `Nasal` (nasal, nasopharyngeal, nostril, nares) — trato respiratório superior/nariz.
   - `Throat` (pharynx, oropharynx, tonsil, throat) — se ficar muito próximo de Oral,
     avaliar fundir com Oral ou manter separado, decidindo pelos dados.
   - manter `Lung/Sputum` só se tiver amostras/estudos suficientes; senão, cai em `Other`.
   - Cuidado com a ordem de match (first-match-wins) e com sobreposição de palavras-chave
     entre Oral e as novas categorias (hoje "pharyng" aparece nos dois).
3. Rerodar o `main.py` e reportar o F1 por classe com o novo esquema; conferir se as novas
   categorias passam no `min_projects_per_site` (senão, são descartadas — o que também é
   uma resposta válida).

**Aceite:** `prime_bodysite_vocab.csv` gerado; `_SITE_RULES` atualizado e comentado; LOPO
rerodado com F1 por classe; nota curta dizendo se separar o Airway melhorou (ou se a
confusão nariz↔pele é biológica de verdade).

---

## Tarefa 3 — Auditar o conteúdo de "Other" (para o retorno à professora)

Sem decidir filtragem ainda (pende da professora), só **quantificar**: salvar
`outputs/other_bucket_audit.csv` com os valores de `Body_Site` que caíram em `Other` e suas
contagens (Non-human 3.228, tecido tumoral de fígado, Penis, Eye, Unknown, etc.). Isso
alimenta a pergunta para a professora sobre filtrar não-humano.

**Aceite:** csv com a composição do `Other`, ordenado por contagem.

---

## Tarefa 4 — Atualizar o `RUNBOOK.md`

O `RUNBOOK.md` ainda descreve o fluxo antigo (accession proxy / dados em repo). Atualizar
para o fluxo PRIME (source: prime, contagem, BioProject real, resultados atuais), espelhando
o que já está no `README.md`.

**Aceite:** RUNBOOK coerente com o README e o `config.yaml` atuais.

---

## Pendências (NÃO decidir agora — vão na conversa com a professora)
- Rarefação vs contagem crua (a ablação mostrou que profundidade não é o driver; o efeito de
  estudo é composicional). Manter `normalization: none`.
- Filtrar amostras não-humanas.
- Gênero e outros fenótipos — só depois que o body site estiver fechado.

## Regras
- Não alterar a lógica de `validate.py`.
- Fixar seeds; nada de commit automático.
- Cada tarefa gera um artefato verificável (csv/tabela) além do print.
