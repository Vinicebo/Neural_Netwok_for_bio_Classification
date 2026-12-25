# Handoff: rodada 9 (MMUPHin e ConQuR)

Escrito em 24/12/2026 para outro chat do Claude Code continuar. Fale com o usuário em português.
README, notas e e-mails para a Prof. Rosen vão em inglês.

**Leia nesta ordem:** `../CLAUDE.md` (inclusive a seção nova sobre cards e subagentes, de 24/12), este
arquivo, `TAREFAS_rodada9.md`.

## Onde parou

- O usuário respondeu "Sim, semente 0" e, logo depois, **"pare a tarefa"**. Só pediu este handoff.
  **Peça um novo OK antes de rodar qualquer coisa.**
- Nenhuma correção em base inteira rodou. Nenhuma floresta rodou. **Não existe resultado de acurácia da
  rodada 9.** Não ficou processo desta tarefa em segundo plano.
- A skill `experimento-novo` foi aberta e parou na leitura do modelo. Nenhum card foi criado, o `critico`
  não foi chamado e nada está `frozen`.

## Decisões da reunião de 21/12 (relatadas pelo usuário em 24/12)

1. Bases menores. O MicrobeAtlas saiu do plano. Não proponha o download da tabela de OTUs.
2. Continuar no PRIME (sítio corporal) e no Compendium (região).
3. A Gail concordou em testar os dois métodos em R: MMUPHin e ConQuR. A pergunta do e-mail era sobre
   corrigir **por instrumento**. O MMUPHin por projeto é proposta do Claude, para parear com o DEBIAS-M.

**Sem resposta:** ela aceitou as 10 dobras por estudo no PRIME? Perguntei ao usuário duas vezes. O plano
mantém 10. Se ela pediu 5, todos os braços de comparação precisam rodar de novo.

## O que está pronto

| Item | Onde |
|---|---|
| Plano, critério e expectativas | `TAREFAS_rodada9.md` |
| R 4.6.2 | `C:\Users\vinic\R\R-4.6.2\bin\Rscript.exe` |
| Pacotes (MMUPHin 2.2.0, ConQuR 2.0 no commit `c7a8879`) | `C:\Users\vinic\R\library`; chame `.libPaths()` com essa pasta antes de `library()` |
| Versões de tudo | `.audit/round9_smoke/r_versions.txt` |
| ConQuR rápido | `experiments/conqur_fast.R` |
| Scripts e tempos do teste pequeno | `.audit/round9_smoke/` |

Os scripts do teste pequeno rodaram na pasta temporária da sessão. Para repetir, gere `comp6.csv` com
`export.py <pasta>` e copie `conqur_fast.R` para lá com o nome `fast.R`.

## Fatos medidos que o próximo chat precisa saber

- **ConQuR sem covariável dá erro. Com covariável constante, roda e não muda nada, sem avisar.** Decisão:
  usar log10 da profundidade de sequenciamento.
- **Nunca passe sítio ou região como covariável.** Os exemplos dos pacotes fazem isso, e aqui seria
  vazamento do rótulo dos projetos de teste.
- `conqur_fast.R` deu resultado idêntico ao pacote em 16 gêneros (6 do Compendium com 600 amostras, 10 do
  exemplo do pacote). Só cobre as opções padrão do ConQuR.
- A referência do ConQuR é o MiSeq, com cerca de 85% das amostras nas duas bases.
- O MMUPHin mantém zero como zero. Não dá para dividir os gêneros em blocos, porque ele junta informação
  entre gêneros. O ConQuR trata cada gênero sozinho e pode ser dividido.
- **Alerta do ConQuR:** em um gênero comum, a presença fora do MiSeq foi de 0,497 para 0,664 (MiSeq:
  0,498). Ele pode aumentar o sinal do instrumento.
- ConQuR por projeto está fora: cerca de 41 min por gênero comum.
- Tempo estimado no Compendium: MMUPHin-I 6 min, ConQuR-I perto de 1 h em 6 processos, MMUPHin-P 1,6 h.
  O PRIME não foi medido.
- Memória: 16 GB no total e só cerca de 4 GB livres em 24/12. O PRIME denso são 1,7 GB por cópia em R.
- O PRIME tem a coluna `Instrument` em `data/prime/sample_metadata.csv` (chave `Run`), sem faltantes nas
  47.382 amostras.

## Próximos passos

1. **Confirmar com o usuário:** as 10 dobras, e se o MMUPHin por projeto fica.
2. **Abrir o card** com `experimento-novo`. Use um nome curto, como `001-mmuphin-conqur`; a skill monta o
   nome do arquivo com o texto inteiro do argumento. Pontos a resolver no card:
   - O modelo pede **uma** métrica primária em **uma** base. O plano tem duas bases e dois tipos de lote,
     com critérios diferentes. Provavelmente são vários cards.
   - O critério é pareado nas sementes 0 a 4. O usuário aprovou só a semente 0 primeiro. Ela serve de
     triagem e não dá veredito.
   - O `critico` exige o controle de estudo balanceado e também sem o PRJEB11419, e a linha de base
     conferida no mesmo ambiente.
   - `TAREFAS_rodada9.md` não traz a regra sem o PRJEB11419 nem os controles negativos do modelo.
3. **Passar pelo `critico`**, pedir a confirmação da métrica e da regra, e só então congelar.
4. **Escrever os scripts que faltam:** exportar as duas bases para o R, corrigir em R, avaliar.
5. **Teste pequeno de ponta a ponta**, depois as correções, depois a floresta com a semente 0. Peça OK com
   as horas de CPU antes da rodada completa.
6. **Fechar** com `fechar-experimento`, que grava no `LEDGER.md` e no README.

## Como avaliar sem quebrar o pareamento

- **Compendium:** reaproveite `load_design`, `gate` e as métricas de
  `experiments/instrument_correction_hmc.py`. Dobras congeladas em
  `outputs/round6/compendium/folds_groupkfold10.csv`. São 37.492 amostras, 37.378 pontuadas.
- **PRIME:** entrada em `outputs/debiasm/prime/input/` (filtre `ev`), dobras em
  `outputs/phase0/proxy_folds.csv`, funções `evaluate` e `scores` de `experiments/compendium_linear.py`,
  como em `experiments/debiasm_prime.py`.
- **Falta no PRIME:** o controle de instrumento de A, PCA(32) e DEBIAS-M. Para o DEBIAS-M, a matriz
  corrigida fora da dobra está em `outputs/debiasm/prime/folds/`, então não precisa treinar de novo.
- A correção em R é ajustada uma vez em todas as amostras. É transdutiva: vê contagens e lote dos projetos
  de teste, nunca o rótulo. Diga isso em toda tabela.
- Use uma pasta de saída nova, `outputs/round9/`.

**Linha de base, semente 0 (para conferir a reprodução)**

| | Balanceada em projetos novos | Controle de estudo | Controle de instrumento (balanceado) |
|---|---|---|---|
| Compendium, A | 0,2311 | 0,7722 (balanceado 0,7373) | 0,5349 |
| PRIME, A (10 dobras) | 0,6221 | 0,8966 (balanceado 0,6440) | não calculado |

Fontes: `outputs/instrument_correction/results_per_seed.csv` e `outputs/debiasm/prime/runs.csv`.

## Estado do git

- Tudo o que este arquivo cita foi commitado e enviado para a `main` em 24/12, junto com os commits
  `038277d` e `4b44fce` (cards, ledger e subagentes), que já estavam na `main` local.
- `data/` e `outputs*/` são ignorados pelo git e existem só neste computador. Um chat na nuvem não os vê.
- O repositório é **público**. Só faça commit ou push se o usuário pedir.

## Fora do escopo, só se o usuário pedir

- O README ainda chama de "LOPO" colunas do Compendium que são 10 dobras por projeto.
- `email_rodada8_microbeatlas.md` não foi enviado e está substituído pelo `email_rodada8.md`.
- As sementes 1 a 4 das correções por CLR nunca rodaram.
