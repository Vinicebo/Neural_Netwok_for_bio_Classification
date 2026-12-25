# Tarefas da rodada 9: MMUPHin e ConQuR (reunião de 21/12/2026)

Escrito em 24/12/2026, antes de instalar ou rodar qualquer coisa. O critério abaixo não muda depois
de ver resultado.

## Decisões da reunião (relatadas pelo Vinícius)

1. Seguir com bases menores. O MicrobeAtlas sai do plano: sem download da tabela de OTUs e sem etapa 2.
2. Continuar com o PRIME (sítio corporal) e o Compendium (região).
3. Testar os outros dois métodos de correção, MMUPHin e ConQuR, em R.

A resposta dela sobre as 10 dobras por estudo no PRIME (pergunta b do e-mail) não foi registrada.
O plano mantém as dobras congeladas, para parear com A, PCA(32) e DEBIAS-M.

## Pergunta

Corrigir com MMUPHin ou ConQuR baixa a impressão digital (do instrumento ou do projeto) sem perder
acurácia em projetos novos?

## Dados (medido em 24/12)

| | PRIME | Compendium |
|---|---|---|
| Amostras corrigidas | 47.382, 96 estudos | 37.492 sorteadas (37.378 pontuadas, 263 projetos) |
| Gêneros | 4.593 | 1.466 |
| Instrumento | 10 modelos, sem faltantes; MiSeq tem 85,3% das amostras e 64 dos 96 estudos | 7 famílias; MiSeq tem 84,9% das amostras |
| Projetos com um só rótulo | 65 de 96 | 253 de 263 |

No PRIME os modelos serão agrupados em famílias com a mesma regra do Compendium.

## Braços

| Braço | Lote | Situação |
|---|---|---|
| A, PCA(32), DEBIAS-M | (comparação) | Já rodados, 5 sementes, mesmas dobras. Falta o controle de instrumento no PRIME |
| MMUPHin-I | instrumento | A rodar nas duas bases |
| ConQuR-I | instrumento, referência MiSeq | A rodar nas duas bases |
| MMUPHin-P | projeto | A rodar nas duas bases; pareia com o DEBIAS-M, que também usa o projeto |
| ConQuR-P | projeto | Fora, pelo teste de tempo (ver abaixo) |

## Regras contra vazamento

- O sítio e a região **não** entram como covariável. Os exemplos dos dois pacotes passam a variável de
  interesse como covariável, e aqui isso daria ao método o rótulo dos projetos de teste.
- Nenhum dos dois pacotes mostra uma função para aplicar a correção em amostras novas. A correção é
  ajustada uma vez em todas as amostras, com contagens e lote e sem rótulo. É transdutiva, como o
  DEBIAS-M, e isso será dito em toda tabela.

## Critério (o mesmo das rodadas anteriores)

Contra A, pareado por semente (0 a 4):

- **Lote = instrumento (regra do T5):** o controle de instrumento balanceado cai >= 0,02 e a acurácia
  balanceada em projetos novos cai <= 0,01, em pelo menos 4 de 5 sementes.
- **Lote = projeto (regra de 28/11):** o controle de estudo cai >= 0,02 em média e é menor em pelo
  menos 4 de 5 sementes, e a acurácia balanceada em projetos novos cai <= 0,01 em média.

Toda tabela traz acurácia, balanceada, F1 ponderado, macro F1 e micro F1, com média e desvio, mais o
controle de estudo e o de instrumento com as versões balanceadas.

## Expectativa, escrita antes

- **MMUPHin-I provavelmente falha.** Ele só ajusta valores não zero e devolve os zeros como zeros, e
  95% a 98% das entradas são zero. A versão caseira parecida (`combat_nonzero_instrument`, semente 0)
  quase não mexeu no controle de instrumento: 0,464 contra 0,451 do CLR sem correção.
- **ConQuR é o teste mais informativo.** Ele também modela a presença e a ausência.
- **Por projeto, os dois devem perder rótulo**, porque projeto e rótulo estão confundidos.

## Ordem

1. Instalar o R 4.6.2 e os pacotes. **Feito em 24/12.**
2. Teste pequeno: ver se os dois rodam sem covariável. **Feito em 24/12.**
3. Medir o tempo por gênero e decidir o ConQuR-P. **Feito em 24/12, só no Compendium.** O ConQuR percorre os gêneros em sequência
   (`%do%`), então o paralelismo será por blocos de gêneros em processos separados.
4. Corrigir as duas bases e salvar as tabelas em `outputs/round9/`.
5. Rodar a floresta, semente 0 primeiro. Depois as sementes 1 a 4.
6. README, com cada número conferido no CSV.

## Custo

- Floresta: cerca de 6 min por semente e braço no gênero bruto (medido antes). O controle de
  instrumento no PRIME é conta nova.
- Correções em R: ver a tabela de tempo abaixo.
- Memória: os dois pacotes usam matriz densa. O PRIME inteiro denso são cerca de 1,7 GB por cópia, e a
  máquina tem 16 GB.

## Instalação e teste pequeno (24/12, antes de qualquer resultado de acurácia)

**Ambiente.** R 4.6.2 em `C:\Users\vinic\R\R-4.6.2`, pacotes em `C:\Users\vinic\R\library` (118 pacotes,
494 MB no total). MMUPHin 2.2.0 e ConQuR 2.0 (commit `c7a8879`). Versões em
`.audit/round9_smoke/r_versions.txt`.

**Covariável do ConQuR.** Nos dados de exemplo do pacote (273 amostras, 12 gêneros):

| Covariável | O que acontece |
|---|---|
| nenhuma | dá erro |
| constante | roda, mas não muda nenhum valor e não avisa |
| log10 da profundidade | corrige, e repete igual com a mesma semente |

Decisão: ConQuR-I usa log10 da profundidade de sequenciamento, que não contém rótulo. O MMUPHin roda sem
covariável.

**Velocidade do ConQuR.** O pacote percorre as amostras uma a uma em R. `experiments/conqur_fast.R`
faz a mesma conta com matrizes. O resultado foi idêntico ao do pacote em 6 gêneros do Compendium (600
amostras cada) e em 10 gêneros dos dados de exemplo.

**Tempo medido no Compendium inteiro (37.492 amostras)**

| Correção | Medido | Estimativa para a base toda |
|---|---|---|
| ConQuR-I | 45 s, 4 s e 3 s por gênero, com prevalência 0,50, 0,05 e 0,001 | cerca de 4 h de processador, perto de 1 h em 6 processos |
| MMUPHin-I | 14 s para 60 gêneros | cerca de 6 min |
| MMUPHin-P | 94 s para 24 gêneros, 275 projetos | cerca de 1,6 h; não dá para dividir por gênero |
| ConQuR-P | 62 s na parte logística e 12 s em cada um dos 199 quantis, em um gênero | 41 min por gênero comum: inviável |

O PRIME não foi medido. O tempo do MMUPHin foi medido com gêneros reais repetidos em ordem embaralhada.

**Alerta sobre o ConQuR.** No gênero de prevalência 0,50, a presença nas amostras fora do MiSeq foi de
0,497 para 0,664, e no MiSeq é 0,498. O método troca todo zero de uma amostra pela média dos quantis
corrigidos, então pode criar presença demais. **Nova expectativa, escrita antes do resultado:** o
ConQuR-I pode aumentar o controle de instrumento em vez de baixar, como ocorreu com o CLR por instrumento.

## Fontes

- MMUPHin 2.2.0 (Bioconductor 3.24): código de `adjust_batch.R` e `helpers_adjust_batch.R`.
- ConQuR 2.0 (GitHub `wdl2459/ConQuR`, último envio em 23/08/2022): `ConQuR_main_tune.R` e
  `ConQuR_help_functions.R`.
- Compendium por instrumento: `outputs/instrument_correction/results_per_seed.csv`.
