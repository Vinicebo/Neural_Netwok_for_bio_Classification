# Resumo da reunião de 27/10/26 (Gail Rosen)

## Decisões e posições dela
- A base atual tem forte viés de projeto e é considerada ruim para estudos iniciais; os body sites
  são amostrados de forma desigual. Subamostragem para balancear foi evitada porque joga dados fora.
- Não juntar bases agora: pré-processamento diferente. A outra base tem menos unassigned.
- Filtro de 70% não melhorou e foi descartado; projetos com 30-40% ou mais de unassigned serão
  excluídos (corte e definição a confirmar). Firmicutes não deve ser zerado.
- O modelo pode estar normalizando artefatos de bioinformática, e não viés de PCR.
- Possível contribuição principal: avançar o denoising computacional de projetos e mostrar como
  integrar várias mega-bases.

## Sobre os resultados
- Ela leu a melhora do M2 sobre o genus bruto como cerca de 0,003, dentro do erro. Na verdade o
  LOPO do M2 é 0,003 abaixo do genus bruto (p = 0,22); o ganho está no study control (−0,050).
- Macro-F1 subindo em todas as sementes a surpreendeu, já que as sementes são as mesmas.
- A acurácia do Optuna deve ser descrita como LOPO em 67 estudos de avaliação.
- Existe trade-off de Pareto entre identificar o estudo e acertar o body site.
- Gráficos de média × desvio padrão sugerem ajuste curvo.

## Biologia
- TM7/Patescibacteria é mais comum em amostras orais, também no trato respiratório inferior.
- Eukaryota: ela vê como DNA mitocondrial/contaminação humana (nossos dados apontam 18S do
  hospedeiro via primers V4; a perguntar).
- Lysobacter pode refletir problema de primer.
- Bacteroidota parece mais exclusivo do intestino do que Firmicutes.

## Tarefas
**Vinícius:** autoencoder no Compendium (país e região em vez de projeto); mesma análise na outra
base; ler o scDifformer; Excel dos táxons mais abundantes por body site; Excel da figura 4;
PCR bias; projetos com vários body sites; país e continente; simplificar os resultados.

**Gail:** enviar o Compendium e a OTU table; enviar a apresentação dos alunos sobre a outra base;
procurar outras mega-bases.

**Todos:** reunião curta antes de 10/11.

## Lembretes
- O Compendium tem ~168.000 amostras mas pouco metadado (região).
- Documentar numa tabela o que cada base oferece e o que falta.
- O scDifformer foi citado uma vez e é recente; comparar com métodos simples antes de seguir.
