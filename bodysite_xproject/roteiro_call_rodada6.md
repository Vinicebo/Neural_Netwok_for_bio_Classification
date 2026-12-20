# Roteiro para a call com a Gail (rodada 6)

Para falar, não para mandar. Cada tópico tem a explicação em português e uma frase pronta em
inglês. Os números vêm do README (rodadas 5, 6 e 7) e de `outputs/round6/` e `outputs/round7/`.

---

## 1. Abertura: o resultado principal (30 segundos)

O autoencoder condicionado ao estudo tira parte da marca técnica do projeto nas três bases, mas
não melhora o acerto em projetos novos em nenhuma.

> "In all three databases the autoencoder removes part of the project fingerprint, but it does not
> improve accuracy on new projects. On PRIME the loss is not significant; on the other two it is
> small but shows up in every seed."

Mostrar o gráfico `fig_round6_three_databases.png`.

---

## 2. Se ela perguntar: "por que o autoencoder piora o acerto?"

O autoencoder resume cada amostra em 32 números. Todo resumo perde detalhe, e o detalhe que se perde
é o das classes pequenas. No curatedMetagenomicData, 94% das amostras são de fezes, então o resumo
guarda o que importa para fezes e perde parte do que distingue a pele.

| curatedMetagenomicData | Dados brutos | Autoencoder |
|---|---|---|
| Fezes (20.966 amostras) | 0,999 | 0,999 |
| Boca (834) | 0,905 | 0,902 |
| Pele (504) | 0,912 | 0,858 |

> "The summary keeps what matters for stool, which is 94% of the samples, and loses some of what
> makes skin different. The plain autoencoder, which never sees the study label, already loses
> it, so the cause is the compression, not the removal of the study."

Mostrar o gráfico `fig_round6_curated_by_site.png`.

No Compendium o motivo é outro: 265 de 275 projetos são de uma região só. Ao tirar a informação
do projeto, o método tira a região junto.

> "In the Compendium almost every project comes from one region, so removing the project also
> removes the region. That test is unfavourable to the method by construction."

---

## 3. Se ela perguntar: "o que é a project fingerprint?"

É o acerto de um classificador que tenta adivinhar de qual projeto veio a amostra. Na PRIME ele
acerta 90% entre 87 projetos (por sorte seria cerca de 1%). Menor é melhor: o modelo deveria
aprender a biologia, não o projeto. Ela nunca vai a zero, porque parte da marca é biológica (um
projeto só de pele tem perfil de pele).

> "It is how often a classifier can tell which project a sample came from. It measures the
> technical mark of each project. Lower is better, but it should never reach zero, because part of
> it is biology."

---

## 4. Se ela perguntar sobre o curatedMetagenomicData

- Tem 6 body sites, mas só 3 têm estudos suficientes para testar em projetos novos: fezes (86
  estudos), boca (9) e pele (6). Vagina (3 estudos), cavidade nasal (1) e leite (1) ficaram fora.
- Vagina não foi juntada à pele: é mucosa, dominada por *Lactobacillus*, e a PRIME a classifica como
  Urogenital. Juntar criaria uma classe que não existe.
- É shotgun (MetaPhlAn 3), não 16S, e reprocessada de forma uniforme. Não é comparável com a
  PRIME táxon por táxon.

> "It has six body sites, but only stool, mouth and skin have enough studies to test on new
> projects. It is an easy test: 94% stool and accuracy near the maximum."

---

## 5. O tamanho do resumo (pergunta b do e-mail)

Na PRIME, 64 números foi pior que 32, e 16 foi o melhor. O resultado de 16 é preliminar: 3
sementes, escolhido depois de ver os resultados.

| PRIME | Acerto em projetos novos |
|---|---|
| Dados brutos | 0,626 |
| 16 números | 0,638 |
| 32 números (atual) | 0,623 |
| 64 números | 0,614 |

> "On PRIME a larger summary did not help, but on curatedMetagenomicData the loss looks like a size
> problem. I would test 16 to 128 numbers on both, with the criterion fixed before running."

---

## 6. O artigo do scDifformer (falar de boca, não está no e-mail)

### O que eu li

Xiao et al., Nucleic Acids Research 2026. É single-cell RNA-seq, 34 milhões de células, um
transformer de 24 camadas treinado em 64 GPUs. Nossa base é cerca de 700 vezes menor.

### O que daria para aproveitar

1. **Ordem em vez de abundância (rank encoding):** descrever cada amostra pela ordem dos táxons,
   do mais ao menos abundante.
2. **Esconder parte da entrada no treino (masking):** esconder 15% dos táxons e pedir para o
   autoencoder reconstruir tudo.
3. **Remover amostras fora do padrão dentro de cada projeto:** um corte por projeto, não um corte
   único para todos.
4. **Treinar a etapa final com os rótulos (fine-tuning):** com cuidado para os projetos de teste
   ficarem de fora.

### O que não usar

- **A etapa de difusão**, a ideia principal do artigo: precisa de transformer e de GPUs, e na própria
  tabela deles melhora só 4 de 7 tecidos. Os próprios autores dizem que faltam mais testes.
- **O modelo gigante**: nada indica que a profundidade funcione numa base do nosso tamanho.
- O artigo **não mede quanto sinal de estudo é removido**, então não diz o que os métodos fariam com
  a impressão digital do projeto.

> "Most of the paper does not transfer to our data. Three parts are cheap to adapt: ranks, masking
> and removing outliers within each project. I would not use the diffusion stage: it needs GPUs, and
> in their own table it helps in only 4 of 7 tissues."

### Se ela perguntar se você já testou: sim

Os três primeiros já foram testados nas três bases, com 5 sementes (diferença no acerto em
projetos novos contra o mesmo modelo sem o método):

| Método | PRIME | curatedMetagenomicData | Compendium | Leitura |
|---|---|---|---|---|
| Ordem (dados brutos / autoencoder condicionado) | −0,006 / −0,022 | −0,006 / −0,019 | −0,001 / −0,009 | Piora. Não adotar |
| Esconder 15% (autoencoder simples / condicionado) | −0,004 / −0,002 | +0,009 / +0,008 | +0,017 / +0,008 | Só um indício: nada na PRIME, e a impressão digital sobe |
| Remover amostras fora do padrão (dados brutos) | +0,003 | +0,003 | −0,003 | Sem efeito |

> "I already ran a first test of the first three. None of them clearly helped on PRIME. Masking
> helped a little on the other two databases, but it increased the project fingerprint, so it is
> only a lead. I can show the details at our next meeting."

---

## 7. Coisas para ter na manga

- **Reprodutibilidade:** ao rodar de novo o Compendium, uma diferença numérica mínima na entrada
  moveu o autoencoder condicionado em 0,005, o tamanho da variação entre sementes. O e-mail usa os
  números da segunda execução (M2 − dados brutos = −0,010; a primeira deu −0,015).
- **Controle negativo:** com os rótulos embaralhados entre projetos, o acerto cai para o nível do
  acaso nas bases (curated 0,332–0,333 contra 0,333; Compendium 0,141–0,142 contra 0,143). Não há
  vazamento.
- **Excel do gráfico 4:** uma linha por bolinha, 25 filos e 50 gêneros. A curva no gráfico média ×
  desvio padrão, que ela sugeriu, ainda não foi feita.
- **Filtro de unassigned:** ainda falta ela confirmar o corte (30-40%?) e a definição.
