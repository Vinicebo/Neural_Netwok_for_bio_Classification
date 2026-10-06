# Resumo para a reunião de amanhã — resultados pós-reunião anterior

> Ela já pediu quinzenal/a cada 2-3 semanas por e-mail, então essa reunião provavelmente já é
> parte desse novo ritmo. Leve os 5 resultados prontos, não precisa apresentar do zero, ela já
> tem o contexto de tudo isso.

---

## 0. Antes de entrar nos resultados

- Confirmar a cadência quinzenal, se ainda não fechou por e-mail.
- Um resumo de uma frase para abrir: "testamos os 5 itens que você pediu; o resultado mais
  importante é que a ablação simples não resolve o problema, o que reforça a ideia do modelo
  aprendido que você trouxe."

## 1. Ablação (remover unassigned/espúrios) — resultado central

- Só remover os bins não-classificados ajudou, e pouco: LOPO 0.497 → 0.503, gap 0.188 → 0.158.
- Remover os táxons "espúrios" raros (Deferribacterota, Vertebrata...) **piorou** o resultado.
- **Leitura para falar com ela:** a correção simples remove só ~1/6 do efeito de estudo.
  Sobra a maior parte. Isso é o argumento de motivação para um método de denoise aprendido
  (tipo o do scDifformer), mas também limita o quanto dá para ganhar só deletando features —
  um modelo generativo precisa entregar bem mais que isso para valer a pena.

## 2. Gênero vs. ordem vs. filo

- Ir de filo para gênero: LOPO honesto sobe 25% (0.497 → 0.623), controle de estudo sobe só
  9% (0.821 → 0.896). Body site ganha ~3x mais que o "vazamento" de estudo com a resolução.
- LowerAirway fica em F1 ≈ 0 em TODOS os níveis, incluindo gênero com 34x mais features.
  **Isso prova que o problema dessa classe é biológico, não falta de resolução.**
- Urogenital e Nasal são as que mais melhoram com resolução (Urogenital 0.52 → 0.79).

## 3. Prevotella (exemplo dela) — quantificado

- Em gênero, os subgrupos de Prevotella se comportam de formas opostas:
  - `Prevotella` e `Prevotella_9`: quase puros marcadores de ESTUDO (ranks 19 e 21 de 4593
    para identificar estudo, mas nos últimos lugares para body site).
  - `Prevotella_7` e `Alloprevotella`: carregam sinal real de body site.
- Juntar tudo num "Prevotella" só (ou pior, num "Proteobacteria"/filo) mistura um marcador
  técnico com um biológico. Ela estava certa.
- **Ressalva a mencionar:** rank baixo para body site não prova irrelevância, pode ser
  redundância (outro gênero correlacionado carrega o mesmo sinal). Não afirmar mais do que
  os dados sustentam.

## 4. Espúrios em gênero mudam de identidade

- Em filo, os espúrios eram filos ambientais raros (contaminação óbvia).
- Em gênero, os espúrios viram gêneros comuns e abundantes do intestino (Blautia,
  Coprococcus, Parabacteroides, Campylobacter...). São organismos reais, não contaminação.
- **Leitura:** bate com a hipótese dela de viés de amplificação, o que varia por estudo é
  QUANTO desse organismo é recuperado, não SE ele está presente.
- **Ressalva:** a maioria dos estudos aqui é de intestino, então confundimento residual
  entre estudo e body site não está 100% descartado para esses gêneros especificamente.

## 5. TF-IDF vs. permutation importance

- Correlação de Spearman = 0.60. A intuição dela se confirma: uma estatística fechada
  recupera boa parte do ranking do modelo, sem treinar nada.
- TF-IDF confirma de forma independente os candidatos a contaminação (`Unassigned`,
  `Cnidaria`, o táxon que ela mesma notou no SABS-KR-2023).
- **O ponto mais interessante:** TF-IDF é estruturalmente cego a táxons presentes em TODOS
  os 96 estudos (IDF = 0), e é exatamente isso que acontece com Proteobacteria (2º mais
  importante pro modelo, quase irrelevante pro TF-IDF). Reforça que o efeito ali é sobre
  quantidade, não presença/ausência.

## 6. Hipótese descartada — vale mencionar como resposta negativa limpa

- A ideia de que estudos de UM único body site puxam os extremos de abundância não se
  sustentou. Sem diferença significativa para Firmicutes, Proteobacteria ou Patescibacteria
  (p = 0.68, 0.29, 0.72).

## 7. scDifformer / direção de longo prazo

- Medi o vocabulário: 134 táxons em filo, 836 em ordem, 4593 em gênero, contra 23698 genes
  deles. Uma amostra tem mediana de 8 táxons não-zero em filo, 88 em gênero.
- **Conclusão prática:** só gênero tem "vocabulário" suficiente para um modelo tipo
  transformer ter contexto para aprender. Segunda razão independente (além da biológica)
  para trabalhar em gênero.
- Compute deles: 34,2 milhões de células, 64-72 GPUs A100 por ~185h total. Fora do nosso
  alcance direto, mas o modelo deles é grande de propósito; com vocabulário 10x menor talvez
  um modelo bem menor já sirva. Não assumir inviável sem testar.

## 8. Perguntas que ela pode fazer

- **"E aí, o que fazemos com os espúrios agora?"** → Ainda não decidido. A ablação mostrou
  que remover não resolve sozinho. Próximo passo natural seria discutir correção mais
  estrutural (batch correction) ou seguir para o modelo aprendido.
- **"Isso já é publicável?"** → O material já dá: vazamento comprovado, esquemas testados,
  ablação com resultado negativo limpo, mecanismo de detecção exclusiva, TF-IDF como
  validação independente. Falta decidir o ângulo (diagnóstico puro vs. método novo).
- **"Por que Prevotella cai tão baixo pro body site?"** → Repetir a ressalva: pode ser
  redundância com outro Prevotella_X que carrega o mesmo sinal, não necessariamente
  irrelevância biológica.

## 9. O que eu ainda não fiz (não inventar que já foi feito)

- Não testei correlação entre erro do LOPO e região variável por estudo.
- Não rodei nenhum protótipo de modelo aprendido (autoencoder/difusão) ainda, só medi se é
  viável (item 7).
- Os gráficos que mandei por e-mail estão no estilo "dashboard"; disse a ela que ia
  regenerar em estilo mais acadêmico, mas isso está pendente (problema técnico no meu lado).
  Se ela perguntar, é só um ajuste visual, os números não mudam.
